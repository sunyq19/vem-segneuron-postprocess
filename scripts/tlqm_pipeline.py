#!/usr/bin/env python3
"""3D Trajectory-Lifted Quotient Multicut (TLQM v2) Core Pipeline.

Key upgrades over v1 (diagnosed from vol10 OOF boundary clamping):
  1. Multi-Scale Dual Interface Retention: NEVER lets a corrupted dz=1 graze overwrite a clean
     dz in {2,3} skip-slice shaft match! Retains BOTH best dz=1 AND best skip-Z (dz in {2,3})
     shifted/unshifted mask overlaps + trajectory errors simultaneously for every {S_a, S_b} pair.
  2. Explicit 2-Hop Short-Segment Bridge Detector: finds intermediate 1-3 slice orphan fragments S_m
     (e.g. dark mitochondrion / artifact slice) connecting S_a -> S_m -> S_b in Z, measuring bridge
     contact area and S_m boundary score.
  3. Coexistence-Gated XY Plasma-Membrane Repulsion: gates lateral XY quotient repulsion by
     exact multi-slice coexistence clip((coexist_slices - 2)/4, 0, 1), applying zero false penalty
     to 1-2 slice oblique shaft breaks while applying full repulsion to parallel neighboring neurites.

All reused arrays are ro()-protected for Python 3.14 + NumPy 2.2.6 safety.
"""
from __future__ import annotations

import time
from pathlib import Path

import bioimage_cpp as bic
import elf.segmentation.multicut as mc
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def compute_or_load_node_2d_geom(rag_dir: Path, watershed: np.ndarray, n_nodes: int) -> dict[str, np.ndarray]:
    cache_p = rag_dir / "node_2d_geom.npz"
    if cache_p.exists():
        npz = np.load(cache_p)
        return {k: ro(npz[k]) for k in npz.files}

    t0 = time.time()
    Z, Y, X = watershed.shape
    yy, xx = np.indices((Y, X), dtype=np.float64)
    yy_f, xx_f = ro(yy.ravel()), ro(xx.ravel())
    yy2_f, xx2_f, yx_f = ro((yy * yy).ravel()), ro((xx * xx).ravel()), ro((yy * xx).ravel())
    del yy, xx

    sum_y = np.zeros(n_nodes, dtype=np.float64)
    sum_x = np.zeros(n_nodes, dtype=np.float64)
    sum_yy = np.zeros(n_nodes, dtype=np.float64)
    sum_xx = np.zeros(n_nodes, dtype=np.float64)
    sum_yx = np.zeros(n_nodes, dtype=np.float64)
    ymin = np.full(n_nodes, Y, dtype=np.int32)
    ymax = np.zeros(n_nodes, dtype=np.int32)
    xmin = np.full(n_nodes, X, dtype=np.int32)
    xmax = np.zeros(n_nodes, dtype=np.int32)

    for z in range(Z):
        w = np.asarray(watershed[z])
        id0, id1 = int(w.min()), int(w.max()) + 1
        cnt = id1 - id0
        w_loc = ro((w.ravel() - np.uint32(id0)).astype(np.int32))
        sum_y[id0:id1] = np.bincount(w_loc, weights=yy_f, minlength=cnt)
        sum_x[id0:id1] = np.bincount(w_loc, weights=xx_f, minlength=cnt)
        sum_yy[id0:id1] = np.bincount(w_loc, weights=yy2_f, minlength=cnt)
        sum_xx[id0:id1] = np.bincount(w_loc, weights=xx2_f, minlength=cnt)
        sum_yx[id0:id1] = np.bincount(w_loc, weights=yx_f, minlength=cnt)

        objs = ndimage.find_objects(w_loc.reshape(Y, X) + 1, max_label=cnt)
        for loc_i, sl_pair in enumerate(objs):
            if sl_pair is not None:
                sy, sx = sl_pair
                gid = id0 + loc_i
                ymin[gid], ymax[gid] = sy.start, sy.stop
                xmin[gid], xmax[gid] = sx.start, sx.stop

    out = {
        "sum_y": ro(sum_y), "sum_x": ro(sum_x),
        "sum_yy": ro(sum_yy), "sum_xx": ro(sum_xx), "sum_yx": ro(sum_yx),
        "ymin": ro(ymin), "ymax": ro(ymax), "xmin": ro(xmin), "xmax": ro(xmax),
    }
    np.savez(cache_p, **out)
    print(f"  [tlqm] computed & cached node_2d_geom for {n_nodes:,} nodes in {time.time()-t0:.2f}s", flush=True)
    return out


def build_segment_trajectory_state(
    dense_seg: np.ndarray,
    slice_of_node: np.ndarray,
    node_stats: dict[str, np.ndarray],
    node_geom: dict[str, np.ndarray],
    Z: int,
) -> dict[str, object]:
    n_seg = int(dense_seg.max()) + 1
    area = ro(node_stats["node_area"].astype(np.float64))
    r_sum = ro(area * node_stats["node_r_mean"].astype(np.float64))
    b_sum = ro(area * node_stats["node_b_mean"].astype(np.float64))

    keys = ro(dense_seg.astype(np.int64) * int(Z) + slice_of_node.astype(np.int64))
    order = ro(np.argsort(keys, kind="mergesort"))
    ks = ro(keys[order])
    starts = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
    uk = ro(ks[starts])

    sz_seg = ro((uk // int(Z)).astype(np.int32))
    sz_z = ro((uk % int(Z)).astype(np.int32))
    sz_area = ro(np.add.reduceat(area[order], starts))
    sz_sy = ro(np.add.reduceat(node_geom["sum_y"][order], starts))
    sz_sx = ro(np.add.reduceat(node_geom["sum_x"][order], starts))
    sz_syy = ro(np.add.reduceat(node_geom["sum_yy"][order], starts))
    sz_sxx = ro(np.add.reduceat(node_geom["sum_xx"][order], starts))
    sz_syx = ro(np.add.reduceat(node_geom["sum_yx"][order], starts))
    sz_r = ro(np.add.reduceat(r_sum[order], starts) / np.maximum(sz_area, 1.0))
    sz_b = ro(np.add.reduceat(b_sum[order], starts) / np.maximum(sz_area, 1.0))
    sz_ymin = ro(np.minimum.reduceat(node_geom["ymin"][order], starts))
    sz_ymax = ro(np.maximum.reduceat(node_geom["ymax"][order], starts))
    sz_xmin = ro(np.minimum.reduceat(node_geom["xmin"][order], starts))
    sz_xmax = ro(np.maximum.reduceat(node_geom["xmax"][order], starts))

    sz_cy = ro(sz_sy / np.maximum(sz_area, 1.0))
    sz_cx = ro(sz_sx / np.maximum(sz_area, 1.0))
    cov_yy = ro(np.maximum(0.25, (sz_syy / np.maximum(sz_area, 1.0)) - sz_cy * sz_cy))
    cov_xx = ro(np.maximum(0.25, (sz_sxx / np.maximum(sz_area, 1.0)) - sz_cx * sz_cx))
    cov_yx = ro((sz_syx / np.maximum(sz_area, 1.0)) - sz_cy * sz_cx)
    tr = ro(cov_yy + cov_xx)
    diff_c = ro(cov_yy - cov_xx)
    disc = ro(np.sqrt(diff_c * diff_c + 4.0 * cov_yx * cov_yx))
    lam1 = ro(np.maximum(0.25, 0.5 * (tr + disc)))
    lam2 = ro(np.maximum(0.25, 0.5 * (tr - disc)))
    sz_ecc = ro(np.sqrt(np.maximum(0.0, 1.0 - lam2 / lam1)).astype(np.float32))
    ang = ro(0.5 * np.arctan2(2.0 * cov_yx, diff_c + 1e-9))
    sz_cos2 = ro(np.cos(2.0 * ang).astype(np.float32))
    sz_sin2 = ro(np.sin(2.0 * ang).astype(np.float32))

    n_words = (Z + 63) // 64
    seg_zbits = np.zeros((n_seg, n_words), dtype=np.uint64)
    np.bitwise_or.at(seg_zbits, (sz_seg, sz_z // 64), np.uint64(1) << (sz_z % 64).astype(np.uint64))
    seg_zbits = ro(seg_zbits)

    seg_vox = ro(np.bincount(sz_seg, weights=sz_area, minlength=n_seg))
    seg_nslices = ro(np.bincount(sz_seg, minlength=n_seg).astype(np.int32))
    seg_zmin = np.full(n_seg, Z, dtype=np.int32)
    seg_zmax = np.zeros(n_seg, dtype=np.int32)
    np.minimum.at(seg_zmin, sz_seg, sz_z)
    np.maximum.at(seg_zmax, sz_seg, sz_z)
    seg_zspan = ro((seg_zmax - seg_zmin + 1).astype(np.int32))
    seg_r_mean = ro(np.bincount(sz_seg, weights=sz_area * sz_r, minlength=n_seg) / np.maximum(seg_vox, 1.0))
    seg_b_mean = ro(np.bincount(sz_seg, weights=sz_area * sz_b, minlength=n_seg) / np.maximum(seg_vox, 1.0))

    n_sz = len(uk)

    def lookup_sz(s_q: np.ndarray, z_q: np.ndarray) -> np.ndarray:
        valid_z = (z_q >= 0) & (z_q < Z)
        kq = s_q.astype(np.int64) * int(Z) + np.clip(z_q, 0, Z - 1).astype(np.int64)
        pos = np.searchsorted(uk, kq)
        ok = valid_z & (pos < n_sz)
        idx_safe = np.clip(pos, 0, n_sz - 1)
        ok = ok & (uk[idx_safe] == kq)
        return np.where(ok, idx_safe, -1)

    def fit_side_velocity(sign: int):
        num_y = np.zeros(n_sz, dtype=np.float64)
        num_x = np.zeros(n_sz, dtype=np.float64)
        den = np.zeros(n_sz, dtype=np.float64)
        n_sup = np.zeros(n_sz, dtype=np.int32)
        flank_a = np.zeros(n_sz, dtype=np.float64)
        flank_r = np.zeros(n_sz, dtype=np.float64)
        flank_b = np.zeros(n_sz, dtype=np.float64)
        flank_w = np.zeros(n_sz, dtype=np.float64)
        for step in (1, 2, 3, 4):
            dz_step = sign * step
            idx_nb = lookup_sz(sz_seg, sz_z + dz_step)
            has = ro(idx_nb >= 0)
            idx_c = np.clip(idx_nb, 0, n_sz - 1)
            w_nb = np.where(has, np.minimum(sz_area, sz_area[idx_c]), 0.0)
            dy = np.where(has, (sz_cy[idx_c] - sz_cy) / float(dz_step), 0.0)
            dx = np.where(has, (sz_cx[idx_c] - sz_cx) / float(dz_step), 0.0)
            wt = w_nb / float(step)
            num_y += wt * dy
            num_x += wt * dx
            den += wt
            n_sup += has.astype(np.int32)
            if step <= 3:
                flank_a += np.where(has, sz_area[idx_c], 0.0)
                flank_r += np.where(has, sz_area[idx_c] * sz_r[idx_c], 0.0)
                flank_b += np.where(has, sz_area[idx_c] * sz_b[idx_c], 0.0)
                flank_w += np.where(has, sz_area[idx_c], 0.0)
        vy = ro(np.clip(np.where(den > 0.0, num_y / np.maximum(den, 1e-9), 0.0), -25.0, 25.0).astype(np.float32))
        vx = ro(np.clip(np.where(den > 0.0, num_x / np.maximum(den, 1e-9), 0.0), -25.0, 25.0).astype(np.float32))
        has_fl = flank_w > 0.0
        clean_r = ro(np.where(has_fl, flank_r / np.maximum(flank_w, 1.0), sz_r).astype(np.float32))
        clean_b = ro(np.where(has_fl, flank_b / np.maximum(flank_w, 1.0), sz_b).astype(np.float32))
        mean_a = ro(np.where(n_sup > 0, flank_a / np.maximum(np.minimum(n_sup, 3), 1), sz_area).astype(np.float32))
        return vy, vx, ro(n_sup), clean_r, clean_b, mean_a

    vy_up, vx_up, nsup_up, cr_up, cb_up, ma_up = fit_side_velocity(-1)
    vy_dn, vx_dn, nsup_dn, cr_dn, cb_dn, ma_dn = fit_side_velocity(+1)

    area_fwd, area_bwd = {}, {}
    for dz in (1, 2, 3):
        if_idx = lookup_sz(sz_seg, sz_z + dz)
        ib_idx = lookup_sz(sz_seg, sz_z - dz)
        area_fwd[dz] = ro(np.where(if_idx >= 0, sz_area[np.clip(if_idx, 0, n_sz - 1)], 0.0).astype(np.float32))
        area_bwd[dz] = ro(np.where(ib_idx >= 0, sz_area[np.clip(ib_idx, 0, n_sz - 1)], 0.0).astype(np.float32))

    return {
        "n_seg": n_seg, "Z": Z, "uk": uk, "lookup_sz": lookup_sz,
        "sz_seg": sz_seg, "sz_z": sz_z,
        "sz_area": ro(sz_area.astype(np.float32)),
        "sz_cy": ro(sz_cy.astype(np.float32)), "sz_cx": ro(sz_cx.astype(np.float32)),
        "sz_ecc": sz_ecc, "sz_cos2": sz_cos2, "sz_sin2": sz_sin2,
        "sz_r": ro(sz_r.astype(np.float32)), "sz_b": ro(sz_b.astype(np.float32)),
        "sz_ymin": sz_ymin, "sz_ymax": sz_ymax, "sz_xmin": sz_xmin, "sz_xmax": sz_xmax,
        "vy_up": vy_up, "vx_up": vx_up, "nsup_up": nsup_up, "cr_up": cr_up, "cb_up": cb_up, "ma_up": ma_up,
        "vy_dn": vy_dn, "vx_dn": vx_dn, "nsup_dn": nsup_dn, "cr_dn": cr_dn, "cb_dn": cb_dn, "ma_dn": ma_dn,
        "area_fwd": area_fwd, "area_bwd": area_bwd,
        "seg_zbits": seg_zbits,
        "seg_vox": ro(seg_vox.astype(np.float32)),
        "seg_nslices": seg_nslices, "seg_zspan": seg_zspan,
        "seg_r_mean": ro(seg_r_mean.astype(np.float32)), "seg_b_mean": ro(seg_b_mean.astype(np.float32)),
    }


def build_quotient_1hop_stats(
    uv_ids: np.ndarray,
    is_z_edge: np.ndarray,
    dense_seg: np.ndarray,
    base_p_cut: np.ndarray,
    rest_aff_feats: np.ndarray,
    pure_aff_feats: np.ndarray,
    seg_zbits: np.ndarray,
    seg_zspan: np.ndarray,
    seg_b_mean: np.ndarray,
    n_seg: int,
) -> dict[str, np.ndarray]:
    su = ro(dense_seg[uv_ids[:, 0]].astype(np.int64))
    sv = ro(dense_seg[uv_ids[:, 1]].astype(np.int64))
    diff = ro(su != sv)
    a = ro(np.minimum(su[diff], sv[diff]))
    b = ro(np.maximum(su[diff], sv[diff]))
    iz = ro(is_z_edge[diff])
    pc = ro(base_p_cut[diff].astype(np.float64))
    cnt = ro(rest_aff_feats[diff, 11].astype(np.float64))
    pure_bp = ro(pure_aff_feats[diff, 0].astype(np.float64))
    rest_bp = ro(rest_aff_feats[diff, 0].astype(np.float64))

    keys = ro(a * np.int64(n_seg) + b)
    order = ro(np.argsort(keys, kind="mergesort"))
    ks = ro(keys[order])
    starts = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
    uk = ro(ks[starts])
    qa = ro((uk // np.int64(n_seg)).astype(np.int32))
    qb = ro((uk % np.int64(n_seg)).astype(np.int32))

    iz_o = ro(iz[order])
    xy_o = ro(~iz_o)
    cnt_o = ro(cnt[order])
    pc_o = ro(pc[order])
    pbp_o = ro(pure_bp[order])
    rbp_o = ro(rest_bp[order])

    xy_cnt = ro(np.add.reduceat(np.where(xy_o, cnt_o, 0.0), starts).astype(np.float32))
    xy_pc_wsum = ro(np.add.reduceat(np.where(xy_o, cnt_o * pc_o, 0.0), starts))
    xy_pc_mean = ro(np.where(xy_cnt > 0, xy_pc_wsum / np.maximum(xy_cnt, 1.0), -1.0).astype(np.float32))
    xy_pc_max = ro(np.maximum.reduceat(np.where(xy_o, pc_o, -1.0), starts).astype(np.float32))

    z_cnt = ro(np.add.reduceat(np.where(iz_o, cnt_o, 0.0), starts).astype(np.float32))
    z_pc_wsum = ro(np.add.reduceat(np.where(iz_o, cnt_o * pc_o, 0.0), starts))
    z_pc_mean = ro(np.where(z_cnt > 0, z_pc_wsum / np.maximum(z_cnt, 1.0), -1.0).astype(np.float32))
    z_pc_min = ro(np.minimum.reduceat(np.where(iz_o, pc_o, 2.0), starts).astype(np.float32))
    z_pbp_min = ro(np.minimum.reduceat(np.where(iz_o, pbp_o, 2.0), starts).astype(np.float32))
    z_rbp_min = ro(np.minimum.reduceat(np.where(iz_o, rbp_o, 2.0), starts).astype(np.float32))

    # Exact coexisting slice count for every 1-hop quotient pair!
    q_coexist = ro(np.bitwise_count(seg_zbits[qa] & seg_zbits[qb]).sum(axis=1).astype(np.float32))

    # Build 2-hop short-orphan Z-bridge lookup: S_u --(Z)--> S_m --(Z)--> S_v where zspan(S_m) <= 3!
    has_z = ro(z_cnt > 5.0)
    z_qa, z_qb, z_c = qa[has_z], qb[has_z], z_cnt[has_z]
    # Adjacency list for short segments m (seg_zspan <= 3)
    short_seg = ro(seg_zspan <= 3)
    nb_of_short: dict[int, list[tuple[int, float]]] = {}
    for u_i, v_i, c_i in zip(z_qa, z_qb, z_c):
        ui, vi, ci = int(u_i), int(v_i), float(c_i)
        if short_seg[ui] and not short_seg[vi]:
            nb_of_short.setdefault(ui, []).append((vi, ci))
        elif short_seg[vi] and not short_seg[ui]:
            nb_of_short.setdefault(vi, []).append((ui, ci))

    br_keys, br_cmin, br_bmean = [], [], []
    for m_id, nbs in nb_of_short.items():
        if len(nbs) < 2 or len(nbs) > 12:
            continue
        bm = float(seg_b_mean[m_id])
        for i in range(len(nbs)):
            u_i, cu = nbs[i]
            for j in range(i + 1, len(nbs)):
                v_i, cv = nbs[j]
                lo_i, hi_i = (u_i, v_i) if u_i < v_i else (v_i, u_i)
                br_keys.append(lo_i * n_seg + hi_i)
                br_cmin.append(min(cu, cv))
                br_bmean.append(bm)
    if br_keys:
        bk = np.asarray(br_keys, dtype=np.int64)
        bc = np.asarray(br_cmin, dtype=np.float32)
        bb = np.asarray(br_bmean, dtype=np.float32)
        bo = np.argsort(bk, kind="mergesort")
        bk, bc, bb = ro(bk[bo]), ro(bc[bo]), ro(bb[bo])
        bst = ro(np.r_[0, np.flatnonzero(bk[1:] != bk[:-1]) + 1])
        br_uk = ro(bk[bst])
        br_max_c = ro(np.maximum.reduceat(bc, bst))
        br_min_b = ro(np.minimum.reduceat(bb, bst))
    else:
        br_uk = ro(np.zeros(0, dtype=np.int64))
        br_max_c = ro(np.zeros(0, dtype=np.float32))
        br_min_b = ro(np.zeros(0, dtype=np.float32))

    return {
        "uk": uk, "qa": qa, "qb": qb, "q_coexist": q_coexist,
        "xy_cnt": xy_cnt, "xy_pc_mean": xy_pc_mean, "xy_pc_max": xy_pc_max,
        "z_cnt": z_cnt, "z_pc_mean": z_pc_mean, "z_pc_min": z_pc_min,
        "z_pbp_min": z_pbp_min, "z_rbp_min": z_rbp_min,
        "br_uk": br_uk, "br_max_c": br_max_c, "br_min_b": br_min_b,
    }


def extract_tlqm_candidates_and_features(
    watershed: np.ndarray,
    dense_seg: np.ndarray,
    node_stats: dict[str, np.ndarray],
    traj: dict[str, object],
    q1hop: dict[str, np.ndarray],
    z_margin: int = 4,
    min_slice_area: float = 20.0,
    max_dz: int = 3,
) -> dict[str, object]:
    """Generate multi-scale cross-slice continuation candidates (dz=1 AND skip-Z dz=2,3 separately!)
    and extract 48 rich 3D trajectory, skip-slice, 2-hop bridge, and coexistence features.
    """
    t0 = time.time()
    Z, Y, X = watershed.shape
    n_seg = traj["n_seg"]
    sz_seg, sz_z, sz_area = traj["sz_seg"], traj["sz_z"], traj["sz_area"]
    sz_cy, sz_cx = traj["sz_cy"], traj["sz_cx"]
    vy_up, vx_up = traj["vy_up"], traj["vx_up"]
    vy_dn, vx_dn = traj["vy_dn"], traj["vx_dn"]

    z_order = ro(np.argsort(sz_z, kind="mergesort"))
    z_sorted = ro(sz_z[z_order])
    z_bounds = np.searchsorted(z_sorted, np.arange(Z + 1))

    cand_ia, cand_ib, cand_dz, cand_score = [], [], [], []
    for za in range(z_margin, Z - z_margin):
        rows_a_all = z_order[z_bounds[za]:z_bounds[za + 1]]
        rows_a = rows_a_all[sz_area[rows_a_all] >= min_slice_area]
        if len(rows_a) == 0:
            continue
        aa = sz_area[rows_a]
        rad_a = np.sqrt(aa / np.pi)

        for dz in range(1, max_dz + 1):
            zb = za + dz
            if zb >= Z - z_margin + 1:
                continue
            rows_b_all = z_order[z_bounds[zb]:z_bounds[zb + 1]]
            rows_b = rows_b_all[sz_area[rows_b_all] >= min_slice_area]
            if len(rows_b) == 0:
                continue

            drop_up_a = 1.0 - (traj["area_fwd"][dz][rows_a] / np.maximum(aa, 1.0))
            ab = sz_area[rows_b]
            drop_dn_b = 1.0 - (traj["area_bwd"][dz][rows_b] / np.maximum(ab, 1.0))

            pred_ya = sz_cy[rows_a] + float(dz) * vy_up[rows_a]
            pred_xa = sz_cx[rows_a] + float(dz) * vx_up[rows_a]
            tree_b = cKDTree(np.column_stack([sz_cy[rows_b], sz_cx[rows_b]]))
            hits = tree_b.query_ball_point(np.column_stack([pred_ya, pred_xa]), r=55.0)
            la_list, lb_list = [], []
            for i_loc, nb_locs in enumerate(hits):
                if nb_locs:
                    la_list.extend([i_loc] * len(nb_locs))
                    lb_list.extend(nb_locs)
            if not la_list:
                continue
            la = np.asarray(la_list, dtype=np.int32)
            lb = np.asarray(lb_list, dtype=np.int32)
            ra, rb = rows_a[la], rows_b[lb]
            sa, sb = sz_seg[ra], sz_seg[rb]

            keep = (sa != sb) & ((drop_up_a[la] >= 0.20) | (drop_dn_b[lb] >= 0.20))
            if not np.any(keep):
                continue
            la, lb, ra, rb = la[keep], lb[keep], ra[keep], rb[keep]

            dist_f = np.hypot(pred_ya[la] - sz_cy[rb], pred_xa[la] - sz_cx[rb])
            dist_b = np.hypot((sz_cy[rb] - float(dz) * vy_dn[rb]) - sz_cy[ra], (sz_cx[rb] - float(dz) * vx_dn[rb]) - sz_cx[ra])
            r_sum_ab = rad_a[la] + np.sqrt(ab[lb] / np.pi)
            keep2 = np.minimum(dist_f, dist_b) <= np.maximum(28.0, 2.2 * r_sum_ab)
            if not np.any(keep2):
                continue
            ra, rb, dist_f, dist_b = ra[keep2], rb[keep2], dist_f[keep2], dist_b[keep2]
            prio = 0.5 * (dist_f + dist_b) + 2.5 * float(dz - 1)
            cand_ia.append(ra)
            cand_ib.append(rb)
            cand_dz.append(np.full(len(ra), dz, dtype=np.int32))
            cand_score.append(prio.astype(np.float32))

    all_ia = ro(np.concatenate(cand_ia))
    all_ib = ro(np.concatenate(cand_ib))
    all_dz = ro(np.concatenate(cand_dz))
    all_sc = ro(np.concatenate(cand_score))

    sa_all, sb_all = sz_seg[all_ia], sz_seg[all_ib]
    plo_all = ro(np.minimum(sa_all, sb_all).astype(np.int64))
    phi_all = ro(np.maximum(sa_all, sb_all).astype(np.int64))
    pk_all = ro(plo_all * np.int64(n_seg) + phi_all)

    # Deduplicate SEPARATELY for (is_skip = dz >= 2) so a dz=1 graze NEVER deletes a dz=2 skip-Z match!
    is_skip_all = ro((all_dz >= 2).astype(np.int64))
    sub_key = ro(pk_all * np.int64(2) + is_skip_all)
    ord_sub = ro(np.lexsort((all_sc, sub_key)))
    sk_s = ro(sub_key[ord_sub])
    first_sub = ro(np.r_[0, np.flatnonzero(sk_s[1:] != sk_s[:-1]) + 1])
    sel_sub = ro(ord_sub[first_sub])

    # Evaluate exact mask overlaps on all sel_sub hits (sorted by za for sequential cache access!)
    s_ia = ro(all_ia[sel_sub])
    s_ib = ro(all_ib[sel_sub])
    s_dz = ro(all_dz[sel_sub])
    s_sa, s_sb = ro(sz_seg[s_ia]), ro(sz_seg[s_ib])
    s_za, s_zb = ro(sz_z[s_ia]), ro(sz_z[s_ib])
    n_sub = len(s_ia)

    sub_iou_r = np.zeros(n_sub, dtype=np.float32)
    sub_rmin_r = np.zeros(n_sub, dtype=np.float32)
    sub_iou_s = np.zeros(n_sub, dtype=np.float32)
    sub_rmin_s = np.zeros(n_sub, dtype=np.float32)
    sub_g_self = np.zeros(n_sub, dtype=np.float32)
    sub_g_orph = np.zeros(n_sub, dtype=np.float32)
    sub_g_blk = np.zeros(n_sub, dtype=np.float32)
    sub_g_bm = np.ones(n_sub, dtype=np.float32) * 0.75

    slice_cache_ws: dict[int, np.ndarray] = {}
    slice_cache_seg: dict[int, np.ndarray] = {}
    node_b = node_stats["node_b_mean"]
    seg_zspan = traj["seg_zspan"]

    def get_slice(z_idx: int):
        if z_idx not in slice_cache_ws:
            for kz in list(slice_cache_ws.keys()):
                if kz < z_idx - 2:
                    slice_cache_ws.pop(kz, None)
                    slice_cache_seg.pop(kz, None)
            w_sl = np.asarray(watershed[z_idx])
            slice_cache_ws[z_idx] = w_sl
            slice_cache_seg[z_idx] = dense_seg[w_sl]
        return slice_cache_ws[z_idx], slice_cache_seg[z_idx]

    ymin_a, ymax_a = traj["sz_ymin"][s_ia], traj["sz_ymax"][s_ia]
    xmin_a, xmax_a = traj["sz_xmin"][s_ia], traj["sz_xmax"][s_ia]
    ymin_b, ymax_b = traj["sz_ymin"][s_ib], traj["sz_ymax"][s_ib]
    xmin_b, xmax_b = traj["sz_xmin"][s_ib], traj["sz_xmax"][s_ib]
    dya_f = np.round(s_dz.astype(np.float32) * vy_up[s_ia]).astype(np.int32)
    dxa_f = np.round(s_dz.astype(np.float32) * vx_up[s_ia]).astype(np.int32)
    dyb_b = np.round(-s_dz.astype(np.float32) * vy_dn[s_ib]).astype(np.int32)
    dxb_b = np.round(-s_dz.astype(np.float32) * vx_dn[s_ib]).astype(np.int32)

    for c_i in np.argsort(s_za, kind="mergesort"):
        za_i, zb_i, dz_i = int(s_za[c_i]), int(s_zb[c_i]), int(s_dz[c_i])
        sa_i, sb_i = int(s_sa[c_i]), int(s_sb[c_i])
        _, seg_za = get_slice(za_i)
        _, seg_zb = get_slice(zb_i)

        uy0, uy1 = max(0, min(int(ymin_a[c_i]), int(ymin_b[c_i]))), min(Y, max(int(ymax_a[c_i]), int(ymax_b[c_i])))
        ux0, ux1 = max(0, min(int(xmin_a[c_i]), int(xmin_b[c_i]))), min(X, max(int(xmax_a[c_i]), int(xmax_b[c_i])))
        ma_u = seg_za[uy0:uy1, ux0:ux1] == sa_i
        mb_u = seg_zb[uy0:uy1, ux0:ux1] == sb_i
        na, nb = float(ma_u.sum()), float(mb_u.sum())
        amin_i = max(1.0, min(na, nb))
        inter_u = float(np.count_nonzero(ma_u & mb_u))
        sub_iou_r[c_i] = inter_u / max(1.0, na + nb - inter_u)
        sub_rmin_r[c_i] = inter_u / amin_i

        ma_box = seg_za[int(ymin_a[c_i]):int(ymax_a[c_i]), int(xmin_a[c_i]):int(xmax_a[c_i])] == sa_i
        best_inter = inter_u
        for sy_off, sx_off in ((int(dya_f[c_i]), int(dxa_f[c_i])), (-int(dyb_b[c_i]), -int(dxb_b[c_i]))):
            ty0, ty1 = int(ymin_a[c_i]) + sy_off, int(ymax_a[c_i]) + sy_off
            tx0, tx1 = int(xmin_a[c_i]) + sx_off, int(xmax_a[c_i]) + sx_off
            cy0, cy1 = max(0, ty0, int(ymin_b[c_i])), min(Y, ty1, int(ymax_b[c_i]))
            cx0, cx1 = max(0, tx0, int(xmin_b[c_i])), min(X, tx1, int(xmax_b[c_i]))
            if cy1 > cy0 and cx1 > cx0:
                it_s = float(np.count_nonzero(ma_box[(cy0 - ty0):(cy1 - ty0), (cx0 - tx0):(cx1 - tx0)] & (seg_zb[cy0:cy1, cx0:cx1] == sb_i)))
                if it_s > best_inter:
                    best_inter = it_s
        sub_iou_s[c_i] = best_inter / max(1.0, na + nb - best_inter)
        sub_rmin_s[c_i] = best_inter / amin_i

        if dz_i >= 2 and na > 0:
            ws_mid, seg_mid = get_slice(za_i + 1)
            gy0, gy1 = int(ymin_a[c_i]) + int(round(0.5 * float(dya_f[c_i]))), int(ymax_a[c_i]) + int(round(0.5 * float(dya_f[c_i])))
            gx0, gx1 = int(xmin_a[c_i]) + int(round(0.5 * float(dxa_f[c_i]))), int(xmax_a[c_i]) + int(round(0.5 * float(dxa_f[c_i])))
            cy0, cy1 = max(0, gy0), min(Y, gy1)
            cx0, cx1 = max(0, gx0), min(X, gx1)
            if cy1 > cy0 and cx1 > cx0:
                foot = ma_box[(cy0 - gy0):(cy1 - gy0), (cx0 - gx0):(cx1 - gx0)]
                nf = int(np.count_nonzero(foot))
                if nf > 0:
                    sm = seg_mid[cy0:cy1, cx0:cx1][foot]
                    wm = ws_mid[cy0:cy1, cx0:cx1][foot]
                    is_self = (sm == sa_i) | (sm == sb_i)
                    sp_m = seg_zspan[sm]
                    sub_g_self[c_i] = float(np.count_nonzero(is_self)) / nf
                    sub_g_orph[c_i] = float(np.count_nonzero((~is_self) & (sp_m <= 2))) / nf
                    sub_g_blk[c_i] = float(np.count_nonzero((~is_self) & (sp_m >= 4))) / nf
                    sub_g_bm[c_i] = float(node_b[wm].mean())

    # Now merge (dz==1) and (dz>=2) records per unique unordered pair {u_lo, u_hi},
    # picking the interface with HIGHEST shifted overlap quality (rmin_s - 0.15 * norm_err) as primary,
    # AND explicitly keeping BOTH dz1-specific and skipZ-specific overlap columns!
    s_aa, s_ab = ro(sz_area[s_ia]), ro(sz_area[s_ib])
    s_rad = ro(np.sqrt(np.maximum(np.minimum(s_aa, s_ab), 1.0) / np.pi))
    s_dzf = ro(s_dz.astype(np.float32))
    s_ef = ro(np.hypot((sz_cy[s_ia] + s_dzf * vy_up[s_ia]) - sz_cy[s_ib], (sz_cx[s_ia] + s_dzf * vx_up[s_ia]) - sz_cx[s_ib]) / np.maximum(s_rad, 1.0))
    s_eb = ro(np.hypot((sz_cy[s_ib] - s_dzf * vy_dn[s_ib]) - sz_cy[s_ia], (sz_cx[s_ib] - s_dzf * vx_dn[s_ib]) - sz_cx[s_ia]) / np.maximum(s_rad, 1.0))
    s_em = ro(0.5 * (s_ef + s_eb))
    # Quality loss (lower = better match across ANY dz!)
    qual_loss = ro((s_em - 2.5 * ro(sub_rmin_s)).astype(np.float32))

    s_pk = ro(pk_all[sel_sub])
    ord_pair = ro(np.lexsort((qual_loss, s_pk)))
    spk_ord = ro(s_pk[ord_pair])
    first_pair = ro(np.r_[0, np.flatnonzero(spk_ord[1:] != spk_ord[:-1]) + 1])
    u_pk = ro(spk_ord[first_pair])
    prim = ro(ord_pair[first_pair])
    n_cand = len(prim)

    # Map dz=1 sub-rows and skip-Z (dz>=2) sub-rows onto the n_cand unique pairs!
    dz1_rmin_s = np.zeros(n_cand, dtype=np.float32)
    dz1_em = np.full(n_cand, 5.0, dtype=np.float32)
    skip_rmin_s = np.zeros(n_cand, dtype=np.float32)
    skip_iou_s = np.zeros(n_cand, dtype=np.float32)
    skip_em = np.full(n_cand, 5.0, dtype=np.float32)
    skip_blk = np.zeros(n_cand, dtype=np.float32)
    skip_orph = np.zeros(n_cand, dtype=np.float32)

    m_dz1 = s_dz == 1
    if np.any(m_dz1):
        pos1 = np.searchsorted(u_pk, s_pk[m_dz1])
        dz1_rmin_s[pos1] = sub_rmin_s[m_dz1]
        dz1_em[pos1] = s_em[m_dz1]
    m_skp = s_dz >= 2
    if np.any(m_skp):
        pos2 = np.searchsorted(u_pk, s_pk[m_skp])
        skip_rmin_s[pos2] = sub_rmin_s[m_skp]
        skip_iou_s[pos2] = sub_iou_s[m_skp]
        skip_em[pos2] = s_em[m_skp]
        skip_blk[pos2] = sub_g_blk[m_skp]
        skip_orph[pos2] = sub_g_orph[m_skp]

    # Primary interface arrays
    ia = ro(s_ia[prim])
    ib = ro(s_ib[prim])
    dz = ro(s_dz[prim])
    sa, sb = ro(s_sa[prim]), ro(s_sb[prim])
    za_arr, zb_arr = ro(s_za[prim]), ro(s_zb[prim])
    u_lo = ro((u_pk // np.int64(n_seg)).astype(np.int32))
    u_hi = ro((u_pk % np.int64(n_seg)).astype(np.int32))

    iou_raw = ro(sub_iou_r[prim])
    rmin_raw = ro(sub_rmin_r[prim])
    iou_sh = ro(sub_iou_s[prim])
    rmin_sh = ro(sub_rmin_s[prim])
    gap_self = ro(sub_g_self[prim])
    gap_orphan = ro(sub_g_orph[prim])
    gap_blocker = ro(sub_g_blk[prim])
    gap_bmean = ro(sub_g_bm[prim])

    # Coexistence, 1-hop quotient & 2-hop short-orphan bridge lookups!
    zbits = traj["seg_zbits"]
    coexist = ro(np.bitwise_count(zbits[u_lo] & zbits[u_hi]).sum(axis=1).astype(np.float32))

    q_uk = q1hop["uk"]
    nq = len(q_uk)
    q_pos = np.searchsorted(q_uk, u_pk)
    q_idx_s = np.clip(q_pos, 0, max(nq - 1, 0))
    q_ok = (q_pos < nq) & (q_uk[q_idx_s] == u_pk) if nq > 0 else np.zeros(n_cand, dtype=bool)

    xy_cnt = np.where(q_ok, q1hop["xy_cnt"][q_idx_s], 0.0).astype(np.float32)
    xy_pc_mean = np.where(q_ok, q1hop["xy_pc_mean"][q_idx_s], -1.0).astype(np.float32)
    xy_pc_max = np.where(q_ok, q1hop["xy_pc_max"][q_idx_s], -1.0).astype(np.float32)
    z_pc_min = np.where(q_ok, q1hop["z_pc_min"][q_idx_s], 1.5).astype(np.float32)
    z_pbp_min = np.where(q_ok, q1hop["z_pbp_min"][q_idx_s], 1.5).astype(np.float32)
    z_rbp_min = np.where(q_ok, q1hop["z_rbp_min"][q_idx_s], 1.5).astype(np.float32)
    z_bp_clamp_diff = np.where(z_rbp_min <= 1.0, z_rbp_min - z_pbp_min, 0.0).astype(np.float32)

    br_uk = q1hop["br_uk"]
    nbr = len(br_uk)
    b_pos = np.searchsorted(br_uk, u_pk)
    b_idx_s = np.clip(b_pos, 0, max(nbr - 1, 0))
    b_ok = (b_pos < nbr) & (br_uk[b_idx_s] == u_pk) if nbr > 0 else np.zeros(n_cand, dtype=bool)
    br2_c = np.where(b_ok, np.log1p(q1hop["br_max_c"][b_idx_s]), 0.0).astype(np.float32)
    br2_b = np.where(b_ok, q1hop["br_min_b"][b_idx_s], 1.0).astype(np.float32)

    aa = ro(sz_area[ia])
    ab = ro(sz_area[ib])
    amin = ro(np.minimum(aa, ab))
    amax = ro(np.maximum(aa, ab))
    rad_min = ro(np.sqrt(np.maximum(amin, 1.0) / np.pi))

    afwd_a1 = ro(traj["area_fwd"][1][ia])
    abwd_b1 = ro(traj["area_bwd"][1][ib])
    afwd_adz = ro(np.array([traj["area_fwd"][int(d)][i] for d, i in zip(dz, ia)], dtype=np.float32))
    abwd_bdz = ro(np.array([traj["area_bwd"][int(d)][i] for d, i in zip(dz, ib)], dtype=np.float32))
    hard_end_a = ro((afwd_a1 == 0.0).astype(np.float32))
    hard_end_b = ro((abwd_b1 == 0.0).astype(np.float32))
    drop_a = ro(1.0 - np.minimum(1.5, afwd_adz / np.maximum(aa, 1.0)))
    drop_b = ro(1.0 - np.minimum(1.5, abwd_bdz / np.maximum(ab, 1.0)))
    ma_a, ma_b = ro(traj["ma_up"][ia]), ro(traj["ma_dn"][ib])
    flank_area_ratio = ro(np.minimum(ma_a, ma_b) / np.maximum(np.maximum(ma_a, ma_b), 1.0))
    br_cons_err = ro(np.minimum(np.abs(aa - (afwd_adz + ab)), np.abs(ab - (abwd_bdz + aa))) / np.maximum(amax, 1.0))
    zsp_a, zsp_b = ro(traj["seg_zspan"][sa].astype(np.float32)), ro(traj["seg_zspan"][sb].astype(np.float32))
    vol_a, vol_b = ro(traj["seg_vox"][sa]), ro(traj["seg_vox"][sb])

    dz_f = ro(dz.astype(np.float32))
    norm_efwd = ro(s_ef[prim])
    norm_ebwd = ro(s_eb[prim])
    norm_emean = ro(s_em[prim])
    raw_cdist = ro(np.hypot(sz_cy[ia] - sz_cy[ib], sz_cx[ia] - sz_cx[ib]))
    ta_y, ta_x = ro(vy_up[ia]), ro(vx_up[ia])
    tb_y, tb_x = ro(vy_dn[ib]), ro(vx_dn[ib])
    tan_cos = ro((ta_y * tb_y + ta_x * tb_x + 25.0) / (np.sqrt(ta_y * ta_y + ta_x * ta_x + 25.0) * np.sqrt(tb_y * tb_y + tb_x * tb_x + 25.0)))
    ecc_diff = ro(np.abs(traj["sz_ecc"][ia] - traj["sz_ecc"][ib]))
    orient_dot = ro(traj["sz_cos2"][ia] * traj["sz_cos2"][ib] + traj["sz_sin2"][ia] * traj["sz_sin2"][ib])

    flank_r_diff = ro(np.abs(traj["cr_up"][ia] - traj["cr_dn"][ib]))
    flank_b_min = ro(np.minimum(traj["cb_up"][ia], traj["cb_dn"][ib]))

    align_loss = ro((norm_emean - 2.5 * rmin_sh).astype(np.float32))
    best_out_a = np.full(n_seg, 1e9, dtype=np.float32)
    best_in_b = np.full(n_seg, 1e9, dtype=np.float32)
    np.minimum.at(best_out_a, sa, align_loss)
    np.minimum.at(best_in_b, sb, align_loss)
    margin_a = ro(align_loss - best_out_a[sa])
    margin_b = ro(align_loss - best_in_b[sb])
    is_mut_best = ro(((margin_a <= 1e-4) & (margin_b <= 1e-4)).astype(np.float32))

    # Count total hits for {u_lo, u_hi} across all (za, dz)
    ord_all_pk = np.argsort(pk_all, kind="mergesort")
    pks_all = pk_all[ord_all_pk]
    st_all = np.r_[0, np.flatnonzero(pks_all[1:] != pks_all[:-1]) + 1]
    cnt_all_u = np.diff(np.r_[st_all, len(pks_all)]).astype(np.float32)

    X_cand = np.column_stack([
        # Pillar 1: End-Cap & Area Conservation (12: cols 0..12)
        dz_f, hard_end_a, hard_end_b, hard_end_a * hard_end_b, drop_a, drop_b,
        np.log1p(amin), amin / np.maximum(amax, 1.0), flank_area_ratio, br_cons_err,
        np.log1p(np.minimum(zsp_a, zsp_b)), np.log1p(np.minimum(vol_a, vol_b)),
        # Pillar 2: Multi-Scale (dz1 + skipZ) Trajectory & Shape Alignment (16: cols 12..28)
        raw_cdist / np.maximum(rad_min, 1.0), norm_efwd, norm_ebwd, norm_emean,
        tan_cos, np.minimum(traj["nsup_up"][ia], traj["nsup_dn"][ib]).astype(np.float32),
        iou_raw, rmin_raw, iou_sh, rmin_sh, ecc_diff, orient_dot,
        dz1_rmin_s, dz1_em, skip_rmin_s, skip_em,
        # Pillar 3: Clean Cytoplasm, Gap-Blocker & 2-Hop Short-Orphan Bridge (9: cols 28..37)
        flank_r_diff, flank_b_min, gap_self, gap_orphan, gap_blocker, gap_bmean,
        skip_iou_s, br2_c, br2_b,
        # Pillar 4: Coexistence, Lateral XY Repulsion & Mutual-Best Rank (11: cols 37..48)
        coexist, coexist / np.maximum(np.minimum(zsp_a, zsp_b), 1.0),
        np.log1p(xy_cnt), xy_pc_mean, xy_pc_max,
        z_pc_min, z_pbp_min, z_bp_clamp_diff,
        is_mut_best, np.maximum(margin_a, margin_b), np.log1p(cnt_all_u),
    ]).astype(np.float32)

    feat_names = [
        "dz", "hard_end_a", "hard_end_b", "both_hard_end", "drop_a", "drop_b",
        "log_amin", "area_ratio", "flank_area_ratio", "branch_cons_err", "log_zspan_min", "log_vol_min",
        "norm_raw_cdist", "norm_efwd", "norm_ebwd", "norm_emean", "tan_cos", "nsup_min",
        "iou_raw", "rmin_raw", "iou_shift", "rmin_shift", "ecc_diff", "orient_dot",
        "dz1_rmin_sh", "dz1_emean", "skip_rmin_sh", "skip_emean",
        "flank_r_diff", "flank_b_min", "gap_self", "gap_orphan", "gap_blocker", "gap_bmean",
        "skip_iou_sh", "bridge2hop_log_cnt", "bridge2hop_bmean",
        "coexist_slices", "coexist_frac", "log_xy_cnt", "xy_pc_mean", "xy_pc_max",
        "z_pc_min", "z_pbp_min", "z_bp_clamp_diff", "is_mut_best", "mut_margin_max", "log_nhits",
    ]
    print(f"  [tlqm-v2] extracted {n_cand:,} dual-scale candidates x {X_cand.shape[1]} feats in {time.time()-t0:.2f}s", flush=True)
    return {
        "u_lo": u_lo, "u_hi": u_hi, "sa": sa, "sb": sb,
        "za": za_arr, "zb": zb_arr, "dz": dz,
        "X": ro(X_cand), "feat_names": feat_names,
    }


def solve_tlqm_quotient_multicut(
    n_seg: int,
    dense_seg_of_node: np.ndarray,
    q1hop: dict[str, np.ndarray],
    cand_u_lo: np.ndarray,
    cand_u_hi: np.ndarray,
    p_merge_cand: np.ndarray,
    tau_merge: float,
    lift_weight: float = 1.0,
    xy_rep_scale: float = 1.0,
    mutual_topk: int = 0,
) -> np.ndarray:
    """Coexistence-gated Conflict-Aware Quotient Multicut on Stage-1 3D segments."""
    qa, qb = q1hop["qa"], q1hop["qb"]
    xy_c = ro(np.log1p(q1hop["xy_cnt"].astype(np.float64)))
    xy_excess = ro(np.maximum(0.0, np.where(q1hop["xy_pc_mean"] >= 0, q1hop["xy_pc_mean"], 0.0) - 0.45))
    # Coexistence gate: 0 on 1-2 slice oblique shaft breaks, ramps smoothly to 1.0 on >=6 parallel coexisting slices!
    coex_gate = ro(np.clip((q1hop["q_coexist"].astype(np.float64) - 2.0) / 4.0, 0.0, 1.0))
    base_cost = ro(-xy_rep_scale * coex_gate * xy_c * (xy_excess * 4.0) - 0.02)

    pm = ro(np.clip(p_merge_cand.astype(np.float64), 0.0005, 0.9995))
    cand_cost = lift_weight * (np.log(pm / (1.0 - pm)) - np.log(tau_merge / (1.0 - tau_merge)))

    if mutual_topk > 0:
        pos_mask = cand_cost > 0.0
        if np.any(pos_mask):
            ord_desc = np.argsort(-pm, kind="mergesort")
            cnt_u = np.zeros(n_seg, dtype=np.int32)
            cnt_v = np.zeros(n_seg, dtype=np.int32)
            rank_ok_u = np.zeros(len(cand_cost), dtype=bool)
            rank_ok_v = np.zeros(len(cand_cost), dtype=bool)
            for idx in ord_desc:
                u_i, v_i = int(cand_u_lo[idx]), int(cand_u_hi[idx])
                if cnt_u[u_i] < mutual_topk:
                    rank_ok_u[idx] = True
                cnt_u[u_i] += 1
                if cnt_v[v_i] < mutual_topk:
                    rank_ok_v[idx] = True
                cnt_v[v_i] += 1
            cand_cost = np.where(pos_mask & (~(rank_ok_u & rank_ok_v)), -0.02, cand_cost)

    cand_cost = ro(cand_cost)
    if not np.any(cand_cost > 0.02):
        return ro(dense_seg_of_node.astype(np.uint64))

    keep_lifted = ro((cand_cost > 0.0) | (cand_cost < -1.5))
    all_u = ro(np.concatenate([qa, cand_u_lo[keep_lifted]]).astype(np.int64))
    all_v = ro(np.concatenate([qb, cand_u_hi[keep_lifted]]).astype(np.int64))
    all_c = ro(np.concatenate([base_cost, cand_cost[keep_lifted]]).astype(np.float64))

    keys = ro(all_u * np.int64(n_seg) + all_v)
    order = ro(np.argsort(keys, kind="mergesort"))
    ks, cs = ro(keys[order]), ro(all_c[order])
    starts = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
    uk = ro(ks[starts])
    merged_c = ro(np.add.reduceat(cs, starts))

    q_uv = np.column_stack([uk // np.int64(n_seg), uk % np.int64(n_seg)]).astype(np.uint64)
    q_graph = bic.graph.UndirectedGraph.from_edges(n_seg, q_uv)
    q_lbl = np.asarray(mc.multicut_kernighan_lin(q_graph, merged_c), dtype=np.uint64)
    return ro(q_lbl[dense_seg_of_node])
