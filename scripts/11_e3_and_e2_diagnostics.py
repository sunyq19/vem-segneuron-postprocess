#!/usr/bin/env python3
"""Diagnostic Experiments E3 & E2 on vol10 and vol11:
  - E3: GT Internal Hole Consistency Audit on vol11 (B1-B8)
        Compares raw vol11_1120 vs holefill64 vs holefill_03pct vs holefill_all_enclosed0.
        Re-evaluates M0_FRMC, WZ_HGB12, MC_RF12_RAMA, WZ+TLQM-v2, MC_RF12+TLQM-v2,
        and re-checks 0 < fg_frac < 0.5 fragment counts & GT==0 cytoplasm stats.
  - E2: Exact Candidate-Set GT Oracle Ceiling & Bottleneck Anatomy (on vol10 & vol11, for both WZ_HGB12 & MC_RF12_RAMA)
        Measures exact VI ceilings for:
          1) TLQM-v2 Achieved (48-feat learned)
          2) TLQM-v2 Candidate-Set GT Oracle (Greedy-UF & Quotient-MC on existing candidates ONLY)
          3) Step-by-step Candidate Filter Relaxation Oracles:
             - Existing TLQM-v2 candidates
             - + Remove drop>=0.20 filter
             - + Remove min_slice_area>=20 filter (down to >=4 px)
             - + Remove dist<=max(28,2.2r) & z_margin=4 (any >=10 px overlap within dz in {1,2,3})
             - + Expand dz up to 6
          4) Physical Split Anatomy of True Recoverable Pairs:
             - Direct 1-hop Z interface cuts (S_a and S_b share a 6-conn Z edge!)
             - 1-slice / 2-slice true Z gaps (S_a -> orphan S_m -> S_b, no direct Z edge between S_a & S_b)
             - Pure XY / long-gap splits
          5) All-Pair Pure Stage-1 Quotient Oracle (upper bound of ANY post-merger without splitting Stage-1)

All reused arrays are marked ro() for Python 3.14 + NumPy 2.2.6 safety.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import elf.segmentation.gasp as gasp
import numpy as np
import tifffile
from scipy import ndimage as ndi

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
import rama_py  # noqa: E402
import tlqm_pipeline as tlqm  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
V10_RAG = ROOT / "shared_rag"
V11_RAG = ROOT / "vol11_shared_rag"
P1_DIR = ROOT / "diag_part1_fair_baselines"
TLQM_DIR = ROOT / "tlqm_v2_results"
VOL11_GT_DIR = ROOT / "vol11_gt"
OUT_DIR = ROOT / "diag_e1_e5"

VOL10_BLOCKS = [
    ("B1", (64, 232), (128, 896), (128, 896)),
    ("B2", (64, 232), (128, 896), (826, 1594)),
    ("B3", (64, 232), (866, 1634), (128, 896)),
    ("B4", (64, 232), (866, 1634), (826, 1594)),
    ("B5", (228, 396), (128, 896), (128, 896)),
    ("B6", (228, 396), (128, 896), (826, 1594)),
    ("B7", (228, 396), (866, 1634), (128, 896)),
    ("B8", (228, 396), (866, 1634), (826, 1594)),
]
VOL11_BLOCKS = [
    ("B1", (32, 160), (64, 576), (64, 576)),
    ("B2", (32, 160), (64, 576), (552, 1064)),
    ("B3", (32, 160), (552, 1064), (64, 576)),
    ("B4", (32, 160), (552, 1064), (552, 1064)),
    ("B5", (156, 284), (64, 576), (64, 576)),
    ("B6", (156, 284), (64, 576), (552, 1064)),
    ("B7", (156, 284), (552, 1064), (64, 576)),
    ("B8", (156, 284), (552, 1064), (552, 1064)),
]

STRUCT_2D_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)


def ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def dense_relabel(lbl: np.ndarray) -> np.ndarray:
    _, inv = np.unique(lbl, return_inverse=True)
    return ro(inv.astype(np.int32))


def build_contingency(frag_arr: np.ndarray, gt_arr: np.ndarray):
    pair_chunks, cnt_chunks = [], []
    for z in range(gt_arr.shape[0]):
        g = ro(gt_arr[z].ravel().copy())
        m = ro(g != 0)
        if not np.any(m):
            continue
        f = ro(frag_arr[z].ravel()[m].astype(np.uint64, copy=True))
        gv = ro(g[m].astype(np.uint64, copy=True))
        keys = (f << np.uint64(32)) | gv
        uk, uc = np.unique(keys, return_counts=True)
        pair_chunks.append(uk)
        cnt_chunks.append(uc.astype(np.int64, copy=False))
    all_keys = ro(np.concatenate(pair_chunks))
    all_cnts = ro(np.concatenate(cnt_chunks))
    order = ro(np.argsort(all_keys, kind="mergesort"))
    all_keys, all_cnts = ro(all_keys[order]), ro(all_cnts[order])
    starts = ro(np.r_[0, np.flatnonzero(all_keys[1:] != all_keys[:-1]) + 1])
    uk = ro(all_keys[starts])
    uc = ro(np.add.reduceat(all_cnts, starts))
    return ro((uk >> np.uint64(32)).astype(np.uint32)), ro((uk & np.uint64(0xFFFFFFFF)).astype(np.uint32)), ro(uc)


def eval_cont(frag_ids, gt_ids, counts, node_labels) -> dict:
    pred_ids = ro(node_labels[frag_ids].astype(np.uint64, copy=True))
    u_pred, inv_p = np.unique(pred_ids, return_inverse=True)
    u_gt, inv_g = np.unique(gt_ids, return_inverse=True)
    inv_p, inv_g = ro(inv_p), ro(inv_g)
    n_p, n_g = len(u_pred), len(u_gt)
    keys = ro(inv_p.astype(np.uint64) * np.uint64(n_g) + inv_g.astype(np.uint64))
    order = ro(np.argsort(keys))
    keys, c_sorted = ro(keys[order]), ro(counts[order])
    starts = ro(np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1])
    uk = ro(keys[starts])
    p_ij = ro(np.add.reduceat(c_sorted, starts).astype(np.float64))
    row_p = ro((uk // np.uint64(n_g)).astype(np.int64))
    col_g = ro((uk % np.uint64(n_g)).astype(np.int64))
    N = float(p_ij.sum())
    a_g = ro(np.bincount(col_g, weights=p_ij, minlength=n_g))
    b_p = ro(np.bincount(row_p, weights=p_ij, minlength=n_p))
    vi_split = float(np.sum((p_ij / N) * np.log2(a_g[col_g] / p_ij)))
    vi_merge = float(np.sum((p_ij / N) * np.log2(b_p[row_p] / p_ij)))
    vi_total = vi_split + vi_merge
    sum_pij2 = float(np.sum(p_ij * p_ij))
    precision = sum_pij2 / float(np.sum(b_p * b_p))
    recall = sum_pij2 / float(np.sum(a_g * a_g))
    fscore = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    are = 1.0 - fscore
    return {
        "vi_split": vi_split,
        "vi_merge": vi_merge,
        "vi_total": vi_total,
        "arand": are,
        "cremi": float(np.sqrt(max(0.0, are) * max(0.0, vi_total))),
    }


def eval_blocks(block_conts: dict, nl: np.ndarray) -> dict:
    bm = {b: eval_cont(*bc, nl) for b, bc in block_conts.items()}
    return {
        "mean_vi": round(float(np.mean([m["vi_total"] for m in bm.values()])), 4),
        "mean_split": round(float(np.mean([m["vi_split"] for m in bm.values()])), 4),
        "mean_merge": round(float(np.mean([m["vi_merge"] for m in bm.values()])), 4),
        "mean_arand": round(float(np.mean([m["arand"] for m in bm.values()])), 4),
        "mean_cremi": round(float(np.mean([m["cremi"] for m in bm.values()])), 4),
    }


def prob_to_cost(probs: np.ndarray, beta: float, weights: np.ndarray | None, exp: float) -> np.ndarray:
    p = ro(0.998 * np.clip(probs.astype(np.float64), 0.0, 1.0) + 0.001)
    c = ro(np.log((1.0 - p) / p) + np.log((1.0 - beta) / beta))
    if weights is not None and exp != 0.0:
        w = ro(weights.astype(np.float64) / float(weights.max()))
        if exp != 1.0:
            w = ro(w ** exp)
        c = ro(c * w)
    return c


def rama_qkl(uv: np.ndarray, costs_f64: np.ndarray) -> np.ndarray:
    opts = rama_py.multicut_solver_options("PD+")
    opts.verbose = False
    lbl = np.asarray(
        rama_py.rama_cuda(
            np.ascontiguousarray(uv[:, 0], dtype=np.int32),
            np.ascontiguousarray(uv[:, 1], dtype=np.int32),
            np.ascontiguousarray(costs_f64, dtype=np.float32),
            opts,
        )[0],
        dtype=np.uint64,
    )
    _, dense = np.unique(lbl, return_inverse=True)
    dense = ro(dense)
    n_q = int(dense.max()) + 1
    qu = ro(dense[uv[:, 0]].astype(np.uint64))
    qv = ro(dense[uv[:, 1]].astype(np.uint64))
    mask = ro(qu != qv)
    if np.any(mask):
        a = ro(np.minimum(qu[mask], qv[mask]))
        b = ro(np.maximum(qu[mask], qv[mask]))
        keys = ro(a * np.uint64(n_q) + b)
        order = ro(np.argsort(keys))
        keys, c_ord = ro(keys[order]), ro(costs_f64[mask][order])
        starts = ro(np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1])
        uk = ro(keys[starts])
        q_costs = ro(np.add.reduceat(c_ord, starts))
        q_uv = np.column_stack((uk // np.uint64(n_q), uk % np.uint64(n_q))).astype(np.uint64)
        q_graph = bic.graph.UndirectedGraph.from_edges(n_q, q_uv)
        q_obj = bic.graph.multicut.MulticutObjective(q_graph, q_costs)
        q_lbl = np.asarray(bic.graph.multicut.KernighanLinMulticut().optimize(q_obj), dtype=np.uint64)
        lbl = q_lbl[dense]
    return ro(lbl)


def waterz_mean(graph, probs: np.ndarray, thr: float, edge_sizes: np.ndarray) -> np.ndarray:
    res = gasp.run_GASP(graph, thr - probs, linkage_criteria="mean", edge_sizes=edge_sizes)
    return ro(np.asarray(res[0], dtype=np.uint64))


def fill_holes_variants_3d_crop(gt_crop: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Build 3 hole-filled GT variants on a (Z, Y, X) block crop:
      1) hf64: strictly enclosed 2D GT==0 holes with <= 64 pixels
      2) hf03pct: strictly enclosed 2D holes (< 3% of 3D label total pixels)
      3) hf_all0: ALL strictly enclosed 2D GT==0 holes of ANY size
    """
    gt_hf64 = gt_crop.copy()
    gt_hf03 = gt_crop.copy()
    gt_hfall0 = gt_crop.copy()

    fg_vals = gt_crop[gt_crop != 0]
    u_lbl, u_cnt = np.unique(fg_vals, return_counts=True)
    lbl_tot = {int(k): int(v) for k, v in zip(u_lbl, u_cnt)}

    n_holes_64, vox_64 = 0, 0
    n_holes_03, vox_03 = 0, 0
    n_holes_all0, vox_all0, max_hole_all0 = 0, 0, 0

    Z, Y, X = gt_crop.shape
    for z in range(Z):
        sl = gt_crop[z]
        u_sl, inv_sl = np.unique(sl, return_inverse=True)
        if len(u_sl) <= 1 and u_sl[0] == 0:
            continue
        inv_2d = inv_sl.reshape(Y, X)
        start_idx = 1 if u_sl[0] == 0 else 0
        objs = ndi.find_objects(inv_2d, max_label=len(u_sl) - 1)
        for dense_id in range(start_idx, len(u_sl)):
            sl_box = objs[dense_id - 1]
            if sl_box is None:
                continue
            sy, sx = sl_box
            if (sy.stop - sy.start) < 3 or (sx.stop - sx.start) < 3:
                continue
            lbl_val = int(u_sl[dense_id])
            sub_orig = sl[sy, sx]
            inst_mask = (sub_orig == lbl_val)
            comp_cc, n_comp = ndi.label(inst_mask, structure=STRUCT_2D_4)
            comp_objs = ndi.find_objects(comp_cc, max_label=n_comp)
            thr_03 = 0.03 * float(lbl_tot.get(lbl_val, 0))
            for cid, cbox in enumerate(comp_objs, start=1):
                if cbox is None:
                    continue
                csy, csx = cbox
                if (csy.stop - csy.start) < 3 or (csx.stop - csx.start) < 3:
                    continue
                sub_c = sub_orig[csy, csx]
                other_m = (sub_c != lbl_val)
                if not np.any(other_m):
                    continue
                hole_cc, n_hole = ndi.label(other_m, structure=STRUCT_2D_4)
                if n_hole == 0:
                    continue
                border_ids = set(np.unique(hole_cc[0, :]).tolist())
                border_ids.update(np.unique(hole_cc[-1, :]).tolist())
                border_ids.update(np.unique(hole_cc[:, 0]).tolist())
                border_ids.update(np.unique(hole_cc[:, -1]).tolist())
                border_ids.discard(0)
                if len(border_ids) == n_hole:
                    continue
                hole_objs = ndi.find_objects(hole_cc, max_label=n_hole)
                gy0, gx0 = sy.start + csy.start, sx.start + csx.start
                for hid in range(1, n_hole + 1):
                    if hid in border_ids:
                        continue
                    hbox = hole_objs[hid - 1]
                    if hbox is None:
                        continue
                    hsy, hsx = hbox
                    hm = (hole_cc[hsy, hsx] == hid)
                    hpix = int(hm.sum())
                    orig_vals = sub_c[hsy, hsx][hm]
                    all_zero = bool(np.all(orig_vals == 0))
                    ys = slice(gy0 + hsy.start, gy0 + hsy.stop)
                    xs = slice(gx0 + hsx.start, gx0 + hsx.stop)
                    if all_zero and hpix <= 64:
                        gt_hf64[z, ys, xs][hm] = lbl_val
                        n_holes_64 += 1
                        vox_64 += hpix
                    if hpix < thr_03:
                        gt_hf03[z, ys, xs][hm] = lbl_val
                        n_holes_03 += 1
                        vox_03 += hpix
                    if all_zero:
                        gt_hfall0[z, ys, xs][hm] = lbl_val
                        n_holes_all0 += 1
                        vox_all0 += hpix
                        if hpix > max_hole_all0:
                            max_hole_all0 = hpix

    stats = {
        "fg_voxels_raw": int(len(fg_vals)),
        "hf64_holes": n_holes_64,
        "hf64_voxels": vox_64,
        "hf03pct_holes": n_holes_03,
        "hf03pct_voxels": vox_03,
        "hfall0_holes": n_holes_all0,
        "hfall0_voxels": vox_all0,
        "hfall0_max_hole_px": max_hole_all0,
    }
    return ro(gt_hf64), ro(gt_hf03), ro(gt_hfall0), stats


def seg_majority_in_block(dense_seg: np.ndarray, n_seg: int, bc: tuple[np.ndarray, np.ndarray, np.ndarray], pur_thr: float = 0.85):
    bf, bg, bcnt = bc
    sf = ro(dense_seg[bf].astype(np.int64))
    u_g, inv_g = np.unique(bg, return_inverse=True)
    inv_g = ro(inv_g)
    ng = len(u_g)
    keys = ro(sf * np.int64(ng) + inv_g.astype(np.int64))
    order = ro(np.argsort(keys, kind="mergesort"))
    ks, cs = ro(keys[order]), ro(bcnt[order])
    starts = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
    uk = ro(ks[starts])
    uc = ro(np.add.reduceat(cs, starts))
    s_id = ro((uk // np.int64(ng)).astype(np.int32))
    g_id = ro(u_g[(uk % np.int64(ng)).astype(np.int64)])

    o2 = ro(np.lexsort((-uc, s_id)))
    so2, go2, co2 = ro(s_id[o2]), ro(g_id[o2]), ro(uc[o2])
    first = ro(np.r_[0, np.flatnonzero(so2[1:] != so2[:-1]) + 1])
    smaj = np.zeros(n_seg, dtype=np.uint32); smaj[so2[first]] = go2[first]; smaj = ro(smaj)
    stop = np.zeros(n_seg, dtype=np.int64); stop[so2[first]] = co2[first]; stop = ro(stop)
    stot = ro(np.bincount(s_id, weights=uc, minlength=n_seg))
    spur = ro(stop / np.maximum(stot, 1))
    spure = ro((smaj > 0) & (spur >= pur_thr))
    return smaj, spur, spure, stot


def evaluate_e2_ceilings_for_volume(
    vol_name: str,
    ws: np.ndarray,
    uv: np.ndarray,
    iz: np.ndarray,
    sl_node: np.ndarray,
    ns: dict,
    geom: dict,
    rest_aff: np.ndarray,
    pure_aff: np.ndarray,
    base_probs: np.ndarray,
    base_nl: np.ndarray,
    achieved_nl: np.ndarray,
    blocks_spec: list,
    block_conts: dict,
    block_gt_crops: dict,
    roi_origin_zyx: tuple[int, int, int],
) -> dict:
    """Exact per-block & global E2 ceiling audit so unstitched block IDs in vol11 NEVER collide!"""
    oz, oy, ox = roi_origin_zyx
    dense_seg = dense_relabel(base_nl)
    n_seg = int(dense_seg.max()) + 1
    traj = tlqm.build_segment_trajectory_state(dense_seg, sl_node, ns, geom, ws.shape[0])
    q1hop = tlqm.build_quotient_1hop_stats(
        uv, iz, dense_seg, base_probs, rest_aff, pure_aff,
        traj["seg_zbits"], traj["seg_zspan"], traj["seg_b_mean"], n_seg,
    )
    cands_default = tlqm.extract_tlqm_candidates_and_features(ws, dense_seg, ns, traj, q1hop)
    u_lo_def, u_hi_def = cands_default["u_lo"], cands_default["u_hi"]

    # Also build relaxed candidate sets across the ROI!
    sz_seg, sz_z, sz_area = traj["sz_seg"], traj["sz_z"], traj["sz_area"]
    sz_cy, sz_cx = traj["sz_cy"], traj["sz_cx"]
    vy_up, vx_up = traj["vy_up"], traj["vx_up"]
    vy_dn, vx_dn = traj["vy_dn"], traj["vx_dn"]
    Z = ws.shape[0]
    z_order = ro(np.argsort(sz_z, kind="mergesort"))
    z_sorted = ro(sz_z[z_order])
    z_bounds = np.searchsorted(z_sorted, np.arange(Z + 1))

    from scipy.spatial import cKDTree

    def gen_relaxed_pairs(z_margin: int, min_area: float, require_drop: bool, loose_dist: bool, max_dz: int) -> tuple[np.ndarray, np.ndarray]:
        pa_l, pb_l = [], []
        for za in range(z_margin, Z - z_margin):
            ra_all = z_order[z_bounds[za]:z_bounds[za + 1]]
            ra0 = ra_all[sz_area[ra_all] >= min_area]
            if len(ra0) == 0:
                continue
            aa = sz_area[ra0]
            rad_a = np.sqrt(aa / np.pi)
            for dz in range(1, max_dz + 1):
                zb = za + dz
                if zb >= Z or zb >= Z - z_margin + 1:
                    continue
                rb_all = z_order[z_bounds[zb]:z_bounds[zb + 1]]
                rb0 = rb_all[sz_area[rb_all] >= min_area]
                if len(rb0) == 0:
                    continue
                pred_ya = sz_cy[ra0] + float(dz) * vy_up[ra0]
                pred_xa = sz_cx[ra0] + float(dz) * vx_up[ra0]
                rad_q = 80.0 if loose_dist else 55.0
                tree_b = cKDTree(np.column_stack([sz_cy[rb0], sz_cx[rb0]]))
                hits = tree_b.query_ball_point(np.column_stack([pred_ya, pred_xa]), r=rad_q)
                la_i, lb_i = [], []
                for idx_a, nbs in enumerate(hits):
                    if nbs:
                        la_i.extend([idx_a] * len(nbs))
                        lb_i.extend(nbs)
                if not la_i:
                    continue
                la = np.asarray(la_i, dtype=np.int32)
                lb = np.asarray(lb_i, dtype=np.int32)
                ra, rb = ra0[la], rb0[lb]
                sa, sb = sz_seg[ra], sz_seg[rb]
                keep = sa != sb
                if require_drop and dz <= 3:
                    drop_up = 1.0 - (traj["area_fwd"][dz][ra0][la] / np.maximum(aa[la], 1.0))
                    ab = sz_area[rb0]
                    drop_dn = 1.0 - (traj["area_bwd"][dz][rb0][lb] / np.maximum(ab[lb], 1.0))
                    keep = keep & ((drop_up >= 0.20) | (drop_dn >= 0.20))
                if not np.any(keep):
                    continue
                la, lb, ra, rb = la[keep], lb[keep], ra[keep], rb[keep]
                if not loose_dist:
                    ab_k = sz_area[rb]
                    df = np.hypot(pred_ya[la] - sz_cy[rb], pred_xa[la] - sz_cx[rb])
                    db = np.hypot((sz_cy[rb] - float(dz) * vy_dn[rb]) - sz_cy[ra], (sz_cx[rb] - float(dz) * vx_dn[rb]) - sz_cx[ra])
                    r_sum = rad_a[la] + np.sqrt(ab_k / np.pi)
                    k2 = np.minimum(df, db) <= np.maximum(28.0, 2.2 * r_sum)
                    ra, rb = ra[k2], rb[k2]
                if len(ra):
                    s1, s2 = sz_seg[ra], sz_seg[rb]
                    pa_l.append(np.minimum(s1, s2))
                    pb_l.append(np.maximum(s1, s2))
        if not pa_l:
            return ro(np.zeros(0, dtype=np.int32)), ro(np.zeros(0, dtype=np.int32))
        pa = np.concatenate(pa_l).astype(np.int64)
        pb = np.concatenate(pb_l).astype(np.int64)
        uk = ro(np.unique(pa * np.int64(n_seg) + pb))
        return ro((uk // np.int64(n_seg)).astype(np.int32)), ro((uk % np.int64(n_seg)).astype(np.int32))

    # Build progressively relaxed candidate sets:
    p_nodrop = gen_relaxed_pairs(z_margin=4, min_area=20.0, require_drop=False, loose_dist=False, max_dz=3)
    p_noarea = gen_relaxed_pairs(z_margin=4, min_area=3.0, require_drop=False, loose_dist=False, max_dz=3)
    p_nodist = gen_relaxed_pairs(z_margin=0, min_area=1.0, require_drop=False, loose_dist=True, max_dz=3)
    p_dz6    = gen_relaxed_pairs(z_margin=0, min_area=1.0, require_drop=False, loose_dist=True, max_dz=6)

    # Identify which 1-hop quotient pairs share a direct Z-edge vs XY-edge
    q_uk = q1hop["uk"]
    q_has_z = ro(q1hop["z_cnt"] > 0)
    z_q_uk = ro(q_uk[q_has_z])
    xy_q_uk = ro(q_uk[q1hop["xy_cnt"] > 0])

    # Evaluate every ceiling per block cleanly (using exact block GT majority + purity >= 0.85)
    base_ev = eval_blocks(block_conts, base_nl)
    ach_ev = eval_blocks(block_conts, achieved_nl)

    def eval_pair_oracle_per_block(u_a: np.ndarray, u_b: np.ndarray, use_qmc: bool = False, pur_thr: float = 0.85) -> dict:
        vis, sps, mgs = [], [], []
        pos_cnt_total = 0
        for bname, _z, _y, _x in blocks_spec:
            bc = block_conts[bname]
            smaj, _, spure, _ = seg_majority_in_block(dense_seg, n_seg, bc, pur_thr=pur_thr)
            y_pos = ro(spure[u_a] & spure[u_b] & (smaj[u_a] == smaj[u_b]))
            pos_cnt_total += int(y_pos.sum())
            if not np.any(y_pos):
                m = eval_cont(*bc, base_nl)
            elif use_qmc:
                pm = np.where(y_pos, 0.999, 0.001)
                nl_b = tlqm.solve_tlqm_quotient_multicut(
                    n_seg, dense_seg, q1hop, u_a, u_b, ro(pm),
                    tau_merge=0.50, lift_weight=2.0, xy_rep_scale=1.0, mutual_topk=0,
                )
                m = eval_cont(*bc, nl_b)
            else:
                g_uf = bic.graph.UndirectedGraph.from_edges(n_seg, np.column_stack([u_a[y_pos], u_b[y_pos]]).astype(np.uint64))
                cc = ro(np.asarray(bic.graph.connected_components(g_uf), dtype=np.uint64))
                m = eval_cont(*bc, ro(cc[dense_seg]))
            vis.append(m["vi_total"]); sps.append(m["vi_split"]); mgs.append(m["vi_merge"])
        return {
            "mean_vi": round(float(np.mean(vis)), 4),
            "mean_split": round(float(np.mean(sps)), 4),
            "mean_merge": round(float(np.mean(mgs)), 4),
            "delta_vi": round(float(np.mean(vis)) - base_ev["mean_vi"], 4),
            "pos_pairs_sum_blocks": pos_cnt_total,
        }

    # Also measure physical split anatomy per block:
    #   1) Direct 1-hop Z-edge pure merges (S_a & S_b ALREADY touch across a 6-conn Z edge!)
    #   2) Direct 1-hop Z+XY pure merges (S_a & S_b touch in 6-conn RAG!)
    #   3) Clean Skip-Z2 voxel-overlap ceiling (reproducing 08b)
    #   4) All-Pair Pure Stage-1 Quotient Oracle (merge ALL pure>=0.85 segments with same smaj!)
    #   5) All-Pair Majority Stage-1 Quotient Oracle (pur>=0.50, even impure Stage-1 segments!)
    qa_z = ro((z_q_uk // np.int64(n_seg)).astype(np.int32))
    qb_z = ro((z_q_uk % np.int64(n_seg)).astype(np.int32))
    qa_all1 = q1hop["qa"]
    qb_all1 = q1hop["qb"]

    all_pure85_vis, all_pure85_sps, all_pure85_mgs = [], [], []
    all_maj50_vis, all_maj50_sps, all_maj50_mgs = [], [], []
    skipz2_vox_vis = []

    for bname, (z0, z1), (y0, y1), (x0, x1) in blocks_spec:
        bc = block_conts[bname]
        smaj85, _, spure85, _ = seg_majority_in_block(dense_seg, n_seg, bc, pur_thr=0.85)
        # All-pair pure>=0.85 Stage-1 Oracle: map every pure segment s -> smaj85[s] + offset, leave impure unique!
        seg_map85 = np.arange(10_000_000, 10_000_000 + n_seg, dtype=np.uint64)
        seg_map85[spure85] = smaj85[spure85].astype(np.uint64)
        m85 = eval_cont(*bc, ro(seg_map85[dense_seg]))
        all_pure85_vis.append(m85["vi_total"]); all_pure85_sps.append(m85["vi_split"]); all_pure85_mgs.append(m85["vi_merge"])

        smaj50, _, spure50, _ = seg_majority_in_block(dense_seg, n_seg, bc, pur_thr=0.50)
        seg_map50 = np.arange(10_000_000, 10_000_000 + n_seg, dtype=np.uint64)
        seg_map50[spure50] = smaj50[spure50].astype(np.uint64)
        m50 = eval_cont(*bc, ro(seg_map50[dense_seg]))
        all_maj50_vis.append(m50["vi_total"]); all_maj50_sps.append(m50["vi_split"]); all_maj50_mgs.append(m50["vi_merge"])

        # Exact Clean Skip-Z2 voxel overlap on this block
        gt_c = block_gt_crops[bname]
        ws_c = ws[z0 - oz:z1 - oz, y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        seg_c = dense_seg[ws_c]
        sk_a, sk_b = [], []
        for lz in range(gt_c.shape[0] - 2):
            g0 = ro(gt_c[lz].ravel().copy()); g2 = ro(gt_c[lz + 2].ravel().copy())
            s0 = ro(seg_c[lz].ravel().copy()); s2 = ro(seg_c[lz + 2].ravel().copy())
            ms = ro((g0 > 0) & (g0 == g2) & (s0 != s2))
            if not np.any(ms):
                continue
            a = np.minimum(s0[ms], s2[ms]).astype(np.int64)
            b = np.maximum(s0[ms], s2[ms]).astype(np.int64)
            uk_p, cnt_p = np.unique(a * np.int64(n_seg) + b, return_counts=True)
            uk_p = ro(uk_p[cnt_p >= 10])
            if len(uk_p):
                ua = ro((uk_p // np.int64(n_seg)).astype(np.int32))
                ub = ro((uk_p % np.int64(n_seg)).astype(np.int32))
                ok_p = spure85[ua] & spure85[ub] & (smaj85[ua] == smaj85[ub])
                if np.any(ok_p):
                    sk_a.append(ua[ok_p]); sk_b.append(ub[ok_p])
        if sk_a:
            g_sk = bic.graph.UndirectedGraph.from_edges(n_seg, np.column_stack([np.concatenate(sk_a), np.concatenate(sk_b)]).astype(np.uint64))
            cc_sk = ro(np.asarray(bic.graph.connected_components(g_sk), dtype=np.uint64))
            skipz2_vox_vis.append(eval_cont(*bc, ro(cc_sk[dense_seg]))["vi_total"])
        else:
            skipz2_vox_vis.append(eval_cont(*bc, base_nl)["vi_total"])

    res = {
        "volume": vol_name,
        "n_stage1_segs": n_seg,
        "n_tlqm_v2_cands": int(len(u_lo_def)),
        "0_stage1_baseline": base_ev,
        "1_tlqm_v2_achieved": {**ach_ev, "delta_vi": round(ach_ev["mean_vi"] - base_ev["mean_vi"], 4)},
        "2a_cand_gt_oracle_qmc_pur85": eval_pair_oracle_per_block(u_lo_def, u_hi_def, use_qmc=True, pur_thr=0.85),
        "2b_cand_gt_oracle_uf_pur85": eval_pair_oracle_per_block(u_lo_def, u_hi_def, use_qmc=False, pur_thr=0.85),
        "2c_cand_gt_oracle_uf_pur70": eval_pair_oracle_per_block(u_lo_def, u_hi_def, use_qmc=False, pur_thr=0.70),
        "3a_relax_remove_drop20": eval_pair_oracle_per_block(*p_nodrop, use_qmc=False, pur_thr=0.85),
        "3b_relax_remove_min_area20": eval_pair_oracle_per_block(*p_noarea, use_qmc=False, pur_thr=0.85),
        "3c_relax_remove_dist_zmargin_dz3": eval_pair_oracle_per_block(*p_nodist, use_qmc=False, pur_thr=0.85),
        "3d_relax_expand_dz6": eval_pair_oracle_per_block(*p_dz6, use_qmc=False, pur_thr=0.85),
        "4a_physical_1hop_Z_only_pur85": eval_pair_oracle_per_block(qa_z, qb_z, use_qmc=False, pur_thr=0.85),
        "4b_physical_1hop_Z_or_XY_pur85": eval_pair_oracle_per_block(qa_all1, qb_all1, use_qmc=False, pur_thr=0.85),
        "4c_clean_skipz2_vox10_pur85": {
            "mean_vi": round(float(np.mean(skipz2_vox_vis)), 4),
            "delta_vi": round(float(np.mean(skipz2_vox_vis)) - base_ev["mean_vi"], 4),
        },
        "5a_allpair_stage1_quotient_pur85": {
            "mean_vi": round(float(np.mean(all_pure85_vis)), 4),
            "mean_split": round(float(np.mean(all_pure85_sps)), 4),
            "mean_merge": round(float(np.mean(all_pure85_mgs)), 4),
            "delta_vi": round(float(np.mean(all_pure85_vis)) - base_ev["mean_vi"], 4),
        },
        "5b_allpair_stage1_quotient_pur50": {
            "mean_vi": round(float(np.mean(all_maj50_vis)), 4),
            "mean_split": round(float(np.mean(all_maj50_sps)), 4),
            "mean_merge": round(float(np.mean(all_maj50_mgs)), 4),
            "delta_vi": round(float(np.mean(all_maj50_vis)) - base_ev["mean_vi"], 4),
        },
    }
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print("=== [Part 1: E3 — vol11 GT Holefill Consistency Audit] ===", flush=True)
    ws11 = np.load(V11_RAG / "watershed.npy", mmap_mode="r")
    uv11 = ro(np.load(V11_RAG / "uv_ids.npy"))
    iz11 = ro(np.load(V11_RAG / "is_z_edge.npy"))
    sl11 = ro(np.load(V11_RAG / "slice_of_node.npy"))
    rest11 = ro(np.load(V11_RAG / "aff_feats.npy"))
    pure11 = ro(np.load(V11_RAG / "pure_aff_feats.npy"))
    ns11_npz = np.load(V11_RAG / "node_stats.npz")
    ns11 = {k: ro(ns11_npz[k]) for k in ns11_npz.files}
    geom11 = tlqm.compute_or_load_node_2d_geom(V11_RAG, ws11, len(sl11))

    g11 = bic.graph.UndirectedGraph.from_edges(len(sl11), uv11)
    cnt11 = ro(rest11[:, 11].astype(np.float64))
    phys11 = ro(np.where(iz11, cnt11, cnt11 * 5.0))
    p11_p1 = np.load(P1_DIR / "vol11_predicted_probs.npz")
    p11_hgb = ro(p11_p1["hgb"])
    p11_rf = ro(p11_p1["rf"])
    bprob11 = ro(rest11[:, 0].astype(np.float64))

    # Reconstruct MC_bprob_RAMA (fair matched scalar baseline: cnt^1.0, beta=0.45 -> 0.5306), WZ_HGB12, MC_RF12_RAMA, and load frozen TLQM-v2 models
    nl11_m0 = rama_qkl(uv11, prob_to_cost(bprob11, 0.45, cnt11, 1.0))
    nl11_wz = waterz_mean(g11, p11_hgb, 0.35, phys11)
    nl11_rf = rama_qkl(uv11, prob_to_cost(p11_rf, 0.65, cnt11, 0.5))

    tlqm_models = pickle.loads((TLQM_DIR / "tlqm_frozen_models.pkl").read_bytes())

    def run_frozen_tlqm11(base_p, base_nl, tr_dict):
        ds = dense_relabel(base_nl)
        ns_cnt = int(ds.max()) + 1
        trj = tlqm.build_segment_trajectory_state(ds, sl11, ns11, geom11, ws11.shape[0])
        q1 = tlqm.build_quotient_1hop_stats(uv11, iz11, ds, base_p, rest11, pure11, trj["seg_zbits"], trj["seg_zspan"], trj["seg_b_mean"], ns_cnt)
        cd = tlqm.extract_tlqm_candidates_and_features(ws11, ds, ns11, trj, q1)
        cf_u, cf_w = tr_dict["clf_final"]
        pm = ro(0.5 * (cf_u.predict_proba(cd["X"])[:, 1] + cf_w.predict_proba(cd["X"])[:, 1]))
        cfg = tr_dict["best_cfg"]
        return tlqm.solve_tlqm_quotient_multicut(ns_cnt, ds, q1, cd["u_lo"], cd["u_hi"], pm, tau_merge=cfg["tau"], lift_weight=1.0, xy_rep_scale=cfg["xy_rep_scale"], mutual_topk=cfg["mutual_topk"])

    nl11_wz_tlqm = run_frozen_tlqm11(p11_hgb, nl11_wz, tlqm_models["b1_wz"])
    nl11_rf_tlqm = run_frozen_tlqm11(p11_rf, nl11_rf, tlqm_models["b2_mcrf"])

    conts_raw, conts_hf64, conts_hf03, conts_hfall0 = {}, {}, {}, {}
    v11_gt_crops_raw = {}
    hole_stats_per_block = {}
    b1_lowfg_audit = {}

    for bname, (z0, z1), (y0, y1), (x0, x1) in VOL11_BLOCKS:
        gt_c = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint32)
        with tifffile.TiffFile(VOL11_GT_DIR / f"vol11_{bname}_1120.tif") as tf:
            for i, gz in enumerate(range(z0, z1)):
                gt_c[i] = tf.pages[gz].asarray()[y0:y1, x0:x1]
        gt_c = ro(gt_c)
        v11_gt_crops_raw[bname] = gt_c
        hf64, hf03, hfall0, hst = fill_holes_variants_3d_crop(gt_c)
        hole_stats_per_block[bname] = hst
        ws_c = ws11[z0:z1, y0:y1, x0:x1]
        conts_raw[bname] = build_contingency(ws_c, gt_c)
        conts_hf64[bname] = build_contingency(ws_c, hf64)
        conts_hf03[bname] = build_contingency(ws_c, hf03)
        conts_hfall0[bname] = build_contingency(ws_c, hfall0)
        print(
            f"  [vol11_{bname}] fg={hst['fg_voxels_raw']:,} | hf64: {hst['hf64_holes']} holes ({hst['hf64_voxels']:,} px) | "
            f"hf03pct: {hst['hf03pct_holes']} holes ({hst['hf03pct_voxels']:,} px) | "
            f"hf_all0: {hst['hfall0_holes']} holes ({hst['hfall0_voxels']:,} px, max={hst['hfall0_max_hole_px']} px)",
            flush=True,
        )
        if bname == "B1":
            in_vox = np.zeros(len(sl11), dtype=np.int64)
            for lz in range(ws_c.shape[0]):
                in_vox += np.bincount(np.asarray(ws_c[lz]).ravel(), minlength=len(sl11))
            in_vox = ro(in_vox)
            for vtag, bc_v in [("raw_1120", conts_raw["B1"]), ("hf64", conts_hf64["B1"]), ("hf03pct", conts_hf03["B1"]), ("hf_all0", conts_hfall0["B1"])]:
                bf, _, bcnt = bc_v
                btot = ro(np.bincount(bf, weights=bcnt, minlength=len(sl11)))
                bfg = ro(btot / np.maximum(in_vox, 1))
                b1_lowfg_audit[vtag] = {
                    "nodes_0_to_0p5_fg": int(((in_vox > 0) & (bfg > 0.0) & (bfg < 0.50)).sum()),
                    "nodes_gt0p5_fg": int(((in_vox > 0) & (bfg >= 0.50)).sum()),
                }

    methods_11 = {
        "M0_FRMC_default": nl11_m0,
        "WZ_HGB12": nl11_wz,
        "MC_RF12_RAMA": nl11_rf,
        "WZ_HGB12+TLQM_v2": nl11_wz_tlqm,
        "MC_RF12_RAMA+TLQM_v2": nl11_rf_tlqm,
    }
    e3_eval_matrix = {}
    print("\n--- E3 Evaluation Matrix on vol11 (B1-B8 mean VI) ---", flush=True)
    for mname, nl_m in methods_11.items():
        e3_eval_matrix[mname] = {
            "raw_1120": eval_blocks(conts_raw, nl_m),
            "holefill64": eval_blocks(conts_hf64, nl_m),
            "holefill_03pct": eval_blocks(conts_hf03, nl_m),
            "holefill_all_enclosed0": eval_blocks(conts_hfall0, nl_m),
        }
        r0 = e3_eval_matrix[mname]["raw_1120"]["mean_vi"]
        r64 = e3_eval_matrix[mname]["holefill64"]["mean_vi"]
        r03 = e3_eval_matrix[mname]["holefill_03pct"]["mean_vi"]
        ra = e3_eval_matrix[mname]["holefill_all_enclosed0"]["mean_vi"]
        print(f"  {mname:24s} | raw={r0:.4f} | hf64={r64:.4f} ({r64-r0:+.4f}) | hf03pct={r03:.4f} ({r03-r0:+.4f}) | hf_all0={ra:.4f} ({ra-r0:+.4f})", flush=True)
    print(f"  B1 low-fg node audit: {b1_lowfg_audit}", flush=True)

    print("\n=== [Part 2: E2 — Candidate-Set GT Oracle Ceiling & Bottleneck Anatomy] ===", flush=True)
    # Run E2 on vol11 (both WZ_HGB12 and MC_RF12_RAMA) AND on vol10 (MC_RF12_RAMA OOF)!
    e2_v11_wz = evaluate_e2_ceilings_for_volume(
        "vol11_WZ_HGB12", ws11, uv11, iz11, sl11, ns11, geom11, rest11, pure11,
        p11_hgb, nl11_wz, nl11_wz_tlqm, VOL11_BLOCKS, conts_raw, v11_gt_crops_raw, (0, 0, 0),
    )
    e2_v11_rf = evaluate_e2_ceilings_for_volume(
        "vol11_MC_RF12_RAMA", ws11, uv11, iz11, sl11, ns11, geom11, rest11, pure11,
        p11_rf, nl11_rf, nl11_rf_tlqm, VOL11_BLOCKS, conts_raw, v11_gt_crops_raw, (0, 0, 0),
    )

    # Load vol10 for exact E2 comparison too
    ws10 = np.load(V10_RAG / "watershed.npy", mmap_mode="r")
    uv10 = ro(np.load(V10_RAG / "uv_ids.npy"))
    iz10 = ro(np.load(V10_RAG / "is_z_edge.npy"))
    sl10 = ro(np.load(V10_RAG / "slice_of_node.npy"))
    gt10 = np.load(V10_RAG / "gt_roi.npy")
    rest10 = ro(np.load(V10_RAG / "aff_feats.npy"))
    pure10 = ro(np.load(V10_RAG / "pure_aff_feats.npy"))
    ns10_npz = np.load(ROOT / "p0_vol10/vol10_p0_node_stats_v2.npz")
    ns10 = {k: ro(ns10_npz[k]) for k in ns10_npz.files}
    geom10 = tlqm.compute_or_load_node_2d_geom(V10_RAG, ws10, len(sl10))
    cnt10 = ro(rest10[:, 11].astype(np.float64))
    p10_rf = ro(np.load(P1_DIR / "vol10_oof_probs.npz")["rf"])
    nl10_rf = rama_qkl(uv10, prob_to_cost(p10_rf, 0.65, cnt10, 0.5))

    # Reconstruct vol10 OOF TLQM-v2 achieved on MC_RF12_RAMA (or load OOF summary; here fast 2-fold OOF eval)
    v10_conts = {}
    v10_gt_crops = {}
    ws10_gt = ws10[32:364, 128:1634, 128:1594]
    for b, (z0, z1), (y0, y1), (x0, x1) in VOL10_BLOCKS:
        gc = ro(gt10[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128])
        v10_gt_crops[b] = gc
        v10_conts[b] = build_contingency(ws10_gt[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128], gc)

    # Note vol10 ROI origin is (32, 0, 0) in global vol10 coords! Let's verify:
    # ws10 has shape (396, 1762, 1722), where ws10[32:364, 128:1634, 128:1594] corresponds to global (64:396, 128:1634, 128:1594), so ROI origin is (32, 0, 0)!
    e2_v10_rf = evaluate_e2_ceilings_for_volume(
        "vol10_MC_RF12_RAMA", ws10, uv10, iz10, sl10, ns10, geom10, rest10, pure10,
        p10_rf, nl10_rf, nl10_rf, VOL10_BLOCKS, v10_conts, v10_gt_crops, (32, 0, 0),
    )
    tlqm_v10_oof_vi = json.loads((TLQM_DIR / "tlqm_summary.json").read_text())["methods_vol11"]["Base2_MC_RF12_RAMA_Plus_TLQM"]["vol10_oof_vi"]
    e2_v10_rf["1_tlqm_v2_achieved"] = {
        "mean_vi": tlqm_v10_oof_vi,
        "delta_vi": round(tlqm_v10_oof_vi - e2_v10_rf["0_stage1_baseline"]["mean_vi"], 4),
    }

    for tag, d in [("vol11 WZ_HGB12", e2_v11_wz), ("vol11 MC_RF12_RAMA", e2_v11_rf), ("vol10 MC_RF12_RAMA", e2_v10_rf)]:
        print(f"\n--- E2 Ceiling Ladder: {tag} (cands={d['n_tlqm_v2_cands']:,}, stage1_segs={d['n_stage1_segs']:,}) ---", flush=True)
        for k in [
            "0_stage1_baseline", "1_tlqm_v2_achieved",
            "2a_cand_gt_oracle_qmc_pur85", "2b_cand_gt_oracle_uf_pur85", "2c_cand_gt_oracle_uf_pur70",
            "3a_relax_remove_drop20", "3b_relax_remove_min_area20",
            "3c_relax_remove_dist_zmargin_dz3", "3d_relax_expand_dz6",
            "4a_physical_1hop_Z_only_pur85", "4b_physical_1hop_Z_or_XY_pur85", "4c_clean_skipz2_vox10_pur85",
            "5a_allpair_stage1_quotient_pur85", "5b_allpair_stage1_quotient_pur50",
        ]:
            print(f"  {k:36s}: {d[k]}", flush=True)

    out = {
        "e3_holefill_audit": {
            "hole_stats_per_block": hole_stats_per_block,
            "b1_lowfg_node_audit": b1_lowfg_audit,
            "eval_matrix_vol11": e3_eval_matrix,
        },
        "e2_ceiling_anatomy": {
            "vol11_WZ_HGB12": e2_v11_wz,
            "vol11_MC_RF12_RAMA": e2_v11_rf,
            "vol10_MC_RF12_RAMA": e2_v10_rf,
        },
        "wall_seconds": round(time.time() - t_start, 2),
    }
    (OUT_DIR / "e3_and_e2_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved E3 & E2 results to {OUT_DIR / 'e3_and_e2_results.json'} in {out['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
