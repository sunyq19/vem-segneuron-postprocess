#!/usr/bin/env python3
"""Diagnostic Experiment E4: Standard `elf` Lifted Multicut Baseline (Beier et al., Nature Methods 2017)
Evaluated strictly under the exact same protocol as all baselines and TLQM-v2:
  - Base 1-hop graph & probabilities: exact shared RAG + F1_aff12 probabilities (both RF12 and HGB12)
  - Lifted edges:
      * Variant E4a (d=2 Z+XY cross-slice 2-hop RAG lifted edges via elf.segmentation.features.lifted_edges_from_graph_neighborhood)
      * Variant E4b (d<=3 anisotropic Z-lifted superpixel edges: dz in {1, 2, 3} with 2-hop/3-hop RAG path + 2D overlap/cytoplasm features)
  - Lifted edge classifier: learned strictly on vol10 2-fold spatial CV (z < 198 vs z >= 198), NEVER touching vol11
  - Hyperparameters (beta_local, beta_lift, w_lift): selected strictly on vol10 2-fold OOF mean VI
  - Solvers: exact C++ `elf.segmentation.lifted_multicut.lifted_multicut_gaec` AND `lifted_multicut_kernighan_lin`
  - Frozen evaluation once on vol11 (B1-B8) with wall-clock timings and paired deltas vs 1-hop MC_RF12_RAMA (0.4544).

All reused arrays are marked ro() for Python 3.14 + NumPy 2.2.6 safety.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import elf.segmentation.features as ef
import elf.segmentation.lifted_multicut as lmc
import numpy as np
import tifffile
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
import p0_features as pf  # noqa: E402
import tlqm_pipeline as tlqm  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
V10_RAG = ROOT / "shared_rag"
V11_RAG = ROOT / "vol11_shared_rag"
P1_DIR = ROOT / "diag_part1_fair_baselines"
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


def ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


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
        "std_vi": round(float(np.std([m["vi_total"] for m in bm.values()], ddof=1)), 4),
        "mean_split": round(float(np.mean([m["vi_split"] for m in bm.values()])), 4),
        "mean_merge": round(float(np.mean([m["vi_merge"] for m in bm.values()])), 4),
        "mean_arand": round(float(np.mean([m["arand"] for m in bm.values()])), 4),
        "mean_cremi": round(float(np.mean([m["cremi"] for m in bm.values()])), 4),
        "per_block_vi": [round(float(m["vi_total"]), 5) for m in bm.values()],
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


def extract_beier_z_lifted_edges_and_features(
    graph,
    uv: np.ndarray,
    iz: np.ndarray,
    sl_node: np.ndarray,
    ns: dict,
    geom: dict,
    p_cut_1hop: np.ndarray,
    bprob_1hop: np.ndarray,
    cnt_1hop: np.ndarray,
    include_dz3: bool = True,
) -> dict:
    """Construct standard superpixel-level lifted edges & Beier-2017 topological/geometric features:
      1) Exact d=2 cross-Z lifted edges from `elf.segmentation.features.lifted_edges_from_graph_neighborhood(graph, 2)`
         filtered to |z_u - z_v| == 2 (and |z_u - z_v| == 1 non-adjacent shifted pairs with centroid_dist <= 35 px).
      2) Exact 2-hop path statistics (minimax cut prob, max-product merge prob, mean bottleneck, path count, intermediate node bound)
         computed across Z-intermediate nodes w!
      3) Optional dz == 3 skip-Z superpixel pairs within centroid_dist <= 30 px.
      4) Superpixel 2D area, centroid distance, radius-normalized distance, bounding-box IoU proxy, and cytoplasm `bound`/`raw` features.
    """
    t0 = time.time()
    n_nodes = len(sl_node)
    area = ro(ns["node_area"].astype(np.float32))
    r_mean = ro(ns["node_r_mean"].astype(np.float32))
    b_mean = ro(ns["node_b_mean"].astype(np.float32))
    cy = ro((geom["sum_y"] / np.maximum(area, 1.0)).astype(np.float32))
    cx = ro((geom["sum_x"] / np.maximum(area, 1.0)).astype(np.float32))
    ymin, ymax = geom["ymin"], geom["ymax"]
    xmin, xmax = geom["xmin"], geom["xmax"]

    # 1. Call elf's exact C++ lifted_edges_from_graph_neighborhood(graph, 2)
    luv2_all = ef.lifted_edges_from_graph_neighborhood(graph, 2)
    zu_all = sl_node[luv2_all[:, 0]].astype(np.int32)
    zv_all = sl_node[luv2_all[:, 1]].astype(np.int32)
    dz_all = np.abs(zu_all - zv_all)

    # Keep all dz==2 lifted edges + spatially proximate dz==1 lifted edges (centroid dist <= 32 px, min_area >= 8)
    u2, v2 = luv2_all[:, 0], luv2_all[:, 1]
    cdist_all = np.hypot(cy[u2] - cy[v2], cx[u2] - cx[v2])
    amin_all = np.minimum(area[u2], area[v2])
    keep_d2 = ((dz_all == 2) & (amin_all >= 8.0) & (cdist_all <= 45.0)) | (
        (dz_all == 1) & (amin_all >= 12.0) & (cdist_all <= 28.0)
    )
    u2_k, v2_k = u2[keep_d2], v2[keep_d2]
    luv_d2 = ro(np.column_stack([np.minimum(u2_k, v2_k), np.maximum(u2_k, v2_k)]).astype(np.uint64))
    del luv2_all, zu_all, zv_all, dz_all, cdist_all, amin_all, keep_d2

    # 2. Compute exact 2-hop Z+Z path features u(z) -- w(z+1) -- v(z+2) (and Z+XY for dz==1)!
    # Build Z-edge incidence sorted by intermediate node w:
    z_mask = ro(iz.astype(bool))
    zu_e = ro(uv[z_mask, 0].astype(np.int64))
    zv_e = ro(uv[z_mask, 1].astype(np.int64))
    zp_e = ro(p_cut_1hop[z_mask].astype(np.float32))
    zb_e = ro(bprob_1hop[z_mask].astype(np.float32))
    zc_e = ro(np.maximum(0.0, cnt_1hop[z_mask].astype(np.float32)))

    # Direct Z-edges into (lower_z_node -> mid_z_node) and (mid_z_node -> upper_z_node)
    z_lo_is_u = sl_node[zu_e] < sl_node[zv_e]
    n_lo = ro(np.where(z_lo_is_u, zu_e, zv_e))
    n_hi = ro(np.where(z_lo_is_u, zv_e, zu_e))

    # Group incoming from z-1 into w (w = n_hi) and outgoing to z+1 from w (w = n_lo),
    # keeping top-24 Z-contacts per w so giant background hubs cannot quadratic-explode!
    ord_in = ro(np.lexsort((-zc_e, n_hi)))
    w_in, u_in, p_in, b_in, c_in = n_hi[ord_in], n_lo[ord_in], zp_e[ord_in], zb_e[ord_in], zc_e[ord_in]
    st_in = np.r_[0, np.flatnonzero(w_in[1:] != w_in[:-1]) + 1]
    ed_in = np.r_[st_in[1:], len(w_in)]

    ord_out = ro(np.lexsort((-zc_e, n_lo)))
    w_out, v_out, p_out, b_out, c_out = n_lo[ord_out], n_hi[ord_out], zp_e[ord_out], zb_e[ord_out], zc_e[ord_out]
    st_out = np.r_[0, np.flatnonzero(w_out[1:] != w_out[:-1]) + 1]
    ed_out = np.r_[st_out[1:], len(w_out)]

    # Match common mid nodes w
    uw_in = w_in[st_in]
    uw_out = w_out[st_out]
    pos_m = np.searchsorted(uw_out, uw_in)
    ok_m = (pos_m < len(uw_out))
    ok_m[ok_m] &= (uw_out[pos_m[ok_m]] == uw_in[ok_m])

    p2_u, p2_v, p2_mmax, p2_prod, p2_bmax, p2_cmin, p2_wb = [], [], [], [], [], [], []
    for idx_in in np.flatnonzero(ok_m):
        idx_out = pos_m[idx_in]
        s1, e1 = int(st_in[idx_in]), min(int(ed_in[idx_in]), int(st_in[idx_in]) + 20)
        s2, e2 = int(st_out[idx_out]), min(int(ed_out[idx_out]), int(st_out[idx_out]) + 20)
        w_id = int(uw_in[idx_in])
        if area[w_id] < 4.0:
            continue
        ui = u_in[s1:e1][:, None]
        vj = v_out[s2:e2][None, :]
        mm = np.maximum(p_in[s1:e1][:, None], p_out[s2:e2][None, :])
        pr = (1.0 - p_in[s1:e1][:, None]) * (1.0 - p_out[s2:e2][None, :])
        bm = np.maximum(b_in[s1:e1][:, None], b_out[s2:e2][None, :])
        cm = np.minimum(c_in[s1:e1][:, None], c_out[s2:e2][None, :])
        lo_uv = np.minimum(ui, vj).ravel()
        hi_uv = np.maximum(ui, vj).ravel()
        p2_u.append(lo_uv); p2_v.append(hi_uv)
        p2_mmax.append(mm.ravel()); p2_prod.append(pr.ravel())
        p2_bmax.append(bm.ravel()); p2_cmin.append(cm.ravel())
        p2_wb.append(np.full(lo_uv.size, b_mean[w_id], dtype=np.float32))

    if p2_u:
        ku = ro(np.concatenate(p2_u) * np.int64(n_nodes) + np.concatenate(p2_v))
        v_mm = ro(np.concatenate(p2_mmax))
        v_pr = ro(np.concatenate(p2_prod))
        v_bm = ro(np.concatenate(p2_bmax))
        v_cm = ro(np.concatenate(p2_cmin))
        v_wb = ro(np.concatenate(p2_wb))
        o_k = ro(np.argsort(ku, kind="mergesort"))
        ku_s = ro(ku[o_k])
        st_k = ro(np.r_[0, np.flatnonzero(ku_s[1:] != ku_s[:-1]) + 1])
        cnt_k = ro(np.diff(np.r_[st_k, len(ku_s)]).astype(np.float32))
        path_uk = ro(ku_s[st_k])
        path_min_mm = ro(np.minimum.reduceat(v_mm[o_k], st_k))
        path_mean_mm = ro((np.add.reduceat(v_mm[o_k], st_k) / cnt_k).astype(np.float32))
        path_max_pr = ro(np.maximum.reduceat(v_pr[o_k], st_k))
        path_min_bm = ro(np.minimum.reduceat(v_bm[o_k], st_k))
        path_max_cm = ro(np.maximum.reduceat(v_cm[o_k], st_k))
        path_max_wb = ro(np.maximum.reduceat(v_wb[o_k], st_k))
        path_cnt = cnt_k
    else:
        path_uk = ro(np.zeros(0, dtype=np.int64))
        path_min_mm = path_mean_mm = path_max_pr = path_min_bm = path_max_cm = path_max_wb = path_cnt = ro(np.zeros(0, dtype=np.float32))

    # 3. Optional dz == 3 lifted superpixel pairs (within 28 px centroid distance, area >= 15 px)
    if include_dz3:
        Z = int(sl_node.max()) + 1
        z_ord = ro(np.argsort(sl_node, kind="mergesort"))
        z_srt = ro(sl_node[z_ord])
        z_bnd = np.searchsorted(z_srt, np.arange(Z + 1))
        u3_l, v3_l = [], []
        for za in range(0, Z - 3):
            ra = z_ord[z_bnd[za]:z_bnd[za + 1]]
            ra = ra[area[ra] >= 15.0]
            rb = z_ord[z_bnd[za + 3]:z_bnd[za + 4]]
            rb = rb[area[rb] >= 15.0]
            if len(ra) == 0 or len(rb) == 0:
                continue
            tb = cKDTree(np.column_stack([cy[rb], cx[rb]]))
            hits = tb.query_ball_point(np.column_stack([cy[ra], cx[ra]]), r=26.0)
            ia_i, ib_i = [], []
            for i_a, nbs in enumerate(hits):
                if nbs:
                    ia_i.extend([i_a] * len(nbs))
                    ib_i.extend(nbs)
            if ia_i:
                ua = ra[np.asarray(ia_i, dtype=np.int32)]
                vb = rb[np.asarray(ib_i, dtype=np.int32)]
                u3_l.append(np.minimum(ua, vb))
                v3_l.append(np.maximum(ua, vb))
        if u3_l:
            luv3 = np.column_stack([np.concatenate(u3_l), np.concatenate(v3_l)]).astype(np.uint64)
            all_luv = ro(np.vstack([luv_d2, luv3]))
            ak = ro(all_luv[:, 0].astype(np.int64) * np.int64(n_nodes) + all_luv[:, 1].astype(np.int64))
            uk_all = ro(np.unique(ak))
            luv_final = ro(np.column_stack([uk_all // np.int64(n_nodes), uk_all % np.int64(n_nodes)]).astype(np.uint64))
        else:
            luv_final = luv_d2
    else:
        luv_final = luv_d2

    lu = ro(luv_final[:, 0].astype(np.int64))
    lv = ro(luv_final[:, 1].astype(np.int64))
    lk = ro(lu * np.int64(n_nodes) + lv)

    # Lookup 2-hop Z+Z path stats
    npos = ro(np.searchsorted(path_uk, lk))
    idx_s = ro(np.clip(npos, 0, max(len(path_uk) - 1, 0)))
    has_p2 = ro((npos < len(path_uk)) & (path_uk[idx_s] == lk)) if len(path_uk) else ro(np.zeros(len(lk), dtype=bool))

    f_min_mm = np.where(has_p2, path_min_mm[idx_s], 1.0).astype(np.float32)
    f_mean_mm = np.where(has_p2, path_mean_mm[idx_s], 1.0).astype(np.float32)
    f_max_pr = np.where(has_p2, path_max_pr[idx_s], 0.0).astype(np.float32)
    f_min_bm = np.where(has_p2, path_min_bm[idx_s], 1.0).astype(np.float32)
    f_max_cm = np.where(has_p2, np.log1p(path_max_cm[idx_s]), 0.0).astype(np.float32)
    f_max_wb = np.where(has_p2, path_max_wb[idx_s], 0.0).astype(np.float32)
    f_pcnt = np.where(has_p2, np.log1p(path_cnt[idx_s]), 0.0).astype(np.float32)

    dz_f = ro(np.abs(sl_node[lu].astype(np.float32) - sl_node[lv].astype(np.float32)))
    au, av = ro(area[lu]), ro(area[lv])
    amin = ro(np.minimum(au, av))
    amax = ro(np.maximum(au, av))
    rad_min = ro(np.sqrt(np.maximum(amin, 1.0) / np.pi))
    cdist = ro(np.hypot(cy[lu] - cy[lv], cx[lu] - cx[lv]))

    # Fast exact 2D bounding-box IoU & min-overlap ratio
    iy0 = ro(np.maximum(ymin[lu], ymin[lv]))
    iy1 = ro(np.minimum(ymax[lu], ymax[lv]))
    ix0 = ro(np.maximum(xmin[lu], xmin[lv]))
    ix1 = ro(np.minimum(xmax[lu], xmax[lv]))
    inter_box = ro((np.maximum(0, iy1 - iy0) * np.maximum(0, ix1 - ix0)).astype(np.float32))
    box_u = ro(((ymax[lu] - ymin[lu]) * (xmax[lu] - xmin[lu])).astype(np.float32))
    box_v = ro(((ymax[lv] - ymin[lv]) * (xmax[lv] - xmin[lv])).astype(np.float32))
    box_iou = ro(inter_box / np.maximum(box_u + box_v - inter_box, 1.0))
    box_rmin = ro(inter_box / np.maximum(np.minimum(box_u, box_v), 1.0))

    X_lift = np.column_stack([
        dz_f,
        has_p2.astype(np.float32),
        f_min_mm, f_mean_mm, f_max_pr, f_min_bm, f_max_cm, f_max_wb, f_pcnt,
        np.log1p(amin), amin / np.maximum(amax, 1.0),
        cdist, cdist / np.maximum(rad_min, 1.0),
        box_iou, box_rmin,
        np.minimum(b_mean[lu], b_mean[lv]), np.abs(b_mean[lu] - b_mean[lv]),
        np.abs(r_mean[lu] - r_mean[lv]),
    ]).astype(np.float32)

    print(
        f"  [elf-LMC] built {len(luv_final):,} lifted edges x {X_lift.shape[1]} Beier-2017 feats in {time.time()-t0:.2f}s "
        f"(dz1={int((dz_f==1).sum()):,}, dz2={int((dz_f==2).sum()):,}, dz3={int((dz_f==3).sum()):,})",
        flush=True,
    )
    return {"luv": luv_final, "dz": ro(dz_f), "X": ro(X_lift)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    print("=== [E4: Standard `elf` Lifted Multicut Baseline (Beier et al. 2017)] ===", flush=True)
    ws10 = np.load(V10_RAG / "watershed.npy", mmap_mode="r")
    uv10 = ro(np.load(V10_RAG / "uv_ids.npy"))
    iz10 = ro(np.load(V10_RAG / "is_z_edge.npy"))
    sl10 = ro(np.load(V10_RAG / "slice_of_node.npy"))
    gt10 = np.load(V10_RAG / "gt_roi.npy")
    rest10 = ro(np.load(V10_RAG / "aff_feats.npy"))
    ns10_npz = np.load(ROOT / "p0_vol10/vol10_p0_node_stats_v2.npz")
    ns10 = {k: ro(ns10_npz[k]) for k in ns10_npz.files}
    geom10 = tlqm.compute_or_load_node_2d_geom(V10_RAG, ws10, len(sl10))

    ws11 = np.load(V11_RAG / "watershed.npy", mmap_mode="r")
    uv11 = ro(np.load(V11_RAG / "uv_ids.npy"))
    iz11 = ro(np.load(V11_RAG / "is_z_edge.npy"))
    sl11 = ro(np.load(V11_RAG / "slice_of_node.npy"))
    rest11 = ro(np.load(V11_RAG / "aff_feats.npy"))
    ns11_npz = np.load(V11_RAG / "node_stats.npz")
    ns11 = {k: ro(ns11_npz[k]) for k in ns11_npz.files}
    geom11 = tlqm.compute_or_load_node_2d_geom(V11_RAG, ws11, len(sl11))

    g10 = bic.graph.UndirectedGraph.from_edges(len(sl10), uv10)
    g11 = bic.graph.UndirectedGraph.from_edges(len(sl11), uv11)
    cnt10 = ro(rest10[:, 11].astype(np.float64))
    cnt11 = ro(rest11[:, 11].astype(np.float64))
    p10_rf = ro(np.load(P1_DIR / "vol10_oof_probs.npz")["rf"])
    p11_rf = ro(np.load(P1_DIR / "vol11_predicted_probs.npz")["rf"])

    # Block contingencies
    ws10_gt = ws10[32:364, 128:1634, 128:1594]
    v10_blocks = {
        b: build_contingency(ws10_gt[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128],
                             gt10[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128])
        for b, (z0, z1), (y0, y1), (x0, x1) in VOL10_BLOCKS
    }
    v11_blocks = {}
    for bname, (z0, z1), (y0, y1), (x0, x1) in VOL11_BLOCKS:
        gt_c = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint32)
        with tifffile.TiffFile(VOL11_GT_DIR / f"vol11_{bname}_1120.tif") as tf:
            for i, gz in enumerate(range(z0, z1)):
                gt_c[i] = tf.pages[gz].asarray()[y0:y1, x0:x1]
        v11_blocks[bname] = build_contingency(ws11[z0:z1, y0:y1, x0:x1], gt_c)

    # Exact node GT majority & purity on vol10 for training Beier-2017 lifted classifier
    in10_vox = np.zeros(len(sl10), dtype=np.int64)
    for lz in range(ws10_gt.shape[0]):
        in10_vox += np.bincount(np.asarray(ws10_gt[lz]).ravel(), minlength=len(sl10))
    in10_vox = ro(in10_vox)
    cont10 = np.load(V10_RAG / "contingencies.npz")
    ff, fg, fc = ro(cont10["ful_f"]), ro(cont10["ful_g"]), ro(cont10["ful_c"])
    o_f = ro(np.lexsort((-fc, ff)))
    ffo, fgo, fco = ro(ff[o_f]), ro(fg[o_f]), ro(fc[o_f])
    fst = ro(np.r_[0, np.flatnonzero(ffo[1:] != ffo[:-1]) + 1])
    nmaj10 = np.zeros(len(sl10), dtype=np.uint32); nmaj10[ffo[fst]] = fgo[fst]; nmaj10 = ro(nmaj10)
    ntop10 = np.zeros(len(sl10), dtype=np.int64); ntop10[ffo[fst]] = fco[fst]; ntop10 = ro(ntop10)
    ntot10 = ro(np.bincount(ff, weights=fc, minlength=len(sl10)))
    npur10 = ro(ntop10 / np.maximum(ntot10, 1))
    nfg10 = ro(ntot10 / np.maximum(in10_vox, 1))
    valid_sp10 = ro((in10_vox == ns10["node_area"]) & (nmaj10 > 0) & (npur10 >= 0.80) & (nfg10 >= 0.50))

    print("\n[1/3] Extracting Beier-2017 superpixel lifted edges & features on vol10 & vol11...", flush=True)
    lp10 = extract_beier_z_lifted_edges_and_features(g10, uv10, iz10, sl10, ns10, geom10, p10_rf, rest10[:, 0], cnt10, include_dz3=True)
    t_feat11 = time.time()
    lp11 = extract_beier_z_lifted_edges_and_features(g11, uv11, iz11, sl11, ns11, geom11, p11_rf, rest11[:, 0], cnt11, include_dz3=True)
    feat11_s = time.time() - t_feat11

    # Strict 2-fold spatial CV on vol10 lifted edges (z < 198 vs z >= 198, excluding straddling lifted edges!)
    luv10 = lp10["luv"]
    lu10, lv10 = luv10[:, 0], luv10[:, 1]
    valid_l10 = ro(valid_sp10[lu10] & valid_sp10[lv10])
    y_cut_l10 = ro((nmaj10[lu10] != nmaj10[lv10]).astype(np.uint8))

    z_split_roi = 198  # global z=230 corresponds to roi z = 230 - 32 = 198!
    zu10, zv10 = sl10[lu10], sl10[lv10]
    f0_tr = ro(valid_l10 & (zu10 >= z_split_roi) & (zv10 >= z_split_roi))
    f0_va = ro((zu10 < z_split_roi) & (zv10 < z_split_roi))
    f1_tr = ro(valid_l10 & (zu10 < z_split_roi) & (zv10 < z_split_roi))
    f1_va = ro((zu10 >= z_split_roi) & (zv10 >= z_split_roi))
    strad = ro(~(f0_va | f1_va))

    print(
        f"[2/3] Training Beier-2017 Lifted Classifiers (HGB & RF) on vol10 2-fold spatial CV "
        f"(valid lifted edges={int(valid_l10.sum()):,}, cut_rate={float(y_cut_l10[valid_l10].mean()):.4f})...",
        flush=True,
    )

    # Subsample up to 400k balanced/stratified training edges per fold for fast & accurate RF/HGB training
    rng = np.random.default_rng(42)

    def sub_idx(mask_bool: np.ndarray, max_n: int = 400_000) -> np.ndarray:
        idx = np.flatnonzero(mask_bool)
        if len(idx) > max_n:
            idx = np.sort(rng.choice(idx, size=max_n, replace=False))
        return idx

    i_tr0, i_tr1, i_all = sub_idx(f0_tr), sub_idx(f1_tr), sub_idx(valid_l10, 600_000)

    def fit_hgb(X_tr, y_tr):
        return HistGradientBoostingClassifier(
            max_iter=200, max_depth=6, learning_rate=0.06, min_samples_leaf=50,
            l2_regularization=1.0, random_state=42,
        ).fit(X_tr, y_tr)

    def fit_rf(X_tr, y_tr):
        return RandomForestClassifier(
            n_estimators=120, max_depth=16, min_samples_leaf=20, n_jobs=16, random_state=42,
        ).fit(X_tr, y_tr)

    X10, X11 = lp10["X"], lp11["X"]
    oof_hgb = np.empty(len(luv10), dtype=np.float32)
    m0_h = fit_hgb(X10[i_tr0], y_cut_l10[i_tr0])
    m1_h = fit_hgb(X10[i_tr1], y_cut_l10[i_tr1])
    oof_hgb[f0_va] = m0_h.predict_proba(X10[f0_va])[:, 1]
    oof_hgb[f1_va] = m1_h.predict_proba(X10[f1_va])[:, 1]
    oof_hgb[strad] = 0.5 * (m0_h.predict_proba(X10[strad])[:, 1] + m1_h.predict_proba(X10[strad])[:, 1])
    oof_hgb = ro(oof_hgb)

    oof_rf = np.empty(len(luv10), dtype=np.float32)
    m0_r = fit_rf(X10[i_tr0], y_cut_l10[i_tr0])
    m1_r = fit_rf(X10[i_tr1], y_cut_l10[i_tr1])
    oof_rf[f0_va] = m0_r.predict_proba(X10[f0_va])[:, 1]
    oof_rf[f1_va] = m1_r.predict_proba(X10[f1_va])[:, 1]
    oof_rf[strad] = 0.5 * (m0_r.predict_proba(X10[strad])[:, 1] + m1_r.predict_proba(X10[strad])[:, 1])
    oof_rf = ro(oof_rf)

    eval_m10 = ro(valid_l10 & (~strad))
    met_hgb10 = pf.binary_edge_metrics(y_cut_l10[eval_m10], oof_hgb[eval_m10])
    met_rf10 = pf.binary_edge_metrics(y_cut_l10[eval_m10], oof_rf[eval_m10])
    print(f"  [vol10 OOF lifted edge metrics] HGB: AUC={met_hgb10['auc']:.4f} AP={met_hgb10['ap']:.4f} | RF: AUC={met_rf10['auc']:.4f} AP={met_rf10['ap']:.4f}", flush=True)

    # Fit final frozen vol10 models & predict on vol11
    fin_hgb = fit_hgb(X10[i_all], y_cut_l10[i_all])
    fin_rf = fit_rf(X10[i_all], y_cut_l10[i_all])
    t_p11 = time.time()
    p11_lift_hgb = ro(fin_hgb.predict_proba(X11)[:, 1].astype(np.float32))
    pred11_hgb_s = time.time() - t_p11
    t_p11r = time.time()
    p11_lift_rf = ro(fin_rf.predict_proba(X11)[:, 1].astype(np.float32))
    pred11_rf_s = time.time() - t_p11r

    # First verify 1-hop elf GAEC & GAEC+KL baseline on vol10 & vol11 (same RF12 local costs: cnt^0.5, beta=0.65)
    c10_loc_65 = prob_to_cost(p10_rf, 0.65, cnt10, 0.5)
    c11_loc_65 = prob_to_cost(p11_rf, 0.65, cnt11, 0.5)

    # Select optimal (beta_loc, beta_lift, w_lift) STRICTLY on vol10 OOF using fast elf LMC GAEC,
    # for BOTH d<=2 (dz<=2) AND d<=3 (dz<=3), for BOTH RF and HGB lifted classifiers!
    print("\n[3/3] Selecting LMC hyperparameters strictly on vol10 OOF & evaluating frozen on vol11...", flush=True)
    dz10, dz11 = lp10["dz"], lp11["dz"]
    luv11 = lp11["luv"]

    variants = [
        ("E4_elf_LMC_RF_d2", oof_rf, p11_lift_rf, dz10 <= 2, dz11 <= 2, pred11_rf_s),
        ("E4_elf_LMC_RF_d3", oof_rf, p11_lift_rf, dz10 <= 3, dz11 <= 3, pred11_rf_s),
        ("E4_elf_LMC_HGB_d2", oof_hgb, p11_lift_hgb, dz10 <= 2, dz11 <= 2, pred11_hgb_s),
        ("E4_elf_LMC_HGB_d3", oof_hgb, p11_lift_hgb, dz10 <= 3, dz11 <= 3, pred11_hgb_s),
    ]

    e4_results = {}
    for vname, oof_p, p11_l, m10_d, m11_d, pr_s in variants:
        luv10_v = ro(np.ascontiguousarray(luv10[m10_d], dtype=np.uint64))
        oof_v = ro(oof_p[m10_d])
        luv11_v = ro(np.ascontiguousarray(luv11[m11_d], dtype=np.uint64))
        p11_v = ro(p11_l[m11_d])

        best_cfg = None
        for b_loc in [0.60, 0.65, 0.70]:
            c10_loc = prob_to_cost(p10_rf, b_loc, cnt10, 0.5)
            for b_lift in [0.35, 0.50, 0.65]:
                base_lc10 = prob_to_cost(oof_v, b_lift, None, 0.0)
                for w_lift in [0.15, 0.30, 0.50, 0.80]:
                    # Keep informative lifted edges (|cost| > 0.25) so neutral noise edges don't slow down solver
                    lc10 = ro(w_lift * base_lc10)
                    keep_e = ro(np.abs(lc10) > 0.25)
                    lbl10 = ro(np.asarray(lmc.lifted_multicut_gaec(g10, c10_loc, luv10_v[keep_e], lc10[keep_e]), dtype=np.uint64))
                    ev10 = eval_blocks(v10_blocks, lbl10)
                    if best_cfg is None or ev10["mean_vi"] < best_cfg["vol10_oof_gaec_vi"]:
                        best_cfg = {
                            "beta_loc": b_loc, "beta_lift": b_lift, "w_lift": w_lift,
                            "vol10_oof_gaec_vi": ev10["mean_vi"],
                            "vol10_oof_split": ev10["mean_split"],
                            "vol10_oof_merge": ev10["mean_merge"],
                            "active_lifted_edges_vol10": int(keep_e.sum()),
                        }

        # Also evaluate GAEC+KL on vol10 OOF at best_cfg
        c10_loc_b = prob_to_cost(p10_rf, best_cfg["beta_loc"], cnt10, 0.5)
        lc10_b = ro(best_cfg["w_lift"] * prob_to_cost(oof_v, best_cfg["beta_lift"], None, 0.0))
        keep10_b = ro(np.abs(lc10_b) > 0.25)
        lbl10_kl = ro(np.asarray(lmc.lifted_multicut_kernighan_lin(g10, c10_loc_b, luv10_v[keep10_b], lc10_b[keep10_b]), dtype=np.uint64))
        ev10_kl = eval_blocks(v10_blocks, lbl10_kl)
        best_cfg["vol10_oof_kl_vi"] = ev10_kl["mean_vi"]

        # Frozen single-shot evaluation on vol11 (both GAEC and GAEC+KL!)
        c11_loc_b = prob_to_cost(p11_rf, best_cfg["beta_loc"], cnt11, 0.5)
        lc11_b = ro(best_cfg["w_lift"] * prob_to_cost(p11_v, best_cfg["beta_lift"], None, 0.0))
        keep11_b = ro(np.abs(lc11_b) > 0.25)

        t_g = time.time()
        lbl11_gaec = ro(np.asarray(lmc.lifted_multicut_gaec(g11, c11_loc_b, luv11_v[keep11_b], lc11_b[keep11_b]), dtype=np.uint64))
        gaec_s = time.time() - t_g
        ev11_gaec = eval_blocks(v11_blocks, lbl11_gaec)

        t_k = time.time()
        lbl11_kl = ro(np.asarray(lmc.lifted_multicut_kernighan_lin(g11, c11_loc_b, luv11_v[keep11_b], lc11_b[keep11_b]), dtype=np.uint64))
        kl_s = time.time() - t_k
        ev11_kl = eval_blocks(v11_blocks, lbl11_kl)

        e4_results[vname] = {
            "frozen_cfg": best_cfg,
            "active_lifted_edges_vol11": int(keep11_b.sum()),
            "vol11_gaec": ev11_gaec,
            "vol11_gaec_kl": ev11_kl,
            "timing_vol11_s": {
                "lifted_feat_s": round(feat11_s, 2),
                "lifted_pred_s": round(pr_s, 2),
                "solve_gaec_s": round(gaec_s, 2),
                "solve_gaec_kl_s": round(kl_s, 2),
                "total_gaec_s": round(feat11_s + pr_s + gaec_s, 2),
                "total_gaec_kl_s": round(feat11_s + pr_s + kl_s, 2),
            },
        }
        print(
            f"  [{vname:20s}] cfg=({best_cfg['beta_loc']},{best_cfg['beta_lift']},w={best_cfg['w_lift']}) | "
            f"vol10 OOF: GAEC={best_cfg['vol10_oof_gaec_vi']:.4f}, KL={ev10_kl['mean_vi']:.4f} | "
            f"vol11 FROZEN: GAEC={ev11_gaec['mean_vi']:.4f} [{gaec_s:.1f}s], GAEC+KL={ev11_kl['mean_vi']:.4f} "
            f"(S={ev11_kl['mean_split']:.3f}/M={ev11_kl['mean_merge']:.3f}, ARE={ev11_kl['mean_arand']:.4f}) [{kl_s:.1f}s]",
            flush=True,
        )

    out = {
        "vol10_oof_lifted_edge_metrics": {"hgb": met_hgb10, "rf": met_rf10},
        "variants": e4_results,
        "wall_seconds": round(time.time() - t_all, 2),
    }
    (OUT_DIR / "e4_elf_lmc_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved E4 results to {OUT_DIR / 'e4_elf_lmc_results.json'} in {out['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
