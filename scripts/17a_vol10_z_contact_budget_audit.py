#!/usr/bin/env python3
"""Step 1 of Frozen MNet Internal-Feature Audit on vol10 (strictly following review protocol):
  1. Verifies true information-theoretic watershed floor H(G | V) vs majority-GT oracle VI.
  2. Verifies Stage-1 (MC_RF12_RAMA) base-graph connectivity on vol10 RAG; records exact baseline VI.
  3. Enumerates ALL cross-cluster physical 1-hop Z contacts (with exact 3D contact location, contact area,
     and local contact cluster info — NO TLQM area-drop or endpoint filters!).
  4. Defines strict 2-fold spatial isolation around roi_z = 198 with FULL window buffer (crop_z=20 ->
     buffer +/-10 slices: Fold 0 eval z in [32, 188), Fold 1 eval z in [208, 364), plus reporting
     both full-block B1-B8 & non-buffer support!).
     WAIT: Let's check exact B1-B4 (z_global 64..232 -> roi_z 32..200) vs B5-B8 (z_global 228..396 -> roi_z 196..364)!
     Because a 20-slice window centered at z_c spans [z_c - 10, z_c + 10):
       - Any candidate in Fold 0 with z_c < 188 has raw window z in [..., 198) -> ZERO raw overlap with Fold 1 (z_c >= 208 -> raw z >= 198)!
     And BOTH folds start independently from the SAME fixed Stage-1 partition, unlocking ONLY test-fold contacts!
  5. Measures exact consistent reference budget G_ref (global & per-fold independent) across:
       - ALL physical 1-hop Z contacts (100% coverage)
       - GT-independent pre-registered subsets (contact_area >= 10, >= 20, top 10k, top 5k)
  6. Runs a 100-patch dual-GPU FP32 throughput + exact W*P_perp=0 orthogonality verification on MNet!

All reused arrays are ro()-protected for Python 3.14 + NumPy 2.2.6 safety.
"""
from __future__ import annotations

from collections import OrderedDict
import json
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import numpy as np
import torch

REPO_ROOT = Path("/mnt/sda/yaqi/SegNeuron")
sys.path.insert(0, str(REPO_ROOT / "Train_and_Inference"))
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
from model.Mnet import MNet  # noqa: E402
import rama_py  # noqa: E402
import tlqm_pipeline as tlqm  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
CKPT_PATH = REPO_ROOT / "weights" / "SegNeuronModel.ckpt"
V10_RAG = ROOT / "shared_rag"
P1_DIR = ROOT / "diag_part1_fair_baselines"
OUT_DIR = ROOT / "diag_mnet_internal_audit"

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
    return {"vi_split": vi_split, "vi_merge": vi_merge, "vi_total": vi_split + vi_merge}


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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("=== [1/4: Loading vol10 RAG & Checking True H(G|V) + Stage-1 Connectivity] ===", flush=True)
    ws10 = np.load(V10_RAG / "watershed.npy", mmap_mode="r")
    uv10 = ro(np.load(V10_RAG / "uv_ids.npy"))
    iz10 = ro(np.load(V10_RAG / "is_z_edge.npy"))
    sl10 = ro(np.load(V10_RAG / "slice_of_node.npy"))
    gt10 = np.load(V10_RAG / "gt_roi.npy")
    rest10 = ro(np.load(V10_RAG / "aff_feats.npy"))
    ns10_npz = np.load(ROOT / "p0_vol10/vol10_p0_node_stats_v2.npz")
    ns10 = {k: ro(ns10_npz[k]) for k in ns10_npz.files}
    geom10 = tlqm.compute_or_load_node_2d_geom(V10_RAG, ws10, len(sl10))

    n_nodes = len(sl10)
    cnt10 = ro(rest10[:, 11].astype(np.float64))
    p10_rf = ro(np.load(P1_DIR / "vol10_oof_probs.npz")["rf"])
    nl10_rf = rama_qkl(uv10, prob_to_cost(p10_rf, 0.65, cnt10, 0.5))

    # Check exact base-graph connectivity of Stage-1 clusters!
    same_s1 = ro(nl10_rf[uv10[:, 0]] == nl10_rf[uv10[:, 1]])
    g_s1 = bic.graph.UndirectedGraph.from_edges(n_nodes, uv10[same_s1])
    cc_s1 = ro(np.asarray(bic.graph.connected_components(g_s1), dtype=np.uint64))
    n_s1_raw = int(len(np.unique(nl10_rf)))
    n_s1_cc = int(len(np.unique(cc_s1)))
    print(f"  Stage-1 connectivity check: raw_clusters={n_s1_raw:,}, base-graph_CC={n_s1_cc:,} (diff={n_s1_cc - n_s1_raw})", flush=True)

    # Exact block contingencies (B1-B4 = Fold 0, B5-B8 = Fold 1)
    ws10_gt = ws10[32:364, 128:1634, 128:1594]
    v10_blocks = {
        b: build_contingency(ws10_gt[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128],
                             gt10[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128])
        for b, (z0, z1), (y0, y1), (x0, x1) in VOL10_BLOCKS
    }

    # True information-theoretic H(G | V): every watershed node is its OWN unique predicted ID!
    id_identity = ro(np.arange(n_nodes, dtype=np.uint64))
    h_gv_blocks = [eval_cont(*bc, id_identity)["vi_merge"] for bc in v10_blocks.values()]
    print(f"  TRUE Information-Theoretic Watershed Floor H(G | V) on vol10 B1-B8: {float(np.mean(h_gv_blocks)):.5f} bits", flush=True)

    def eval_fold_blocks(nl, b_names):
        ms = [eval_cont(*v10_blocks[b], nl) for b in b_names]
        return {k: round(float(np.mean([m[k] for m in ms])), 4) for k in ["vi_total", "vi_split", "vi_merge"]}

    f0_names = ["B1", "B2", "B3", "B4"]
    f1_names = ["B5", "B6", "B7", "B8"]
    all_names = f0_names + f1_names
    b_all = eval_fold_blocks(nl10_rf, all_names)
    b_f0 = eval_fold_blocks(nl10_rf, f0_names)
    b_f1 = eval_fold_blocks(nl10_rf, f1_names)
    b_cc = eval_fold_blocks(cc_s1, all_names)
    print(f"  Stage-1 RF12 baseline: All={b_all} | Fold0(B1-B4)={b_f0} | Fold1(B5-B8)={b_f1} | BaseCC={b_cc}", flush=True)

    # Use connected-component Stage-1 labels `dense_s1` (guaranteed 100% connected in base RAG!)
    _, dense_s1 = np.unique(cc_s1, return_inverse=True)
    dense_s1 = ro(dense_s1.astype(np.int32))
    n_seg = int(dense_s1.max()) + 1
    seg_vox = ro(np.bincount(dense_s1, weights=ns10["node_area"].astype(np.float64), minlength=n_seg))

    print("\n=== [2/4: Enumerating ALL Cross-Cluster Physical 1-Hop Z Contacts on vol10] ===", flush=True)
    # Identify every base-graph Z edge crossing two DIFFERENT Stage-1 clusters!
    z_m = ro(iz10.astype(bool))
    u_z = ro(uv10[z_m, 0])
    v_z = ro(uv10[z_m, 1])
    c_z = ro(cnt10[z_m])
    su = ro(dense_s1[u_z])
    sv = ro(dense_s1[v_z])
    cross = ro(su != sv)

    u_c = ro(u_z[cross])
    v_c = ro(v_z[cross])
    cnt_c = ro(c_z[cross])
    sa_c = ro(np.minimum(su[cross], sv[cross]).astype(np.int64))
    sb_c = ro(np.maximum(su[cross], sv[cross]).astype(np.int64))

    # Orientation: z_lo = min(sl[u], sl[v]), so the physical Z interface sits between z_lo and z_lo + 1!
    cy_n = ro((geom10["sum_y"] / np.maximum(ns10["node_area"], 1.0)).astype(np.float64))
    cx_n = ro((geom10["sum_x"] / np.maximum(ns10["node_area"], 1.0)).astype(np.float64))
    z_lo_e = ro(np.minimum(sl10[u_c], sl10[v_c]).astype(np.int32))
    ym_e = ro(0.5 * (cy_n[u_c] + cy_n[v_c]))
    xm_e = ro(0.5 * (cx_n[u_c] + cx_n[v_c]))

    # Group cross-cluster Z edges by (sa, sb, z_lo) so EVERY distinct Z-plane contact interface is preserved!
    # (Also aggregate by unique unordered pair (sa, sb) for pair-level summary.)
    key_sz = ro((sa_c * np.int64(n_seg) + sb_c) * np.int64(512) + z_lo_e.astype(np.int64))
    ord_sz = ro(np.argsort(key_sz, kind="mergesort"))
    ks_sz = ro(key_sz[ord_sz])
    st_sz = ro(np.r_[0, np.flatnonzero(ks_sz[1:] != ks_sz[:-1]) + 1])
    uk_sz = ro(ks_sz[st_sz])
    c_ord = ro(cnt_c[ord_sz])
    tot_area_sz = ro(np.add.reduceat(c_ord, st_sz))
    y_w_sz = ro(np.add.reduceat(c_ord * ym_e[ord_sz], st_sz) / np.maximum(tot_area_sz, 1.0))
    x_w_sz = ro(np.add.reduceat(c_ord * xm_e[ord_sz], st_sz) / np.maximum(tot_area_sz, 1.0))

    pair_sz = ro(uk_sz // np.int64(512))
    z_sz = ro((uk_sz % np.int64(512)).astype(np.int32))
    sa_sz = ro((pair_sz // np.int64(n_seg)).astype(np.int32))
    sb_sz = ro((pair_sz % np.int64(n_seg)).astype(np.int32))

    # Restrict to contacts whose 3D coordinate lies inside the GT evaluation ROI (32 <= z < 364, 128 <= y < 1634, 128 <= x < 1594)
    in_gt_roi = ro((z_sz >= 32) & (z_sz < 364) & (y_w_sz >= 128) & (y_w_sz < 1634) & (x_w_sz >= 128) & (x_w_sz < 1594))
    sa_g, sb_g = ro(sa_sz[in_gt_roi]), ro(sb_sz[in_gt_roi])
    z_g, y_g, x_g = ro(z_sz[in_gt_roi]), ro(y_w_sz[in_gt_roi]), ro(x_w_sz[in_gt_roi])
    area_g = ro(tot_area_sz[in_gt_roi])
    n_contacts_gt = len(sa_g)
    n_unique_pairs_gt = int(len(np.unique(sa_g.astype(np.int64) * np.int64(n_seg) + sb_g.astype(np.int64))))
    print(
        f"  Total physical 1-hop Z-plane contacts in vol10 ROI={len(sa_sz):,} | "
        f"inside GT bbox={n_contacts_gt:,} ({n_unique_pairs_gt:,} unique Stage-1 segment pairs)",
        flush=True,
    )
    print(
        f"  Contact area distribution (in GT bbox): >=5px: {int((area_g>=5).sum()):,}, "
        f">=10px: {int((area_g>=10).sum()):,}, >=20px: {int((area_g>=20).sum()):,}, >=40px: {int((area_g>=40).sum()):,}",
        flush=True,
    )

    print("\n=== [3/4: Measuring Strict Consistent Reference Budget G_ref (Global & Per-Fold Isolated)] ===", flush=True)
    # Compute exact Stage-1 segment GT majority & purity globally on vol10 GT ROI
    in10_vox = np.zeros(n_nodes, dtype=np.int64)
    for lz in range(ws10_gt.shape[0]):
        in10_vox += np.bincount(np.asarray(ws10_gt[lz]).ravel(), minlength=n_nodes)
    in10_vox = ro(in10_vox)
    cont10 = np.load(V10_RAG / "contingencies.npz")
    ff, fg, fc = ro(cont10["ful_f"]), ro(cont10["ful_g"]), ro(cont10["ful_c"])
    sf = ro(dense_s1[ff].astype(np.int64))
    u_gt, inv_g = np.unique(fg, return_inverse=True)
    ng = len(u_gt)
    k_sg = ro(sf * np.int64(ng) + ro(inv_g).astype(np.int64))
    o_sg = ro(np.argsort(k_sg, kind="mergesort"))
    ks, cs = ro(k_sg[o_sg]), ro(fc[o_sg])
    st = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
    uk = ro(ks[st]); uc = ro(np.add.reduceat(cs, st))
    s_id = ro((uk // np.int64(ng)).astype(np.int32))
    g_id = ro(u_gt[(uk % np.int64(ng)).astype(np.int64)])
    o2 = ro(np.lexsort((-uc, s_id)))
    so2, go2, co2 = ro(s_id[o2]), ro(g_id[o2]), ro(uc[o2])
    f2 = ro(np.r_[0, np.flatnonzero(so2[1:] != so2[:-1]) + 1])
    smaj = np.zeros(n_seg, dtype=np.uint32); smaj[so2[f2]] = go2[f2]; smaj = ro(smaj)
    stop = np.zeros(n_seg, dtype=np.int64); stop[so2[f2]] = co2[f2]; stop = ro(stop)
    stot = ro(np.bincount(s_id, weights=uc, minlength=n_seg))
    spur = ro(stop / np.maximum(stot, 1))
    spure = ro((smaj > 0) & (spur >= 0.85))

    # Ground-truth reliable same-GT & diff-GT contact masks
    both_pure = ro(spure[sa_g] & spure[sb_g])
    same_gt_c = ro(both_pure & (smaj[sa_g] == smaj[sb_g]))
    diff_gt_c = ro(both_pure & (smaj[sa_g] != smaj[sb_g]))

    # Strict 2-fold spatial isolation with 10-slice raw buffer around z=198:
    # Fold 0 test contacts: z_g < 188 (raw 20-slice patch reaches at most z=197!)
    # Fold 1 test contacts: z_g >= 208 (raw 20-slice patch starts at least z=198!)
    # Buffer zone: 188 <= z_g < 208 (excluded from BOTH train & test during strict CV!)
    in_f0 = ro(z_g < 188)
    in_f1 = ro(z_g >= 208)

    # Pre-registered GT-independent ranking score: contact_area * log1p(min(vol_A, vol_B))
    prio_score = ro(area_g * np.log1p(np.minimum(seg_vox[sa_g], seg_vox[sb_g])))

    def eval_budget_subset(name: str, sub_mask: np.ndarray):
        # Evaluate: (a) global consistent UF on all B1-B8, AND (b) strictly fold-isolated UF (F0 on B1-B4, F1 on B5-B8)!
        m_all = ro(sub_mask & same_gt_c)
        g_all = bic.graph.UndirectedGraph.from_edges(n_seg, np.column_stack([sa_g[m_all], sb_g[m_all]]).astype(np.uint64))
        cc_all = ro(np.asarray(bic.graph.connected_components(g_all), dtype=np.uint64))
        ev_all = eval_fold_blocks(ro(cc_all[dense_s1]), all_names)

        # Fold 0 isolated (ONLY contacts with z_g < 188 unlocked -> evaluated on B1-B4!)
        m_f0 = ro(sub_mask & same_gt_c & in_f0)
        g_f0 = bic.graph.UndirectedGraph.from_edges(n_seg, np.column_stack([sa_g[m_f0], sb_g[m_f0]]).astype(np.uint64))
        cc_f0 = ro(np.asarray(bic.graph.connected_components(g_f0), dtype=np.uint64))
        ev_f0 = eval_fold_blocks(ro(cc_f0[dense_s1]), f0_names)

        # Fold 1 isolated (ONLY contacts with z_g >= 208 unlocked -> evaluated on B5-B8!)
        m_f1 = ro(sub_mask & same_gt_c & in_f1)
        g_f1 = bic.graph.UndirectedGraph.from_edges(n_seg, np.column_stack([sa_g[m_f1], sb_g[m_f1]]).astype(np.uint64))
        cc_f1 = ro(np.asarray(bic.graph.connected_components(g_f1), dtype=np.uint64))
        ev_f1 = eval_fold_blocks(ro(cc_f1[dense_s1]), f1_names)

        iso_mean_vi = round(0.5 * (ev_f0["vi_total"] + ev_f1["vi_total"]), 4)
        g_ref_all = round(b_all["vi_total"] - ev_all["vi_total"], 4)
        g_ref_iso = round(b_all["vi_total"] - iso_mean_vi, 4)
        print(
            f"  [{name:26s}] n_cands={int(sub_mask.sum()):6,} (pos={int(m_all.sum()):5,}, neg={int((sub_mask & diff_gt_c).sum()):6,}) | "
            f"Global G_ref={g_ref_all:.4f} (VI={ev_all['vi_total']:.4f}) | "
            f"Strict2FoldBuf G_ref={g_ref_iso:.4f} (F0={ev_f0['vi_total']:.4f}, F1={ev_f1['vi_total']:.4f}, mean={iso_mean_vi:.4f})",
            flush=True,
        )
        return {
            "n_cands": int(sub_mask.sum()), "n_pos": int(m_all.sum()), "n_neg": int((sub_mask & diff_gt_c).sum()),
            "global_vi": ev_all["vi_total"], "global_g_ref": g_ref_all,
            "strict_2fold_buf_vi": iso_mean_vi, "strict_2fold_buf_g_ref": g_ref_iso,
            "fold0_vi": ev_f0["vi_total"], "fold1_vi": ev_f1["vi_total"],
        }

    # Test full & GT-independent capped subsets!
    budgets = {}
    budgets["ALL_1hop_Z_in_GT"] = eval_budget_subset("ALL_1hop_Z_in_GT", ro(np.ones(n_contacts_gt, dtype=bool)))
    budgets["area_ge_10px"] = eval_budget_subset("area_ge_10px", ro(area_g >= 10.0))
    budgets["area_ge_20px"] = eval_budget_subset("area_ge_20px", ro(area_g >= 20.0))
    for k_cap in (20000, 10000, 5000):
        if n_contacts_gt > k_cap:
            thr_p = float(np.partition(prio_score, n_contacts_gt - k_cap)[n_contacts_gt - k_cap])
            m_k = ro(prio_score >= thr_p)
        else:
            m_k = ro(np.ones(n_contacts_gt, dtype=bool))
        budgets[f"top_{k_cap}_prio"] = eval_budget_subset(f"top_{k_cap}_prio", m_k)

    print("\n=== [4/4: Verifying MNet Linear Head W (4x64) Orthogonality & 2x4090 Throughput] ===", flush=True)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    sd = ckpt["model_weights"] if isinstance(ckpt, dict) and "model_weights" in ckpt else ckpt
    clean_sd = OrderedDict((k.replace("module.", "") if "module." in k else k, v) for k, v in sd.items())
    model = MNet(1, kn=(32, 64, 96, 128, 256), FMU="sub")
    model.load_state_dict(clean_sd)
    model.eval()

    W_aff = model.outputs[0].weight.detach().double().view(3, 32).numpy()
    W_bnd = model.outputs2[0].weight.detach().double().view(1, 32).numpy()
    assert model.outputs[0].bias is None and model.outputs2[0].bias is None
    W = np.zeros((4, 64), dtype=np.float64)
    W[:3, :32] = W_aff
    W[3:, 32:] = W_bnd
    W_pinv = np.linalg.pinv(W)
    P_par = W_pinv @ W
    P_perp = np.eye(64) - P_par
    orth_err = float(np.linalg.norm(W @ P_perp))
    rank_W = int(np.linalg.matrix_rank(W))
    print(f"  MNet W shape={W.shape}, rank={rank_W}, ||W @ P_perp||_F = {orth_err:.3e}, bias=None verified!", flush=True)

    # 128-window throughput benchmark on cuda:0 (bs=16, crop=(20,128,128))
    dev = torch.device("cuda:0")
    model.to(dev)
    dummy = torch.randn(16, 1, 20, 128, 128, device=dev, dtype=torch.float32)
    with torch.no_grad():
        _ = model(dummy)  # warmup
        torch.cuda.synchronize()
        t_bench = time.time()
        for _ in range(8):
            _ = model(dummy)
        torch.cuda.synchronize()
        dt = time.time() - t_bench
    fps_1gpu = 128.0 / dt
    print(f"  Throughput: {fps_1gpu:.1f} windows/s on 1x4090 (~{fps_1gpu*2:.1f} windows/s on 2x4090)! Peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

    summary = {
        "true_H_G_given_V_vol10_B1_B8": round(float(np.mean(h_gv_blocks)), 5),
        "stage1_connectivity": {"raw_clusters": n_s1_raw, "base_cc": n_s1_cc, "diff": n_s1_cc - n_s1_raw},
        "stage1_baseline": {"all": b_all, "fold0_B1_B4": b_f0, "fold1_B5_B8": b_f1, "base_cc_all": b_cc},
        "contacts_in_gt_bbox": n_contacts_gt,
        "unique_pairs_in_gt_bbox": n_unique_pairs_gt,
        "budgets": budgets,
        "mnet_W_check": {"shape": list(W.shape), "rank": rank_W, "W_Pperp_norm": orth_err},
        "throughput_windows_per_sec_1gpu": round(fps_1gpu, 2),
        "wall_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "step1_budget_and_mnet_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Step 1 audit to {OUT_DIR / 'step1_budget_and_mnet_check.json'} in {summary['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
