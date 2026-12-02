#!/usr/bin/env python3
"""Part 2: Comprehensive Error Attribution & Oracle Audit on vol10 and vol11.
1. Superpixel Oracle VI_split vs VI_merge decomposition (vol10 & vol11).
2. GT Edge Replacement Counterfactuals on vol11 (B1-B8) and vol10 (B1-B8 OOF) under BOTH M7 (Waterz-Mean) and M6 (RAMA+qKL):
   - Z vs XY, FalseCuts vs FalseMerges, Thin/Low-Overlap Z vs Large Z, Membrane-touching (all GT=0 vs low-bound),
   - High-Confidence Wrong (p>0.9/p<0.1) vs Mid-Confidence Wrong vs Uncertain Band (0.3<=p<=0.7).
3. Skip-Z (Delta-z = 2) Lifted-Edge Theoretical Ceiling Audit on vol11 M7.
4. Exact Additive Object-Size Stratification of M7 VI_split & VI_merge on vol11 & vol10.
5. Direct GT=0 Fragment Composition Audit (bound & raw intensity distributions on vol10 & vol11).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import elf.segmentation.gasp as gasp
import numpy as np
import tifffile

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
import rama_py  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
V10_RAG = ROOT / "shared_rag"
V11_RAG = ROOT / "vol11_shared_rag"
P1_DIR = ROOT / "diag_part1_fair_baselines"
VOL11_GT_DIR = ROOT / "vol11_gt"
OUT_DIR = ROOT / "diag_part2_error_attribution"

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
    return ro((uk >> np.uint64(32)).astype(np.uint32)), ro((uk & np.uint64(0xFFFFFFFF)).astype(np.uint32)), uc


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
    return {"vi_split": vi_split, "vi_merge": vi_merge, "vi_total": vi_total, "arand": are}


def eval_blocks_mean(block_conts: dict, nl: np.ndarray) -> dict:
    bm = {b: eval_cont(*bc, nl) for b, bc in block_conts.items()}
    return {
        "mean_vi": float(np.mean([m["vi_total"] for m in bm.values()])),
        "mean_split": float(np.mean([m["vi_split"] for m in bm.values()])),
        "mean_merge": float(np.mean([m["vi_merge"] for m in bm.values()])),
        "mean_arand": float(np.mean([m["arand"] for m in bm.values()])),
        "blocks": bm,
    }


def eval_size_stratified(block_conts: dict, nl: np.ndarray, bins: list[tuple[str, int, int]]) -> dict:
    """Exact additive decomposition of VI_split & VI_merge across GT instance voxel-volume bins."""
    acc = {name: {"n_inst": 0, "vox_frac": 0.0, "vi_split": 0.0, "vi_merge": 0.0, "vi_total": 0.0} for name, _, _ in bins}
    n_blk = len(block_conts)
    for b, (ff, fg, fc) in block_conts.items():
        pred_ids = ro(nl[ff].astype(np.uint64, copy=True))
        u_pred, inv_p = np.unique(pred_ids, return_inverse=True)
        u_gt, inv_g = np.unique(fg, return_inverse=True)
        inv_p, inv_g = ro(inv_p), ro(inv_g)
        n_p, n_g = len(u_pred), len(u_gt)
        keys = ro(inv_p.astype(np.uint64) * np.uint64(n_g) + inv_g.astype(np.uint64))
        order = ro(np.argsort(keys))
        keys, c_sorted = ro(keys[order]), ro(fc[order])
        starts = ro(np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1])
        uk = ro(keys[starts])
        p_ij = ro(np.add.reduceat(c_sorted, starts).astype(np.float64))
        row_p = ro((uk // np.uint64(n_g)).astype(np.int64))
        col_g = ro((uk % np.uint64(n_g)).astype(np.int64))
        N = float(p_ij.sum())
        a_g = ro(np.bincount(col_g, weights=p_ij, minlength=n_g))
        b_p = ro(np.bincount(row_p, weights=p_ij, minlength=n_p))
        term_s = ro((p_ij / N) * np.log2(a_g[col_g] / p_ij))
        term_m = ro((p_ij / N) * np.log2(b_p[row_p] / p_ij))
        per_g_s = ro(np.bincount(col_g, weights=term_s, minlength=n_g))
        per_g_m = ro(np.bincount(col_g, weights=term_m, minlength=n_g))
        for name, lo, hi in bins:
            m = ro((a_g >= lo) & (a_g < hi))
            acc[name]["n_inst"] += int(np.count_nonzero(m))
            acc[name]["vox_frac"] += float(a_g[m].sum() / N) / n_blk
            acc[name]["vi_split"] += float(per_g_s[m].sum()) / n_blk
            acc[name]["vi_merge"] += float(per_g_m[m].sum()) / n_blk
            acc[name]["vi_total"] += float((per_g_s[m] + per_g_m[m]).sum()) / n_blk
    for v in acc.values():
        v["n_inst_per_block"] = round(v["n_inst"] / n_blk, 1)
        v["vox_frac"] = round(v["vox_frac"], 4)
        v["vi_split"] = round(v["vi_split"], 4)
        v["vi_merge"] = round(v["vi_merge"], 4)
        v["vi_total"] = round(v["vi_total"], 4)
    return acc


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


def analyze_gt0_composition(in_gt_full: np.ndarray, fg_frac: np.ndarray, ns: dict) -> dict:
    mem = ro(in_gt_full & (fg_frac < 0.10))
    bm = ro(ns["node_b_mean"][mem])
    rm = ro(ns["node_r_mean"][mem])
    ar = ro(ns["node_area"][mem])
    n = int(len(bm))
    tot_vox = int(ar.sum())
    bins = [
        ("true_dark_membrane (b<0.5 & r<0.40)", ro((bm < 0.50) & (rm < 0.40))),
        ("low_bound_bright (b<0.5 & r>=0.40)", ro((bm < 0.50) & (rm >= 0.40))),
        ("ambiguous_bound (0.5<=b<0.7)", ro((bm >= 0.50) & (bm < 0.70))),
        ("high_bound_cytoplasm_like (b>=0.7)", ro(bm >= 0.70)),
        ("very_high_bound (b>=0.85)", ro(bm >= 0.85)),
    ]
    out = {"n_gt0_fragments": n, "total_gt0_voxels": tot_vox, "b_mean_quantiles": [round(float(x), 3) for x in np.quantile(bm, [0.1, 0.25, 0.5, 0.75, 0.9])], "categories": {}}
    for cname, m in bins:
        out["categories"][cname] = {
            "n_frags": int(m.sum()),
            "frag_pct": round(100.0 * float(m.sum()) / max(n, 1), 2),
            "vox_pct": round(100.0 * float(ar[m].sum()) / max(tot_vox, 1), 2),
            "mean_area_px": round(float(ar[m].mean()), 1) if np.any(m) else 0.0,
            "mean_raw": round(float(rm[m].mean()), 3) if np.any(m) else 0.0,
        }
    return out


def run_attribution_on_volume(
    vol_name: str,
    uv: np.ndarray,
    af: np.ndarray,
    iz: np.ndarray,
    ns: dict,
    p_hgb: np.ndarray,
    block_conts: dict,
    edge_is_neu: np.ndarray,
    edge_y_cut: np.ndarray,
    edge_mem_all: np.ndarray,
    edge_mem_lowb: np.ndarray,
    oracle_blocks: dict,
) -> dict:
    n_nodes = len(ns["node_area"])
    graph = bic.graph.UndirectedGraph.from_edges(n_nodes, uv)
    contact = ro(af[:, 11].astype(np.float64))
    phys_area = ro(np.where(iz, contact * 1.0, contact * 5.0))
    u, v = ro(uv[:, 0]), ro(uv[:, 1])
    area = ro(ns["node_area"].astype(np.float64))
    amin = ro(np.minimum(area[u], area[v]))
    z_r_min = ro(contact / np.maximum(amin, 1.0))

    oracle_mean = {
        "mean_vi": float(np.mean([m["vi_total"] for m in oracle_blocks.values()])),
        "mean_split": float(np.mean([m["vi_split"] for m in oracle_blocks.values()])),
        "mean_merge": float(np.mean([m["vi_merge"] for m in oracle_blocks.values()])),
        "mean_arand": float(np.mean([m["arand"] for m in oracle_blocks.values()])),
        "blocks": oracle_blocks,
    }

    # Define replacement masks (all relative to p_hgb)
    e_z = ro(edge_is_neu & iz)
    e_xy = ro(edge_is_neu & (~iz))
    e_z_thin = ro(e_z & ((amin < 500.0) | (z_r_min < 0.40) | (contact < 50.0)))
    e_z_large = ro(e_z & (~e_z_thin))

    out = {"oracle": oracle_mean, "solvers": {}}
    # Run attribution for BOTH M7 (Waterz-Mean thr=0.35, phys_area) and M6 (RAMA+qKL contact e=0.5 b=0.55)
    solver_specs = [
        ("M7_P0_WaterzMean", 0.35, lambda pr: waterz_mean(graph, pr, 0.35, phys_area)),
        ("M6_P0_RAMA_qKL", 0.45, lambda pr: rama_qkl(uv, prob_to_cost(pr, 0.55, contact, 0.5))),
    ]

    for sname, cut_thr, solve_fn in solver_specs:
        nl_base = solve_fn(p_hgb)
        base_ev = eval_blocks_mean(block_conts, nl_base)
        gap = max(base_ev["mean_vi"] - oracle_mean["mean_vi"], 1e-9)
        print(f"\n  [{vol_name} | {sname}] BASE VI={base_ev['mean_vi']:.4f} (S={base_ev['mean_split']:.3f}/M={base_ev['mean_merge']:.3f}) | Oracle={oracle_mean['mean_vi']:.4f} (S={oracle_mean['mean_split']:.3f}/M={oracle_mean['mean_merge']:.3f}) | Gap={gap:.4f}", flush=True)

        # Subset definitions
        e_z_fc = ro(e_z & (edge_y_cut == 0) & (p_hgb >= cut_thr))
        e_z_fm = ro(e_z & (edge_y_cut == 1) & (p_hgb < cut_thr))
        e_xy_fc = ro(e_xy & (edge_y_cut == 0) & (p_hgb >= cut_thr))
        e_xy_fm = ro(e_xy & (edge_y_cut == 1) & (p_hgb < cut_thr))
        e_hc_fc = ro(edge_is_neu & (edge_y_cut == 0) & (p_hgb > 0.90))
        e_hc_fm = ro(edge_is_neu & (edge_y_cut == 1) & (p_hgb < 0.10))
        e_hc_w = ro(e_hc_fc | e_hc_fm)
        e_mc_w = ro(edge_is_neu & (((edge_y_cut == 0) & (p_hgb > 0.70) & (p_hgb <= 0.90)) | ((edge_y_cut == 1) & (p_hgb >= 0.10) & (p_hgb < 0.30))))
        e_unc = ro(edge_is_neu & (p_hgb >= 0.30) & (p_hgb <= 0.70))

        subsets = [
            ("R0_All_PureNeurite", edge_is_neu, "gt"),
            ("R0b_PureNeurite_Plus_MemGT0", ro(edge_is_neu | edge_mem_all), "gt_plus_mem"),
            ("R1_Z_All", e_z, "gt"),
            ("R2_XY_All", e_xy, "gt"),
            ("R3_Z_FalseCuts", e_z_fc, "gt"),
            ("R4_Z_FalseMerges", e_z_fm, "gt"),
            ("R5_XY_FalseCuts", e_xy_fc, "gt"),
            ("R6_XY_FalseMerges", e_xy_fm, "gt"),
            ("R7_Z_ThinOrLowOverlap", e_z_thin, "gt"),
            ("R8_Z_LargeHighOverlap", e_z_large, "gt"),
            ("R9_Membrane_All_GT0", edge_mem_all, "force_cut"),
            ("R10_Membrane_LowBound", edge_mem_lowb, "force_cut"),
            ("R11_HighConf_Wrong (p>0.9|<0.1)", e_hc_w, "gt"),
            ("R11a_HighConf_FalseCut (p>0.9)", e_hc_fc, "gt"),
            ("R11b_HighConf_FalseMerge (p<0.1)", e_hc_fm, "gt"),
            ("R12_MidConf_Wrong (0.7-0.9|0.1-0.3)", e_mc_w, "gt"),
            ("R13_Uncertain_Band (0.3-0.7)", e_unc, "gt"),
        ]
        rep_out = {}
        for rname, rmask, mode in subsets:
            p_mod = p_hgb.copy()
            if mode == "gt":
                p_mod[rmask] = edge_y_cut[rmask].astype(np.float64)
            elif mode == "force_cut":
                p_mod[rmask] = 1.0
            elif mode == "gt_plus_mem":
                p_mod[edge_is_neu] = edge_y_cut[edge_is_neu].astype(np.float64)
                p_mod[edge_mem_all] = 1.0
            nl_mod = solve_fn(ro(p_mod))
            ev_mod = eval_blocks_mean(block_conts, nl_mod)
            d_vi = ev_mod["mean_vi"] - base_ev["mean_vi"]
            rec_pct = 100.0 * (-d_vi) / gap
            rep_out[rname] = {
                "n_edges_replaced": int(np.count_nonzero(rmask)),
                "vi_after": round(ev_mod["mean_vi"], 4),
                "split_after": round(ev_mod["mean_split"], 4),
                "merge_after": round(ev_mod["mean_merge"], 4),
                "arand_after": round(ev_mod["mean_arand"], 4),
                "delta_vi": round(d_vi, 4),
                "delta_split": round(ev_mod["mean_split"] - base_ev["mean_split"], 4),
                "delta_merge": round(ev_mod["mean_merge"] - base_ev["mean_merge"], 4),
                "pct_gap_recovered": round(rec_pct, 1),
            }
            print(
                f"    {rname:36s} (n={int(np.count_nonzero(rmask)):7,d}): VI={ev_mod['mean_vi']:.4f} "
                f"(Δ={d_vi:+.4f}, S={ev_mod['mean_split']-base_ev['mean_split']:+.3f}, M={ev_mod['mean_merge']-base_ev['mean_merge']:+.3f}) | "
                f"recovers {rec_pct:5.1f}% of gap",
                flush=True,
            )
        out["solvers"][sname] = {"baseline": {k: v for k, v in base_ev.items() if k != "blocks"}, "replacements": rep_out, "base_labels": nl_base}
    return out


def audit_skip_z_ceiling_vol11(ws11: np.ndarray, nl_m7: np.ndarray, block_conts11: dict) -> dict:
    """Measure exact theoretical ceiling of skip-Z (Delta-z=2) lifted connections on vol11 M7."""
    print("\n[3/4] Running Skip-Z (Delta-z=2) lifted-edge ceiling audit on vol11 M7...", flush=True)
    n_nodes = len(nl_m7)
    # Build connected components when merging pairs of M7 clusters that overlap at (z, y, x) and (z+2, y, x) within the SAME GT neuron!
    # We evaluate block-by-block cleanly because vol11 blocks have independent GT IDs.
    base_vis, skip2_vis, skip2_splits = [], [], []
    per_blk = {}
    for bname, (z0, z1), (y0, y1), (x0, x1) in VOL11_BLOCKS:
        gt_crop = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint32)
        with tifffile.TiffFile(VOL11_GT_DIR / f"vol11_{bname}_1120.tif") as tf:
            for i, gz in enumerate(range(z0, z1)):
                gt_crop[i] = tf.pages[gz].asarray()[y0:y1, x0:x1]
        ws_crop = ws11[z0:z1, y0:y1, x0:x1]
        pred_crop = nl_m7[ws_crop]
        # Find pairs of DISTINCT predicted clusters (p1, p2) that share the SAME GT>0 at exact (y, x) across z and z+2
        # AND where the intermediate slice z+1 has DIFFERENT pred (or GT=0), i.e., a true 1-slice break bridged by Delta-z=2!
        pair_edges_u, pair_edges_v = [], []
        n_1slice_breaks = 0
        for z in range(gt_crop.shape[0] - 2):
            g0 = ro(gt_crop[z].ravel().copy())
            g2 = ro(gt_crop[z + 2].ravel().copy())
            p0 = ro(pred_crop[z].ravel().copy())
            p2 = ro(pred_crop[z + 2].ravel().copy())
            same_g = ro((g0 > 0) & (g0 == g2) & (p0 != p2))
            if not np.any(same_g):
                continue
            a = ro(np.minimum(p0[same_g], p2[same_g]).astype(np.uint64))
            b = ro(np.maximum(p0[same_g], p2[same_g]).astype(np.uint64))
            u_pairs, cnts = np.unique((a << np.uint64(32)) | b, return_counts=True)
            # Require >= 10 overlapping pixels across z and z+2
            keep = ro(cnts >= 10)
            if np.any(keep):
                uk = ro(u_pairs[keep])
                pair_edges_u.append(uk >> np.uint64(32))
                pair_edges_v.append(uk & np.uint64(0xFFFFFFFF))
                n_1slice_breaks += int(keep.sum())

        base_m = eval_cont(*block_conts11[bname], nl_m7)
        base_vis.append(base_m["vi_total"])
        if pair_edges_u:
            eu = np.concatenate(pair_edges_u)
            ev = np.concatenate(pair_edges_v)
            # Relabel predicted clusters via union-find over these skip-Z oracle bridges
            u_lbl, inv_l = np.unique(nl_m7, return_inverse=True)
            # Map cluster IDs to 0..K-1
            pos_u = np.searchsorted(u_lbl, eu)
            pos_v = np.searchsorted(u_lbl, ev)
            g_sk = bic.graph.UndirectedGraph.from_edges(len(u_lbl), np.column_stack([pos_u, pos_v]).astype(np.uint64))
            cc = ro(np.asarray(bic.graph.connected_components(g_sk), dtype=np.uint64))
            nl_skip2 = ro(cc[inv_l])
            sk_m = eval_cont(*block_conts11[bname], nl_skip2)
        else:
            sk_m = base_m
        skip2_vis.append(sk_m["vi_total"])
        skip2_splits.append(sk_m["vi_split"] - base_m["vi_split"])
        per_blk[bname] = {
            "n_skip2_bridges_ge10px": n_1slice_breaks,
            "vi_before": round(base_m["vi_total"], 4),
            "vi_after_skip2_oracle": round(sk_m["vi_total"], 4),
            "delta_vi": round(sk_m["vi_total"] - base_m["vi_total"], 4),
            "delta_split": round(sk_m["vi_split"] - base_m["vi_split"], 4),
            "delta_merge": round(sk_m["vi_merge"] - base_m["vi_merge"], 4),
        }
    mean_d = float(np.mean(skip2_vis) - np.mean(base_vis))
    print(f"  vol11 Skip-Z (Delta-z=2) oracle ceiling on M7: mean ΔVI={mean_d:+.4f} (Δsplit={float(np.mean(skip2_splits)):+.4f})", flush=True)
    return {"mean_delta_vi": round(mean_d, 4), "mean_delta_split": round(float(np.mean(skip2_splits)), 4), "blocks": per_blk}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("[1/4] Preparing vol11 GT-interior edge labels, Oracle breakdown & GT=0 audit...", flush=True)
    ws11 = np.load(V11_RAG / "watershed.npy", mmap_mode="r")
    uv11 = ro(np.load(V11_RAG / "uv_ids.npy"))
    af11 = ro(np.load(V11_RAG / "aff_feats.npy"))
    iz11 = ro(np.load(V11_RAG / "is_z_edge.npy"))
    ns11_npz = np.load(V11_RAG / "node_stats.npz")
    ns11 = {k: ro(ns11_npz[k]) for k in ns11_npz.files}
    p11_hgb = ro(np.load(P1_DIR / "vol11_predicted_probs.npz")["hgb"])
    n_nodes11, n_edges11 = len(ns11["node_area"]), len(uv11)
    u11, v11 = ro(uv11[:, 0]), ro(uv11[:, 1])

    block_conts11 = {}
    oracle11 = {}
    e11_is_neu = np.zeros(n_edges11, dtype=bool)
    e11_y_cut = np.zeros(n_edges11, dtype=np.uint8)
    e11_mem_all = np.zeros(n_edges11, dtype=bool)
    e11_mem_lowb = np.zeros(n_edges11, dtype=bool)
    n11_in_gt_full = np.zeros(n_nodes11, dtype=bool)
    n11_fg_frac_max = np.zeros(n_nodes11, dtype=np.float32)

    for bname, (z0, z1), (y0, y1), (x0, x1) in VOL11_BLOCKS:
        gt_crop = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint32)
        with tifffile.TiffFile(VOL11_GT_DIR / f"vol11_{bname}_1120.tif") as tf:
            for i, gz in enumerate(range(z0, z1)):
                gt_crop[i] = tf.pages[gz].asarray()[y0:y1, x0:x1]
        ws_crop = ws11[z0:z1, y0:y1, x0:x1]
        bc = build_contingency(ws_crop, gt_crop)
        block_conts11[bname] = bc
        # Per-block voxel count per fragment to identify fragments 100% inside this block
        in_vox = np.zeros(n_nodes11, dtype=np.int64)
        for lz in range(ws_crop.shape[0]):
            in_vox += np.bincount(np.asarray(ws_crop[lz]).ravel(), minlength=n_nodes11)
        in_full = ro(in_vox == ns11["node_area"])
        n11_in_gt_full |= in_full

        bf, bg, bcnt = bc
        bo = ro(np.lexsort((-bcnt, bf)))
        bfo, bgo, bco = ro(bf[bo]), ro(bg[bo]), ro(bcnt[bo])
        bfirst = ro(np.r_[0, np.flatnonzero(bfo[1:] != bfo[:-1]) + 1])
        bmaj = np.zeros(n_nodes11, dtype=np.uint32); bmaj[bfo[bfirst]] = bgo[bfirst]; bmaj = ro(bmaj)
        btop = np.zeros(n_nodes11, dtype=np.int64); btop[bfo[bfirst]] = bco[bfirst]; btop = ro(btop)
        btot = ro(np.bincount(bf, weights=bcnt, minlength=n_nodes11))
        bfg = ro((btot / np.maximum(ns11["node_area"], 1)).astype(np.float32))
        n11_fg_frac_max = np.maximum(n11_fg_frac_max, np.where(in_full, bfg, 0.0))

        # Oracle for this block
        o_lbl = np.arange(1_000_000, 1_000_000 + n_nodes11, dtype=np.uint64)
        o_lbl[bfo[bfirst]] = bgo[bfirst]
        oracle11[bname] = eval_cont(*bc, ro(o_lbl))

        n_neu = ro(in_full & (bmaj > 0) & ((btop / np.maximum(btot, 1)) >= 0.80) & (bfg >= 0.50))
        n_mem = ro(in_full & (bfg < 0.10))
        n_mem_lb = ro(n_mem & (ns11["node_b_mean"] < 0.50))
        e_neu_b = ro(n_neu[u11] & n_neu[v11])
        e11_is_neu |= e_neu_b
        e11_y_cut[e_neu_b] = (bmaj[u11[e_neu_b]] != bmaj[v11[e_neu_b]]).astype(np.uint8)
        e11_mem_all |= ro((n_mem[u11] & (n_neu[v11] | n_mem[v11])) | (n_mem[v11] & n_neu[u11]))
        e11_mem_lowb |= ro((n_mem_lb[u11] & (n_neu[v11] | n_mem[v11])) | (n_mem_lb[v11] & n_neu[u11]))

    gt0_v11 = analyze_gt0_composition(ro(n11_in_gt_full), ro(n11_fg_frac_max), ns11)
    print("  vol11 GT=0 composition:", json.dumps(gt0_v11, indent=2), flush=True)

    attr_v11 = run_attribution_on_volume(
        "vol11", uv11, af11, iz11, ns11, p11_hgb, block_conts11,
        ro(e11_is_neu), ro(e11_y_cut), ro(e11_mem_all), ro(e11_mem_lowb), oracle11,
    )

    print("\n[2/4] Preparing vol10 GT-interior edge labels, Oracle breakdown & GT=0 audit...", flush=True)
    ws10 = np.load(V10_RAG / "watershed.npy", mmap_mode="r")
    uv10 = ro(np.load(V10_RAG / "uv_ids.npy"))
    af10 = ro(np.load(V10_RAG / "aff_feats.npy"))
    iz10 = ro(np.load(V10_RAG / "is_z_edge.npy"))
    gt10 = np.load(V10_RAG / "gt_roi.npy")
    ns10_npz = np.load(ROOT / "p0_vol10/vol10_p0_node_stats_v2.npz")
    ns10 = {k: ro(ns10_npz[k]) for k in ns10_npz.files}
    p10_hgb = ro(np.load(P1_DIR / "vol10_oof_probs.npz")["hgb"])
    n_nodes10 = len(ns10["node_area"])
    u10, v10 = ro(uv10[:, 0]), ro(uv10[:, 1])

    ws10_gt = ws10[32:364, 128:1634, 128:1594]
    in10_vox = np.zeros(n_nodes10, dtype=np.int64)
    for lz in range(ws10_gt.shape[0]):
        in10_vox += np.bincount(np.asarray(ws10_gt[lz]).ravel(), minlength=n_nodes10)
    in10_full = ro(in10_vox == ns10["node_area"])

    cont10 = np.load(V10_RAG / "contingencies.npz")
    ff, fg, fc = ro(cont10["ful_f"]), ro(cont10["ful_g"]), ro(cont10["ful_c"])
    o10 = ro(np.lexsort((-fc, ff)))
    fo, go, co = ro(ff[o10]), ro(fg[o10]), ro(fc[o10])
    f10 = ro(np.r_[0, np.flatnonzero(fo[1:] != fo[:-1]) + 1])
    maj10 = np.zeros(n_nodes10, dtype=np.uint32); maj10[fo[f10]] = go[f10]; maj10 = ro(maj10)
    top10 = np.zeros(n_nodes10, dtype=np.int64); top10[fo[f10]] = co[f10]; top10 = ro(top10)
    tot10 = ro(np.bincount(ff, weights=fc, minlength=n_nodes10))
    fg10 = ro((tot10 / np.maximum(ns10["node_area"], 1)).astype(np.float32))

    gt0_v10 = analyze_gt0_composition(in10_full, fg10, ns10)
    print("  vol10 GT=0 composition:", json.dumps(gt0_v10, indent=2), flush=True)

    block_conts10 = {}
    oracle10 = {}
    o_lbl10 = np.arange(1_000_000, 1_000_000 + n_nodes10, dtype=np.uint64)
    o_lbl10[fo[f10]] = go[f10]
    o_lbl10 = ro(o_lbl10)
    for bname, (z0, z1), (y0, y1), (x0, x1) in VOL10_BLOCKS:
        bc = build_contingency(ws10_gt[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128],
                               gt10[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128])
        block_conts10[bname] = bc
        oracle10[bname] = eval_cont(*bc, o_lbl10)

    n10_neu = ro(in10_full & (maj10 > 0) & ((top10 / np.maximum(tot10, 1)) >= 0.80) & (fg10 >= 0.50))
    n10_mem = ro(in10_full & (fg10 < 0.10))
    n10_mem_lb = ro(n10_mem & (ns10["node_b_mean"] < 0.50))
    e10_is_neu = ro(n10_neu[u10] & n10_neu[v10])
    e10_y_cut = ro((maj10[u10] != maj10[v10]).astype(np.uint8))
    e10_mem_all = ro((n10_mem[u10] & (n10_neu[v10] | n10_mem[v10])) | (n10_mem[v10] & n10_neu[u10]))
    e10_mem_lowb = ro((n10_mem_lb[u10] & (n10_neu[v10] | n10_mem[v10])) | (n10_mem_lb[v10] & n10_neu[u10]))

    attr_v10 = run_attribution_on_volume(
        "vol10_OOF", uv10, af10, iz10, ns10, p10_hgb, block_conts10,
        e10_is_neu, e10_y_cut, e10_mem_all, e10_mem_lowb, oracle10,
    )

    # Skip-Z ceiling on vol11 M7
    skip_z_v11 = audit_skip_z_ceiling_vol11(ws11, attr_v11["solvers"]["M7_P0_WaterzMean"]["base_labels"], block_conts11)

    print("\n[4/4] Object-size stratification of remaining M7 VI on vol11 & vol10...", flush=True)
    size_bins_v11 = [
        ("tiny (<5k vox)", 0, 5_000),
        ("small (5k-25k)", 5_000, 25_000),
        ("medium (25k-100k)", 25_000, 100_000),
        ("large (100k-500k)", 100_000, 500_000),
        ("very_large (>=500k)", 500_000, 10**12),
    ]
    size_strat_v11 = eval_size_stratified(block_conts11, attr_v11["solvers"]["M7_P0_WaterzMean"]["base_labels"], size_bins_v11)
    size_strat_v10 = eval_size_stratified(block_conts10, attr_v10["solvers"]["M7_P0_WaterzMean"]["base_labels"], size_bins_v11)
    print("  vol11 M7 size stratification:", json.dumps(size_strat_v11, indent=2), flush=True)
    print("  vol10 M7 size stratification:", json.dumps(size_strat_v10, indent=2), flush=True)

    # Strip numpy arrays before JSON dump
    for d in (attr_v11, attr_v10):
        for s in d["solvers"].values():
            s.pop("base_labels", None)

    payload = {
        "vol11_attribution": attr_v11,
        "vol10_oof_attribution": attr_v10,
        "vol11_skip_z2_ceiling_M7": skip_z_v11,
        "vol11_M7_size_stratification": size_strat_v11,
        "vol10_M7_size_stratification": size_strat_v10,
        "vol11_gt0_composition": gt0_v11,
        "vol10_gt0_composition": gt0_v10,
        "wall_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "part2_error_attribution_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[done] Part 2 saved in {payload['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
