#!/usr/bin/env python3
"""Steps 2-4: 3D Trajectory-Lifted Quotient Multicut (TLQM)
- Trains & selects ALL TLQM classifiers and hyperparameters STRICTLY on vol10 2-fold spatial CV (B1-B8 OOF).
- Runs 5-way component & solver ablation of TLQM (Naive Overlap -> +EndCap/KalmanTraj -> +Gap/Cyto -> GreedyUF -> QuotientMC).
- Tests TLQM both as a zero-change plug-in on ALL THREE strongest Stage-1 baselines:
    1) WZ_HGB12 (0.4593 on vol11)
    2) MC_RF12_RAMA (0.4544 on vol11, Beier/elf standard strong baseline)
    3) MC_D2_DualAff25_RAMA (0.4525 on vol11, decoupled aff+bound)
  AND as a co-tuned 2-stage pipeline (Conservative Stage-1 + TLQM, selected strictly on vol10 2-fold OOF!).
- Evaluates frozen models once on vol11 (B1-B8) with paired 10k bootstrap 95% CIs, exact permutation p-values,
  full wall-clock stage timings, and saves comparison slices for visual inspection.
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
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
import p0_features as pf  # noqa: E402
import rama_py  # noqa: E402
import tlqm_pipeline as tlqm  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
V10_RAG = ROOT / "shared_rag"
V11_RAG = ROOT / "vol11_shared_rag"
P1_DIR = ROOT / "diag_part1_fair_baselines"
S1_DIR = ROOT / "step1_decouple_aff_bound"
VOL11_GT_DIR = ROOT / "vol11_gt"
VOL11_RAW = Path("/mnt/sda/yaqi/40_gt/wk_dataset/raw/vol11.tif")
OUT_DIR = ROOT / "tlqm_v2_results"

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
        "mean_vi": float(np.mean([m["vi_total"] for m in bm.values()])),
        "std_vi": float(np.std([m["vi_total"] for m in bm.values()], ddof=1)),
        "mean_split": float(np.mean([m["vi_split"] for m in bm.values()])),
        "mean_merge": float(np.mean([m["vi_merge"] for m in bm.values()])),
        "mean_arand": float(np.mean([m["arand"] for m in bm.values()])),
        "mean_cremi": float(np.mean([m["cremi"] for m in bm.values()])),
        "blocks": bm,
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


def rama_qkl(uv: np.ndarray, costs_f64: np.ndarray) -> tuple[np.ndarray, float]:
    t0 = time.time()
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
    return ro(lbl), time.time() - t0


def waterz_mean(graph, probs: np.ndarray, thr: float, edge_sizes: np.ndarray) -> tuple[np.ndarray, float]:
    res = gasp.run_GASP(graph, thr - probs, linkage_criteria="mean", edge_sizes=edge_sizes)
    return ro(np.asarray(res[0], dtype=np.uint64)), float(res[1])


def solve_greedy_union_find(n_seg: int, dense_seg: np.ndarray, u_lo: np.ndarray, u_hi: np.ndarray, pm: np.ndarray, tau: float) -> np.ndarray:
    keep = ro(pm > tau)
    if not np.any(keep):
        return ro(dense_seg.astype(np.uint64))
    g_uf = bic.graph.UndirectedGraph.from_edges(n_seg, np.column_stack([u_lo[keep], u_hi[keep]]).astype(np.uint64))
    cc = ro(np.asarray(bic.graph.connected_components(g_uf), dtype=np.uint64))
    return ro(cc[dense_seg])


def paired_stats(vals_a: np.ndarray, vals_ref: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_ref, dtype=np.float64)
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    signs = np.array([[(1 if (m >> i) & 1 else -1) for i in range(n)] for m in range(1 << n)], dtype=np.float64)
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_exact = float(np.mean(np.abs(perm_means) >= abs(obs) - 1e-12))
    return {
        "mean_delta": obs,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "blocks_improved": int(np.sum(diff < 0.0)),
        "total_blocks": int(n),
        "exact_perm_p": p_exact,
        "per_block_delta": [round(float(d), 5) for d in diff],
    }


def make_tlqm_clf() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=250,
        max_depth=6,
        learning_rate=0.05,
        min_samples_leaf=30,
        l2_regularization=2.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
    )


def build_vol10_seg_gt_labels(
    dense_seg10: np.ndarray,
    ful_c: tuple[np.ndarray, np.ndarray, np.ndarray],
    in10_node_vox: np.ndarray,
    seg_vox10: np.ndarray,
    seg_b_mean10: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute exact GT majority, purity, and valid training masks for Stage-1 3D segments on vol10."""
    n_seg = len(seg_vox10)
    ff, fg, fc = ful_c
    sf = ro(dense_seg10[ff].astype(np.int64))
    u_gt, inv_g = np.unique(fg, return_inverse=True)
    inv_g = ro(inv_g)
    ng = len(u_gt)
    keys = ro(sf * np.int64(ng) + inv_g.astype(np.int64))
    order = ro(np.argsort(keys, kind="mergesort"))
    ks, cs = ro(keys[order]), ro(fc[order])
    starts = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
    uk = ro(ks[starts])
    uc = ro(np.add.reduceat(cs, starts))
    seg_id = ro((uk // np.int64(ng)).astype(np.int32))
    gt_id = ro(u_gt[(uk % np.int64(ng)).astype(np.int64)])

    o2 = ro(np.lexsort((-uc, seg_id)))
    so2, go2, co2 = ro(seg_id[o2]), ro(gt_id[o2]), ro(uc[o2])
    first = ro(np.r_[0, np.flatnonzero(so2[1:] != so2[:-1]) + 1])
    seg_maj = np.zeros(n_seg, dtype=np.uint32); seg_maj[so2[first]] = go2[first]; seg_maj = ro(seg_maj)
    seg_top = np.zeros(n_seg, dtype=np.int64); seg_top[so2[first]] = co2[first]; seg_top = ro(seg_top)
    seg_tot = ro(np.bincount(seg_id, weights=uc, minlength=n_seg))
    seg_in_gt = ro(np.bincount(dense_seg10, weights=in10_node_vox, minlength=n_seg))

    pur = ro(seg_top / np.maximum(seg_tot, 1.0))
    fg_frac = ro(seg_tot / np.maximum(seg_in_gt, 1.0))
    mostly_in_gt = ro(seg_in_gt >= 0.50 * seg_vox10)

    valid_neu = ro(mostly_in_gt & (seg_maj > 0) & (pur >= 0.80) & (fg_frac >= 0.20))
    dark_mem = ro(mostly_in_gt & (fg_frac < 0.05) & (seg_b_mean10 < 0.55))
    return {
        "seg_maj": seg_maj,
        "seg_pur": pur,
        "valid_neu": valid_neu,
        "dark_mem": dark_mem,
    }


def prepare_tlqm_pack(
    watershed: np.ndarray,
    uv_ids: np.ndarray,
    is_z_edge: np.ndarray,
    slice_of_node: np.ndarray,
    node_stats: dict,
    node_geom: dict,
    rest_aff: np.ndarray,
    pure_aff: np.ndarray,
    base_probs: np.ndarray,
    base_node_lbl: np.ndarray,
) -> dict[str, object]:
    t0 = time.time()
    dense_seg = dense_relabel(base_node_lbl)
    n_seg = int(dense_seg.max()) + 1
    traj = tlqm.build_segment_trajectory_state(dense_seg, slice_of_node, node_stats, node_geom, watershed.shape[0])
    q1hop = tlqm.build_quotient_1hop_stats(
        uv_ids, is_z_edge, dense_seg, base_probs, rest_aff, pure_aff,
        traj["seg_zbits"], traj["seg_zspan"], traj["seg_b_mean"], n_seg,
    )
    cands = tlqm.extract_tlqm_candidates_and_features(watershed, dense_seg, node_stats, traj, q1hop)
    return {
        "dense_seg": dense_seg,
        "n_seg": n_seg,
        "traj": traj,
        "q1hop": q1hop,
        "cands": cands,
        "prep_s": round(time.time() - t0, 3),
    }


def train_cv_and_select_tlqm(
    pack10: dict,
    seg_gt10: dict,
    v10_blocks: dict,
    col_idx: list[int] | None = None,
    solver_mode: str = "quotient_mc",
) -> dict:
    """Strict 2-fold spatial CV on vol10 candidates (z<198 vs z>=198) + OOF hyperparameter selection."""
    cands = pack10["cands"]
    X_full = cands["X"] if col_idx is None else ro(cands["X"][:, col_idx].copy())
    u_lo, u_hi = cands["u_lo"], cands["u_hi"]
    za, zb = cands["za"], cands["zb"]
    n_cand = len(u_lo)

    vn = seg_gt10["valid_neu"]
    dm = seg_gt10["dark_mem"]
    maj = seg_gt10["seg_maj"]
    vox = pack10["traj"]["seg_vox"]

    both_neu = ro(vn[u_lo] & vn[u_hi])
    neu_mem = ro((vn[u_lo] & dm[u_hi]) | (dm[u_lo] & vn[u_hi]))
    valid_pair = ro(both_neu | neu_mem)
    y_merge = ro(np.where(both_neu, (maj[u_lo] == maj[u_hi]).astype(np.uint8), np.uint8(0)))
    # Volumetric impact sample weight: sqrt(min(vol_a, vol_b)) capped at sqrt(250k)
    sw = ro(np.sqrt(np.minimum(np.minimum(vox[u_lo], vox[u_hi]), 250_000.0)).astype(np.float64))

    f0 = ro(zb < 198)
    f1 = ro(za >= 198)
    m0 = ro(valid_pair & f0)
    m1 = ro(valid_pair & f1)

    # Blend unweighted calibrated HGBDT + volume-weighted HGBDT (0.5 / 0.5)
    c0_u = make_tlqm_clf().fit(X_full[m0], y_merge[m0])
    c0_w = make_tlqm_clf().fit(X_full[m0], y_merge[m0], sample_weight=sw[m0])
    p0 = 0.5 * (c0_u.predict_proba(X_full)[:, 1] + c0_w.predict_proba(X_full)[:, 1])

    c1_u = make_tlqm_clf().fit(X_full[m1], y_merge[m1])
    c1_w = make_tlqm_clf().fit(X_full[m1], y_merge[m1], sample_weight=sw[m1])
    p1 = 0.5 * (c1_u.predict_proba(X_full)[:, 1] + c1_w.predict_proba(X_full)[:, 1])

    oof_pm = 0.5 * (p0 + p1)
    oof_pm[f1] = p0[f1]
    oof_pm[f0] = p1[f0]
    oof_pm = ro(oof_pm)

    ev_both = ro(valid_pair & ro(f0 | f1))
    cand_metrics = pf.binary_edge_metrics(y_merge[ev_both], oof_pm[ev_both])

    # Select solver hyperparameters strictly on vol10 OOF mean-block VI!
    best = None
    if solver_mode == "greedy_uf":
        for tau in [0.35, 0.45, 0.55, 0.65, 0.72, 0.80, 0.88]:
            nl = solve_greedy_union_find(pack10["n_seg"], pack10["dense_seg"], u_lo, u_hi, oof_pm, tau)
            ev = eval_blocks(v10_blocks, nl)
            if best is None or ev["mean_vi"] < best["vol10_oof_vi"]:
                best = {"solver": "greedy_uf", "tau": tau, "vol10_oof_vi": ev["mean_vi"], "vol10_split": ev["mean_split"], "vol10_merge": ev["mean_merge"]}
    else:
        for xy_rep in [0.3, 1.0, 2.5]:
            for m_topk in [0, 1, 2]:
                for tau in [0.25, 0.32, 0.38, 0.45, 0.52, 0.60, 0.68, 0.76, 0.84]:
                    nl = tlqm.solve_tlqm_quotient_multicut(
                        pack10["n_seg"], pack10["dense_seg"], pack10["q1hop"],
                        u_lo, u_hi, oof_pm, tau_merge=tau, lift_weight=1.0,
                        xy_rep_scale=xy_rep, mutual_topk=m_topk,
                    )
                    ev = eval_blocks(v10_blocks, nl)
                    if best is None or ev["mean_vi"] < best["vol10_oof_vi"]:
                        best = {
                            "solver": "quotient_mc",
                            "tau": tau,
                            "xy_rep_scale": xy_rep,
                            "mutual_topk": m_topk,
                            "vol10_oof_vi": ev["mean_vi"],
                            "vol10_split": ev["mean_split"],
                            "vol10_merge": ev["mean_merge"],
                        }

    # Fit final frozen blended classifiers on all valid vol10 candidate pairs
    t_fit = time.time()
    cf_u = make_tlqm_clf().fit(X_full[valid_pair], y_merge[valid_pair])
    cf_w = make_tlqm_clf().fit(X_full[valid_pair], y_merge[valid_pair], sample_weight=sw[valid_pair])
    fit_s = time.time() - t_fit
    return {
        "clf_final": (cf_u, cf_w),
        "col_idx": col_idx,
        "oof_cand_metrics": {k: round(v, 5) for k, v in cand_metrics.items()},
        "n_valid_cands": int(valid_pair.sum()),
        "pos_merge_rate": round(float(y_merge[valid_pair].mean()), 4),
        "best_cfg": best,
        "fit_s": round(fit_s, 3),
    }


def apply_frozen_tlqm_on_vol11(pack11: dict, trained: dict, v11_blocks: dict) -> dict:
    cands11 = pack11["cands"]
    col_idx = trained["col_idx"]
    X11 = cands11["X"] if col_idx is None else ro(cands11["X"][:, col_idx].copy())
    t_p = time.time()
    cf_u, cf_w = trained["clf_final"]
    pm11 = ro(0.5 * (cf_u.predict_proba(X11)[:, 1] + cf_w.predict_proba(X11)[:, 1]))
    pred_s = time.time() - t_p

    cfg = trained["best_cfg"]
    t_s = time.time()
    if cfg["solver"] == "greedy_uf":
        nl11 = solve_greedy_union_find(pack11["n_seg"], pack11["dense_seg"], cands11["u_lo"], cands11["u_hi"], pm11, cfg["tau"])
    else:
        nl11 = tlqm.solve_tlqm_quotient_multicut(
            pack11["n_seg"], pack11["dense_seg"], pack11["q1hop"],
            cands11["u_lo"], cands11["u_hi"], pm11,
            tau_merge=cfg["tau"], lift_weight=1.0,
            xy_rep_scale=cfg["xy_rep_scale"], mutual_topk=cfg["mutual_topk"],
        )
    solve_s = time.time() - t_s
    ev11 = eval_blocks(v11_blocks, nl11)
    return {
        "eval": ev11,
        "labels": nl11,
        "pm11": pm11,
        "n_cands_vol11": int(len(pm11)),
        "n_stage1_segs": int(pack11["n_seg"]),
        "n_final_segs": int(len(np.unique(nl11))),
        "tlqm_prep_s": pack11["prep_s"],
        "tlqm_pred_s": round(pred_s, 3),
        "tlqm_solve_s": round(solve_s, 3),
        "tlqm_total_s": round(pack11["prep_s"] + pred_s + solve_s, 3),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    print("[1/5] Loading vol10 & vol11 RAGs and computing/caching 2D fragment geometry...", flush=True)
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

    ws11 = np.load(V11_RAG / "watershed.npy", mmap_mode="r")
    uv11 = ro(np.load(V11_RAG / "uv_ids.npy"))
    iz11 = ro(np.load(V11_RAG / "is_z_edge.npy"))
    sl11 = ro(np.load(V11_RAG / "slice_of_node.npy"))
    rest11 = ro(np.load(V11_RAG / "aff_feats.npy"))
    pure11 = ro(np.load(V11_RAG / "pure_aff_feats.npy"))
    ns11_npz = np.load(V11_RAG / "node_stats.npz")
    ns11 = {k: ro(ns11_npz[k]) for k in ns11_npz.files}
    geom11 = tlqm.compute_or_load_node_2d_geom(V11_RAG, ws11, len(sl11))

    # Block contingencies for vol10 & vol11
    ws10_gt = ws10[32:364, 128:1634, 128:1594]
    v10_blocks = {
        b: build_contingency(ws10_gt[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128],
                             gt10[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128])
        for b, (z0, z1), (y0, y1), (x0, x1) in VOL10_BLOCKS
    }
    in10_vox = np.zeros(len(sl10), dtype=np.int64)
    for lz in range(ws10_gt.shape[0]):
        in10_vox += np.bincount(np.asarray(ws10_gt[lz]).ravel(), minlength=len(sl10))
    in10_vox = ro(in10_vox)
    cont10 = np.load(V10_RAG / "contingencies.npz")
    ful_c10 = (ro(cont10["ful_f"]), ro(cont10["ful_g"]), ro(cont10["ful_c"]))

    v11_blocks = {}
    for bname, (z0, z1), (y0, y1), (x0, x1) in VOL11_BLOCKS:
        gt_c = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint32)
        with tifffile.TiffFile(VOL11_GT_DIR / f"vol11_{bname}_1120.tif") as tf:
            for i, gz in enumerate(range(z0, z1)):
                gt_c[i] = tf.pages[gz].asarray()[y0:y1, x0:x1]
        v11_blocks[bname] = build_contingency(ws11[z0:z1, y0:y1, x0:x1], gt_c)

    g10 = bic.graph.UndirectedGraph.from_edges(len(sl10), uv10)
    g11 = bic.graph.UndirectedGraph.from_edges(len(sl11), uv11)
    cnt10 = ro(rest10[:, 11].astype(np.float64)); phys10 = ro(np.where(iz10, cnt10, cnt10 * 5.0))
    cnt11 = ro(rest11[:, 11].astype(np.float64)); phys11 = ro(np.where(iz11, cnt11, cnt11 * 5.0))

    p10_p1 = np.load(P1_DIR / "vol10_oof_probs.npz")
    p11_p1 = np.load(P1_DIR / "vol11_predicted_probs.npz")
    p10_s1 = np.load(S1_DIR / "step1_vol10_oof_probs.npz")
    p11_s1 = np.load(S1_DIR / "step1_vol11_probs.npz")

    print("\n[2/5] Running 5-way TLQM Feature & Solver Ablation on Base1 (WZ_HGB12, frozen thr=0.35)...", flush=True)
    p10_hgb = ro(p10_p1["hgb"]); p11_hgb = ro(p11_p1["hgb"])
    nl10_b1, _ = waterz_mean(g10, p10_hgb, 0.35, phys10)
    nl11_b1, s1_wz_t = waterz_mean(g11, p11_hgb, 0.35, phys11)
    ev10_b1 = eval_blocks(v10_blocks, nl10_b1)
    ev11_b1 = eval_blocks(v11_blocks, nl11_b1)

    pack10_b1 = prepare_tlqm_pack(ws10, uv10, iz10, sl10, ns10, geom10, rest10, pure10, p10_hgb, nl10_b1)
    pack11_b1 = prepare_tlqm_pack(ws11, uv11, iz11, sl11, ns11, geom11, rest11, pure11, p11_hgb, nl11_b1)
    seg_gt10_b1 = build_vol10_seg_gt_labels(pack10_b1["dense_seg"], ful_c10, in10_vox, pack10_b1["traj"]["seg_vox"], pack10_b1["traj"]["seg_b_mean"])

    ablation_specs = [
        ("A1_Naive_Overlap4", [0, 6, 18, 19], "quotient_mc"),
        ("A2_EndCap_DualTraj28", list(range(0, 28)), "quotient_mc"),
        ("A3_Plus_GapBridge37", list(range(0, 37)), "quotient_mc"),
        ("A4_Full48_GreedyUF", None, "greedy_uf"),
        ("A5_Full48_QuotientMC", None, "quotient_mc"),
    ]
    ablation_out = {
        "A0_Stage1_WZ_HGB12": {
            "vol10_oof_vi": round(ev10_b1["mean_vi"], 4),
            "vol11_vi": round(ev11_b1["mean_vi"], 4),
            "vol11_split": round(ev11_b1["mean_split"], 4),
            "vol11_merge": round(ev11_b1["mean_merge"], 4),
            "vol11_arand": round(ev11_b1["mean_arand"], 4),
        }
    }
    trained_b1_full = None
    res11_b1_full = None
    for aname, cols, smode in ablation_specs:
        tr = train_cv_and_select_tlqm(pack10_b1, seg_gt10_b1, v10_blocks, col_idx=cols, solver_mode=smode)
        r11 = apply_frozen_tlqm_on_vol11(pack11_b1, tr, v11_blocks)
        e11 = r11["eval"]
        ablation_out[aname] = {
            "oof_cand_auc": tr["oof_cand_metrics"]["auc"],
            "oof_cand_ap": tr["oof_cand_metrics"]["ap"],
            "frozen_cfg": tr["best_cfg"],
            "vol10_oof_vi": round(tr["best_cfg"]["vol10_oof_vi"], 4),
            "vol11_vi": round(e11["mean_vi"], 4),
            "vol11_split": round(e11["mean_split"], 4),
            "vol11_merge": round(e11["mean_merge"], 4),
            "vol11_arand": round(e11["mean_arand"], 4),
            "vol11_cremi": round(e11["mean_cremi"], 4),
            "tlqm_total_s": r11["tlqm_total_s"],
        }
        print(
            f"  [{aname:24s}] cand_AUC={tr['oof_cand_metrics']['auc']:.4f} AP={tr['oof_cand_metrics']['ap']:.4f} | "
            f"vol10 OOF: {ev10_b1['mean_vi']:.4f}->{tr['best_cfg']['vol10_oof_vi']:.4f} | "
            f"vol11 FROZEN: {ev11_b1['mean_vi']:.4f}->{e11['mean_vi']:.4f} (S={e11['mean_split']:.3f}/M={e11['mean_merge']:.3f}, ARE={e11['mean_arand']:.4f}) [{r11['tlqm_total_s']:.2f}s]",
            flush=True,
        )
        if aname == "A5_Full48_QuotientMC":
            trained_b1_full = tr
            res11_b1_full = r11

    print("\n[3/5] Evaluating Plug-in TLQM across Base2 (MC_RF12_RAMA=0.4544) & Base3 (MC_D2_DualAff25_RAMA=0.4525)...", flush=True)
    # Base 2: MC_RF12_RAMA (contact, e=0.5, b=0.65)
    p10_rf = ro(p10_p1["rf"]); p11_rf = ro(p11_p1["rf"])
    nl10_b2, _ = rama_qkl(uv10, prob_to_cost(p10_rf, 0.65, cnt10, 0.5))
    nl11_b2, s1_rf_t = rama_qkl(uv11, prob_to_cost(p11_rf, 0.65, cnt11, 0.5))
    ev10_b2 = eval_blocks(v10_blocks, nl10_b2)
    ev11_b2 = eval_blocks(v11_blocks, nl11_b2)
    pack10_b2 = prepare_tlqm_pack(ws10, uv10, iz10, sl10, ns10, geom10, rest10, pure10, p10_rf, nl10_b2)
    pack11_b2 = prepare_tlqm_pack(ws11, uv11, iz11, sl11, ns11, geom11, rest11, pure11, p11_rf, nl11_b2)
    seg_gt10_b2 = build_vol10_seg_gt_labels(pack10_b2["dense_seg"], ful_c10, in10_vox, pack10_b2["traj"]["seg_vox"], pack10_b2["traj"]["seg_b_mean"])
    tr_b2 = train_cv_and_select_tlqm(pack10_b2, seg_gt10_b2, v10_blocks)
    res11_b2 = apply_frozen_tlqm_on_vol11(pack11_b2, tr_b2, v11_blocks)
    print(
        f"  [Base2 MC_RF12_RAMA + TLQM] vol10 OOF: {ev10_b2['mean_vi']:.4f}->{tr_b2['best_cfg']['vol10_oof_vi']:.4f} | "
        f"vol11 FROZEN: {ev11_b2['mean_vi']:.4f}->{res11_b2['eval']['mean_vi']:.4f} "
        f"(S={res11_b2['eval']['mean_split']:.3f}/M={res11_b2['eval']['mean_merge']:.3f}, ARE={res11_b2['eval']['mean_arand']:.4f})",
        flush=True,
    )

    # Base 3: MC_D2_DualAff25_RAMA (from Step 1!)
    s1_json = json.loads((S1_DIR / "step1_decouple_results.json").read_text())["results"]["D2_DualAff25_fg50"]["mc_cfg"]
    p10_d2 = ro(p10_s1["D2_DualAff25_fg50"]); p11_d2 = ro(p11_s1["D2_DualAff25_fg50"])
    w10_d2 = phys10 if s1_json["weight"] == "phys_area" else cnt10
    w11_d2 = phys11 if s1_json["weight"] == "phys_area" else cnt11
    nl10_b3, _ = rama_qkl(uv10, prob_to_cost(p10_d2, s1_json["beta"], w10_d2, s1_json["exp"]))
    nl11_b3, s1_d2_t = rama_qkl(uv11, prob_to_cost(p11_d2, s1_json["beta"], w11_d2, s1_json["exp"]))
    ev10_b3 = eval_blocks(v10_blocks, nl10_b3)
    ev11_b3 = eval_blocks(v11_blocks, nl11_b3)
    pack10_b3 = prepare_tlqm_pack(ws10, uv10, iz10, sl10, ns10, geom10, rest10, pure10, p10_d2, nl10_b3)
    pack11_b3 = prepare_tlqm_pack(ws11, uv11, iz11, sl11, ns11, geom11, rest11, pure11, p11_d2, nl11_b3)
    seg_gt10_b3 = build_vol10_seg_gt_labels(pack10_b3["dense_seg"], ful_c10, in10_vox, pack10_b3["traj"]["seg_vox"], pack10_b3["traj"]["seg_b_mean"])
    tr_b3 = train_cv_and_select_tlqm(pack10_b3, seg_gt10_b3, v10_blocks)
    res11_b3 = apply_frozen_tlqm_on_vol11(pack11_b3, tr_b3, v11_blocks)
    print(
        f"  [Base3 MC_D2_RAMA   + TLQM] vol10 OOF: {ev10_b3['mean_vi']:.4f}->{tr_b3['best_cfg']['vol10_oof_vi']:.4f} | "
        f"vol11 FROZEN: {ev11_b3['mean_vi']:.4f}->{res11_b3['eval']['mean_vi']:.4f} "
        f"(S={res11_b3['eval']['mean_split']:.3f}/M={res11_b3['eval']['mean_merge']:.3f}, ARE={res11_b3['eval']['mean_arand']:.4f})",
        flush=True,
    )

    print("\n[4/5] Testing Co-Tuned Conservative Stage-1 + TLQM (selected STRICTLY on vol10 2-fold OOF!)...", flush=True)
    # Test conservative Stage-1 thresholds on WZ_HGB12 (thr in {0.22, 0.26, 0.30, 0.35}) and MC_RF12_RAMA (beta in {0.65, 0.72, 0.78})
    cotuned_wz_best = None
    for thr_s1 in [0.30, 0.35, 0.40]:
        nl10_c, _ = waterz_mean(g10, p10_hgb, thr_s1, phys10)
        pk10_c = prepare_tlqm_pack(ws10, uv10, iz10, sl10, ns10, geom10, rest10, pure10, p10_hgb, nl10_c)
        sg10_c = build_vol10_seg_gt_labels(pk10_c["dense_seg"], ful_c10, in10_vox, pk10_c["traj"]["seg_vox"], pk10_c["traj"]["seg_b_mean"])
        tr_c = train_cv_and_select_tlqm(pk10_c, sg10_c, v10_blocks)
        print(f"    [vol10 OOF grid WZ thr={thr_s1:.2f}] -> OOF VI={tr_c['best_cfg']['vol10_oof_vi']:.4f} (S={tr_c['best_cfg']['vol10_split']:.3f}/M={tr_c['best_cfg']['vol10_merge']:.3f})", flush=True)
        if cotuned_wz_best is None or tr_c["best_cfg"]["vol10_oof_vi"] < cotuned_wz_best[0]:
            cotuned_wz_best = (tr_c["best_cfg"]["vol10_oof_vi"], thr_s1, tr_c)

    _, sel_thr_wz, sel_tr_wz = cotuned_wz_best
    nl11_cwz, t_cwz_s1 = waterz_mean(g11, p11_hgb, sel_thr_wz, phys11)
    pk11_cwz = prepare_tlqm_pack(ws11, uv11, iz11, sl11, ns11, geom11, rest11, pure11, p11_hgb, nl11_cwz)
    res11_cwz = apply_frozen_tlqm_on_vol11(pk11_cwz, sel_tr_wz, v11_blocks)
    print(
        f"  >>> CoTuned WZ(thr={sel_thr_wz:.2f})+TLQM on vol11 FROZEN: VI={res11_cwz['eval']['mean_vi']:.4f} "
        f"(S={res11_cwz['eval']['mean_split']:.3f}/M={res11_cwz['eval']['mean_merge']:.3f}, ARE={res11_cwz['eval']['mean_arand']:.4f})",
        flush=True,
    )

    cotuned_mc_best = None
    for beta_s1 in [0.60, 0.65, 0.70]:
        nl10_m, _ = rama_qkl(uv10, prob_to_cost(p10_rf, beta_s1, cnt10, 0.5))
        pk10_m = prepare_tlqm_pack(ws10, uv10, iz10, sl10, ns10, geom10, rest10, pure10, p10_rf, nl10_m)
        sg10_m = build_vol10_seg_gt_labels(pk10_m["dense_seg"], ful_c10, in10_vox, pk10_m["traj"]["seg_vox"], pk10_m["traj"]["seg_b_mean"])
        tr_m = train_cv_and_select_tlqm(pk10_m, sg10_m, v10_blocks)
        print(f"    [vol10 OOF grid MC_RF beta={beta_s1:.2f}] -> OOF VI={tr_m['best_cfg']['vol10_oof_vi']:.4f} (S={tr_m['best_cfg']['vol10_split']:.3f}/M={tr_m['best_cfg']['vol10_merge']:.3f})", flush=True)
        if cotuned_mc_best is None or tr_m["best_cfg"]["vol10_oof_vi"] < cotuned_mc_best[0]:
            cotuned_mc_best = (tr_m["best_cfg"]["vol10_oof_vi"], beta_s1, tr_m)

    _, sel_beta_mc, sel_tr_mc = cotuned_mc_best
    nl11_cmc, t_cmc_s1 = rama_qkl(uv11, prob_to_cost(p11_rf, sel_beta_mc, cnt11, 0.5))
    pk11_cmc = prepare_tlqm_pack(ws11, uv11, iz11, sl11, ns11, geom11, rest11, pure11, p11_rf, nl11_cmc)
    res11_cmc = apply_frozen_tlqm_on_vol11(pk11_cmc, sel_tr_mc, v11_blocks)
    print(
        f"  >>> CoTuned MC_RF(beta={sel_beta_mc:.2f})+TLQM on vol11 FROZEN: VI={res11_cmc['eval']['mean_vi']:.4f} "
        f"(S={res11_cmc['eval']['mean_split']:.3f}/M={res11_cmc['eval']['mean_merge']:.3f}, ARE={res11_cmc['eval']['mean_arand']:.4f})",
        flush=True,
    )

    print("\n[5/5] Paired blockwise statistical tests on vol11 (B1-B8) & saving visual slices...", flush=True)
    bnames = [b[0] for b in VOL11_BLOCKS]
    def bv(ev_dict: dict, mkey: str = "vi_total") -> np.ndarray:
        return np.array([ev_dict["blocks"][b][mkey] for b in bnames])

    paired_tests = {}
    test_pairs = [
        ("Base1_WZ_HGB12_TLQM_vs_Stage1", res11_b1_full["eval"], ev11_b1),
        ("Base2_MC_RF12_RAMA_TLQM_vs_Stage1", res11_b2["eval"], ev11_b2),
        ("Base3_MC_D2_RAMA_TLQM_vs_Stage1", res11_b3["eval"], ev11_b3),
        ("CoTuned_WZ_TLQM_vs_Base1_Stage1", res11_cwz["eval"], ev11_b1),
        ("CoTuned_MCRF_TLQM_vs_Base2_Stage1", res11_cmc["eval"], ev11_b2),
        ("CoTuned_WZ_TLQM_vs_Best1Hop_MCRF0.4544", res11_cwz["eval"], ev11_b2),
        ("CoTuned_MCRF_TLQM_vs_Best1Hop_MCRF0.4544", res11_cmc["eval"], ev11_b2),
    ]
    for tname, ea, eb in test_pairs:
        ps_vi = paired_stats(bv(ea, "vi_total"), bv(eb, "vi_total"))
        ps_sp = paired_stats(bv(ea, "vi_split"), bv(eb, "vi_split"))
        ps_mg = paired_stats(bv(ea, "vi_merge"), bv(eb, "vi_merge"))
        ps_ar = paired_stats(bv(ea, "arand"), bv(eb, "arand"))
        paired_tests[tname] = {"vi": ps_vi, "split": ps_sp, "merge": ps_mg, "arand": ps_ar}
        print(
            f"  {tname:42s}: ΔVI={ps_vi['mean_delta']:+.4f} CI=[{ps_vi['ci95_lo']:+.4f},{ps_vi['ci95_hi']:+.4f}] "
            f"({ps_vi['blocks_improved']}/8, p={ps_vi['exact_perm_p']:.4f}) | "
            f"ΔS={ps_sp['mean_delta']:+.4f} ΔM={ps_mg['mean_delta']:+.4f} | ΔARE={ps_ar['mean_delta']:+.4f} ({ps_ar['blocks_improved']}/8, p={ps_ar['exact_perm_p']:.4f})",
            flush=True,
        )

    # Save visual slices (both XY mid-slices AND XZ longitudinal cross-sections showing Z-shaft continuity!!)
    sl_pack = {}
    for bname, gz, (y0, y1), (x0, x1) in [("B2", 96, (64, 576), (552, 1064)), ("B6", 220, (64, 576), (552, 1064))]:
        with tifffile.TiffFile(VOL11_GT_DIR / f"vol11_{bname}_1120.tif") as tf:
            sl_pack[f"gt_xy_{bname}"] = tf.pages[gz].asarray()[y0:y1, x0:x1]
        with tifffile.TiffFile(VOL11_RAW) as tf:
            sl_pack[f"raw_xy_{bname}"] = tf.pages[gz].asarray()[y0:y1, x0:x1]
        w_xy = ws11[gz, y0:y1, x0:x1]
        sl_pack[f"b1_s1_xy_{bname}"] = nl11_b1[w_xy].astype(np.uint32)
        sl_pack[f"b1_tlqm_xy_{bname}"] = res11_b1_full["labels"][w_xy].astype(np.uint32)
        sl_pack[f"b2_s1_xy_{bname}"] = nl11_b2[w_xy].astype(np.uint32)
        sl_pack[f"cmc_tlqm_xy_{bname}"] = res11_cmc["labels"][w_xy].astype(np.uint32)

    # Also save XZ cross-section through B1 & B6 (128 Z x 512 X at mid-Y) to directly visualize broken Z-shafts reconnected!
    for bname, (z0, z1), ym, (x0, x1) in [("B1", (32, 160), 320, (64, 576)), ("B6", (156, 284), 320, (552, 1064))]:
        gt_xz = np.empty((z1 - z0, x1 - x0), dtype=np.uint32)
        raw_xz = np.empty((z1 - z0, x1 - x0), dtype=np.uint8)
        with tifffile.TiffFile(VOL11_GT_DIR / f"vol11_{bname}_1120.tif") as tfg, tifffile.TiffFile(VOL11_RAW) as tfr:
            for i, gz in enumerate(range(z0, z1)):
                gt_xz[i] = tfg.pages[gz].asarray()[ym, x0:x1]
                raw_xz[i] = tfr.pages[gz].asarray()[ym, x0:x1]
        w_xz = ws11[z0:z1, ym, x0:x1]
        sl_pack[f"gt_xz_{bname}"] = gt_xz
        sl_pack[f"raw_xz_{bname}"] = raw_xz
        sl_pack[f"b1_s1_xz_{bname}"] = nl11_b1[w_xz].astype(np.uint32)
        sl_pack[f"b1_tlqm_xz_{bname}"] = res11_b1_full["labels"][w_xz].astype(np.uint32)
        sl_pack[f"b2_s1_xz_{bname}"] = nl11_b2[w_xz].astype(np.uint32)
        sl_pack[f"cmc_tlqm_xz_{bname}"] = res11_cmc["labels"][w_xz].astype(np.uint32)

    np.savez_compressed(OUT_DIR / "tlqm_vol11_visual_slices.npz", **sl_pack)

    summary = {
        "ablation_base1_wz_hgb12": ablation_out,
        "methods_vol11": {
            "Base1_WZ_HGB12_Stage1": {"s1_solve_s": round(s1_wz_t, 3), "eval": ev11_b1},
            "Base1_WZ_HGB12_Plus_TLQM": {
                "frozen_cfg": trained_b1_full["best_cfg"],
                "vol10_oof_vi": round(trained_b1_full["best_cfg"]["vol10_oof_vi"], 4),
                "tlqm_prep_s": res11_b1_full["tlqm_prep_s"],
                "tlqm_pred_s": res11_b1_full["tlqm_pred_s"],
                "tlqm_solve_s": res11_b1_full["tlqm_solve_s"],
                "tlqm_total_s": res11_b1_full["tlqm_total_s"],
                "eval": res11_b1_full["eval"],
            },
            "Base2_MC_RF12_RAMA_Stage1": {"s1_solve_s": round(s1_rf_t, 3), "eval": ev11_b2},
            "Base2_MC_RF12_RAMA_Plus_TLQM": {
                "frozen_cfg": tr_b2["best_cfg"],
                "vol10_oof_vi": round(tr_b2["best_cfg"]["vol10_oof_vi"], 4),
                "tlqm_total_s": res11_b2["tlqm_total_s"],
                "eval": res11_b2["eval"],
            },
            "Base3_MC_D2_RAMA_Stage1": {"s1_solve_s": round(s1_d2_t, 3), "eval": ev11_b3},
            "Base3_MC_D2_RAMA_Plus_TLQM": {
                "frozen_cfg": tr_b3["best_cfg"],
                "vol10_oof_vi": round(tr_b3["best_cfg"]["vol10_oof_vi"], 4),
                "tlqm_total_s": res11_b3["tlqm_total_s"],
                "eval": res11_b3["eval"],
            },
            "CoTuned_WZ_Plus_TLQM": {
                "s1_thr": sel_thr_wz,
                "frozen_cfg": sel_tr_wz["best_cfg"],
                "vol10_oof_vi": round(sel_tr_wz["best_cfg"]["vol10_oof_vi"], 4),
                "s1_solve_s": round(t_cwz_s1, 3),
                "tlqm_total_s": res11_cwz["tlqm_total_s"],
                "eval": res11_cwz["eval"],
            },
            "CoTuned_MCRF_Plus_TLQM": {
                "s1_beta": sel_beta_mc,
                "frozen_cfg": sel_tr_mc["best_cfg"],
                "vol10_oof_vi": round(sel_tr_mc["best_cfg"]["vol10_oof_vi"], 4),
                "s1_solve_s": round(t_cmc_s1, 3),
                "tlqm_total_s": res11_cmc["tlqm_total_s"],
                "eval": res11_cmc["eval"],
            },
        },
        "paired_tests_vol11": paired_tests,
        "wall_seconds": round(time.time() - t_all, 2),
    }
    (OUT_DIR / "tlqm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (OUT_DIR / "tlqm_frozen_models.pkl").open("wb") as f:
        pickle.dump({"b1_wz": trained_b1_full, "b2_mcrf": tr_b2, "b3_mcd2": tr_b3, "cwz": sel_tr_wz, "cmcrf": sel_tr_mc}, f)
    print(f"\n[done] TLQM full pipeline completed in {summary['wall_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
