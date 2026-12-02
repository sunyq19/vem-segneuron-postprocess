#!/usr/bin/env python3
"""Step 2 of vol10 B1-B8 postprocessing benchmark:
Strictly run all postprocessing baselines on the shared 3D RAG:
  Group A: Multicut (FRMC default, beta sweep, anisotropic z/xy pop, sqrt/unweighted, median, RAMA vs GAEC+KL)
  Group B: Agglomeration / Waterz / GASP (Avg weighted=Waterz-Mean, Avg unweighted, Median, Sum, Complete, MALA, CC)
  Group C: Mutex Watershed (Superpixel MWS, LogOdds MWS, Semantic MWS)
  Group D: Membrane-fragment bridge ablation (preventing low-bound fragments from bridging cells)

All hyperparameter selection uses ONLY Val (Z:[64, 230)); frozen params are evaluated on Test (Z:[230, 396)),
Full (Z:[64, 396)), and Neurite-Full (Full excluding giant soma >= 20M voxels).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import elf.segmentation.clustering as cl
import elf.segmentation.gasp as gasp
import elf.segmentation.multicut as mc
import elf.segmentation.mutex_watershed as mws
import numpy as np
from skimage.metrics import adapted_rand_error, variation_of_information

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
import rama_py  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
RAG_DIR = ROOT / "shared_rag"
OUT_DIR = ROOT / "results_shared_rag"
LBL_DIR = OUT_DIR / "saved_node_labels"

REL_Z0, REL_Z1 = 32, 364
REL_Y0, REL_Y1 = 128, 1634
REL_X0, REL_X1 = 128, 1594


def ro(a: np.ndarray) -> np.ndarray:
    """Mark array read-only to prevent Python 3.14 + NumPy 2.2.6 temporary elision in-place mutation."""
    a.flags.writeable = False
    return a


def eval_from_contingency(frag_ids: np.ndarray, gt_ids: np.ndarray, counts: np.ndarray, node_labels: np.ndarray) -> dict:
    """Exact bit-identical VOI (bits) and Adapted Rand Error matching skimage(gt, pred, ignore_labels=(0,))."""
    pred_ids = ro(node_labels[frag_ids].astype(np.uint64, copy=True))
    u_pred, inv_p = np.unique(pred_ids, return_inverse=True)
    u_gt, inv_g = np.unique(gt_ids, return_inverse=True)
    n_p = len(u_pred)
    n_g = len(u_gt)
    keys = ro(inv_p.astype(np.uint64) * np.uint64(n_g) + inv_g.astype(np.uint64))
    order = np.argsort(keys)
    keys = ro(keys[order])
    c_sorted = ro(counts[order])
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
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
    sum_ag2 = float(np.sum(a_g * a_g))
    sum_bp2 = float(np.sum(b_p * b_p))
    precision = sum_pij2 / sum_bp2
    recall = sum_pij2 / sum_ag2
    fscore = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    are = 1.0 - fscore
    cremi = float(np.sqrt(max(0.0, are) * max(0.0, vi_total)))
    return {
        "pred_instances": int(n_p),
        "vi_split": vi_split,
        "vi_merge": vi_merge,
        "vi_total": vi_total,
        "arand": are,
        "rand_precision": precision,
        "rand_recall": recall,
        "cremi": cremi,
    }


def run_mws_safe(n_nodes: int, uv_ids: np.ndarray, signed_weights: np.ndarray) -> tuple[np.ndarray, float]:
    """Direct C++ mutex_watershed_clustering avoiding elf.gasp ~mutex_edges Py3.14/NumPy2.2.6 elision bug."""
    t0 = time.time()
    sw = ro(np.asarray(signed_weights, dtype=np.float32))
    att_mask = ro(sw >= 0.0)
    mut_mask = ro(sw < 0.0)
    att_graph = bic.graph.UndirectedGraph.from_edges(n_nodes, uv_ids[att_mask])
    labels = bic.graph.mutex_watershed.mutex_watershed_clustering(
        att_graph,
        sw[att_mask],
        uv_ids[mut_mask],
        (-sw[mut_mask]),
    )
    return np.asarray(labels, dtype=np.uint64), time.time() - t0


def cut_energy_f64(uv: np.ndarray, costs: np.ndarray, node_labels: np.ndarray) -> float:
    cut = node_labels[uv[:, 0]] != node_labels[uv[:, 1]]
    return float(np.sum(costs[cut], dtype=np.float64))


def rama_solve(uv: np.ndarray, costs: np.ndarray, mode: str = "PD+") -> tuple[np.ndarray, float]:
    t0 = time.time()
    opts = rama_py.multicut_solver_options(mode)
    opts.verbose = False
    u = np.ascontiguousarray(uv[:, 0], dtype=np.int32)
    v = np.ascontiguousarray(uv[:, 1], dtype=np.int32)
    c = np.ascontiguousarray(costs, dtype=np.float32)
    labels = np.asarray(rama_py.rama_cuda(u, v, c, opts)[0], dtype=np.uint64)
    return labels, time.time() - t0


def quotient_kl_refine(uv: np.ndarray, costs_f64: np.ndarray, init_labels: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact float64 quotient graph contraction + KernighanLinMulticut (matches sample4-2 terminal KL)."""
    t0 = time.time()
    _, dense = np.unique(init_labels, return_inverse=True)
    n_q = int(dense.max()) + 1
    qu = dense[uv[:, 0]].astype(np.uint64)
    qv = dense[uv[:, 1]].astype(np.uint64)
    mask = qu != qv
    if not np.any(mask):
        return dense.astype(np.uint64), time.time() - t0
    a = np.minimum(qu[mask], qv[mask])
    b = np.maximum(qu[mask], qv[mask])
    keys = ro(a * np.uint64(n_q) + b)
    order = np.argsort(keys)
    keys = ro(keys[order])
    c_ord = ro(costs_f64[mask][order])
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    uk = ro(keys[starts])
    q_costs = ro(np.add.reduceat(c_ord, starts))
    q_uv = np.column_stack((uk // np.uint64(n_q), uk % np.uint64(n_q))).astype(np.uint64)
    q_graph = bic.graph.UndirectedGraph.from_edges(n_q, q_uv)
    q_obj = bic.graph.multicut.MulticutObjective(q_graph, q_costs)
    q_labels = np.asarray(bic.graph.multicut.KernighanLinMulticut().optimize(q_obj), dtype=np.uint64)
    refined = q_labels[dense]
    return refined, time.time() - t0


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LBL_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    print("[load] Loading cached RAG, features, and contingencies...", flush=True)
    uv_ids = ro(np.load(RAG_DIR / "uv_ids.npy"))
    aff_feats = ro(np.load(RAG_DIR / "aff_feats.npy"))
    bnd_feats = ro(np.load(RAG_DIR / "bnd_feats.npy"))
    is_z_edge = ro(np.load(RAG_DIR / "is_z_edge.npy"))
    nstats = np.load(RAG_DIR / "node_stats.npz")
    node_voxels = ro(nstats["node_voxels"])
    node_mean_bound = ro(nstats["node_mean_bound"])
    n_nodes = len(node_voxels)
    n_edges = len(uv_ids)

    cont = np.load(RAG_DIR / "contingencies.npz")
    val_c = (ro(cont["val_f"]), ro(cont["val_g"]), ro(cont["val_c"]))
    tst_c = (ro(cont["tst_f"]), ro(cont["tst_g"]), ro(cont["tst_c"]))
    ful_c = (ro(cont["ful_f"]), ro(cont["ful_g"]), ro(cont["ful_c"]))
    giant_ids = set(int(x) for x in cont["giant_gt_ids"])
    # Neurite-only contingencies (exclude giant soma(s) >= 20M voxels)
    m_neu = ~np.isin(ful_c[1], list(giant_ids))
    neu_c = (ro(ful_c[0][m_neu]), ro(ful_c[1][m_neu]), ro(ful_c[2][m_neu]))

    graph = bic.graph.UndirectedGraph.from_edges(n_nodes, uv_ids)
    assert graph.number_of_edges == n_edges
    assert np.array_equal(graph.uv_ids(), uv_ids), "Graph edge order mismatch!"

    bprob_mean = ro(aff_feats[:, 0].astype(np.float64))
    bprob_p50 = ro(aff_feats[:, 1].astype(np.float64))
    aff_size = ro(aff_feats[:, 11].astype(np.float64))
    bnd_size = ro(bnd_feats[:, 1].astype(np.float64))
    z_idx = ro(np.flatnonzero(is_z_edge))
    xy_idx = ro(np.flatnonzero(~is_z_edge))
    print(f"[load] nodes={n_nodes:,} edges={n_edges:,} (z={len(z_idx):,}, xy={len(xy_idx):,}) giant_gt={giant_ids}", flush=True)

    def evaluate_all(node_labels: np.ndarray) -> dict:
        return {
            "val": eval_from_contingency(*val_c, node_labels),
            "test": eval_from_contingency(*tst_c, node_labels),
            "full": eval_from_contingency(*ful_c, node_labels),
            "neurite_full": eval_from_contingency(*neu_c, node_labels),
        }

    records: list[dict] = []

    def log_run(family: str, name: str, params: dict, node_labels: np.ndarray, runtime_s: float,
                extra: dict | None = None, save_tag: str | None = None) -> dict:
        metrics = evaluate_all(node_labels)
        rec = {
            "family": family,
            "name": name,
            "params": params,
            "runtime_s": round(runtime_s, 3),
            "metrics": metrics,
        }
        if extra:
            rec["extra"] = extra
        records.append(rec)
        v, t, f_, n_ = metrics["val"], metrics["test"], metrics["full"], metrics["neurite_full"]
        print(
            f"  [{family}] {name:34s} | "
            f"VAL VI={v['vi_total']:.4f} (S={v['vi_split']:.3f}/M={v['vi_merge']:.3f}) ARE={v['arand']:.4f} | "
            f"TST VI={t['vi_total']:.4f} (S={t['vi_split']:.3f}/M={t['vi_merge']:.3f}) ARE={t['arand']:.4f} | "
            f"NEU VI={n_['vi_total']:.4f} | {runtime_s:.2f}s",
            flush=True,
        )
        if save_tag:
            np.save(LBL_DIR / f"{save_tag}.npy", node_labels.astype(np.uint32))
        return rec

    # ===================== A1: FRMC Default + Exact skimage cross-check =====================
    print("\n=== GROUP A: MULTICUT FAMILY ===", flush=True)
    t0 = time.time()
    frmc_costs = ro(mc.transform_probabilities_to_costs(bprob_mean, beta=0.25, edge_sizes=bnd_size))
    frmc_labels = ro(np.asarray(mc.multicut_kernighan_lin(graph, frmc_costs), dtype=np.uint64))
    frmc_t = time.time() - t0
    frmc_e = cut_energy_f64(uv_ids, frmc_costs, frmc_labels)
    rec_frmc = log_run("A1_FRMC_default", "FRMC_default_beta0.25",
                       {"beta": 0.25, "edge_sizes": "bnd_linear_global", "solver": "GAEC+KL"},
                       frmc_labels, frmc_t, extra={"energy_f64": frmc_e}, save_tag="A1_FRMC_default")

    # One-time exact skimage verification on full 733M-voxel dense arrays
    print("  [verify] Cross-checking fast contingency evaluator vs skimage on 733M voxels...", flush=True)
    ws_full = np.load(RAG_DIR / "watershed.npy", mmap_mode="r")
    gt_roi = np.load(RAG_DIR / "gt_roi.npy")
    pred_roi = frmc_labels[ws_full[REL_Z0:REL_Z1, REL_Y0:REL_Y1, REL_X0:REL_X1]].astype(np.uint32)
    sk_vi_s, sk_vi_m = variation_of_information(gt_roi, pred_roi, ignore_labels=(0,))
    sk_are, sk_prec, sk_rec = adapted_rand_error(gt_roi, pred_roi, ignore_labels=(0,))
    f_m = rec_frmc["metrics"]["full"]
    diff_s = abs(sk_vi_s - f_m["vi_split"])
    diff_m = abs(sk_vi_m - f_m["vi_merge"])
    diff_a = abs(sk_are - f_m["arand"])
    print(
        f"  [verify] skimage vs fast diff: vi_split={diff_s:.2e}, vi_merge={diff_m:.2e}, arand={diff_a:.2e}",
        flush=True,
    )
    assert max(diff_s, diff_m, diff_a) < 1e-9, "Metric verification failed!"
    del pred_roi, gt_roi, ws_full

    # ===================== A2: Multicut beta sweep (linear global) =====================
    for beta in [0.15, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
        t0 = time.time()
        c = mc.transform_probabilities_to_costs(bprob_mean, beta=beta, edge_sizes=aff_size)
        lbl = np.asarray(mc.multicut_kernighan_lin(graph, c), dtype=np.uint64)
        log_run("A2_MC_linear_global", f"MC_lin_global_b{beta:.2f}",
                {"beta": beta, "pop": "global", "exp": 1.0, "feat": "mean", "solver": "GAEC+KL"},
                lbl, time.time() - t0, extra={"energy_f64": cut_energy_f64(uv_ids, c, lbl)})

    # ===================== A3: Multicut Z/XY separate populations (linear exp=1.0) =====================
    for beta in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        t0 = time.time()
        c = mc.transform_probabilities_to_costs(bprob_mean, beta=beta, edge_sizes=aff_size,
                                                edge_populations=[z_idx, xy_idx], weighting_exponent=1.0)
        lbl = np.asarray(mc.multicut_kernighan_lin(graph, c), dtype=np.uint64)
        log_run("A3_MC_zxy_pop_linear", f"MC_zxy_lin_b{beta:.2f}",
                {"beta": beta, "pop": "z_xy", "exp": 1.0, "feat": "mean", "solver": "GAEC+KL"},
                lbl, time.time() - t0, extra={"energy_f64": cut_energy_f64(uv_ids, c, lbl)})

    # ===================== A4a: Multicut global sqrt (exp=0.5) =====================
    for beta in [0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75]:
        t0 = time.time()
        c = mc.transform_probabilities_to_costs(bprob_mean, beta=beta, edge_sizes=aff_size, weighting_exponent=0.5)
        lbl = np.asarray(mc.multicut_kernighan_lin(graph, c), dtype=np.uint64)
        log_run("A4a_MC_global_sqrt", f"MC_global_sqrt_b{beta:.2f}",
                {"beta": beta, "pop": "global", "exp": 0.5, "feat": "mean", "solver": "GAEC+KL"},
                lbl, time.time() - t0, extra={"energy_f64": cut_energy_f64(uv_ids, c, lbl)})

    # ===================== A4b: Multicut Z/XY pop sqrt (exp=0.5) =====================
    for beta in [0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75]:
        t0 = time.time()
        c = mc.transform_probabilities_to_costs(bprob_mean, beta=beta, edge_sizes=aff_size,
                                                edge_populations=[z_idx, xy_idx], weighting_exponent=0.5)
        lbl = np.asarray(mc.multicut_kernighan_lin(graph, c), dtype=np.uint64)
        log_run("A4b_MC_zxy_pop_sqrt", f"MC_zxy_sqrt_b{beta:.2f}",
                {"beta": beta, "pop": "z_xy", "exp": 0.5, "feat": "mean", "solver": "GAEC+KL"},
                lbl, time.time() - t0, extra={"energy_f64": cut_energy_f64(uv_ids, c, lbl)})

    # ===================== A5: Multicut unweighted (exp=0.0) =====================
    for beta in [0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75]:
        t0 = time.time()
        c = mc.transform_probabilities_to_costs(bprob_mean, beta=beta, edge_sizes=None)
        lbl = np.asarray(mc.multicut_kernighan_lin(graph, c), dtype=np.uint64)
        log_run("A5_MC_unweighted", f"MC_unweighted_b{beta:.2f}",
                {"beta": beta, "pop": "none", "exp": 0.0, "feat": "mean", "solver": "GAEC+KL"},
                lbl, time.time() - t0, extra={"energy_f64": cut_energy_f64(uv_ids, c, lbl)})

    # ===================== A6: Multicut median (p50) + Z/XY pop sqrt =====================
    for beta in [0.25, 0.35, 0.45, 0.50, 0.55, 0.65]:
        t0 = time.time()
        c = mc.transform_probabilities_to_costs(bprob_p50, beta=beta, edge_sizes=aff_size,
                                                edge_populations=[z_idx, xy_idx], weighting_exponent=0.5)
        lbl = np.asarray(mc.multicut_kernighan_lin(graph, c), dtype=np.uint64)
        log_run("A6_MC_median_zxy_sqrt", f"MC_med_zxy_sqrt_b{beta:.2f}",
                {"beta": beta, "pop": "z_xy", "exp": 0.5, "feat": "median", "solver": "GAEC+KL"},
                lbl, time.time() - t0, extra={"energy_f64": cut_energy_f64(uv_ids, c, lbl)})

    # Find best Val Multicut config across A1-A6 and save its node labels + run solver comparison (A7)
    mc_recs = [r for r in records if r["family"].startswith("A")]
    best_mc = min(mc_recs, key=lambda r: r["metrics"]["val"]["vi_total"])
    bp = best_mc["params"]
    print(f"\n  [A7] Best Val Multicut: {best_mc['name']} (val VI={best_mc['metrics']['val']['vi_total']:.4f})", flush=True)

    def build_cost_from_params(p: dict) -> np.ndarray:
        feat = bprob_p50 if p.get("feat") == "median" else bprob_mean
        if p.get("pop") == "none" or p.get("exp") == 0.0:
            return mc.transform_probabilities_to_costs(feat, beta=p["beta"], edge_sizes=None)
        if p.get("pop") == "z_xy":
            return mc.transform_probabilities_to_costs(feat, beta=p["beta"], edge_sizes=aff_size,
                                                       edge_populations=[z_idx, xy_idx], weighting_exponent=p["exp"])
        return mc.transform_probabilities_to_costs(feat, beta=p["beta"], edge_sizes=aff_size,
                                                   weighting_exponent=p.get("exp", 1.0))

    best_mc_costs = ro(build_cost_from_params(bp))
    for cost_tag, cost_arr in [("FRMC_default", frmc_costs), ("MC_best_val", best_mc_costs)]:
        # GAEC only
        t0 = time.time()
        lbl_gaec = np.asarray(mc.multicut_gaec(graph, cost_arr), dtype=np.uint64)
        log_run("A7_Solver_Comparison", f"{cost_tag}__GAEC", {"cost": cost_tag, "solver": "GAEC"},
                lbl_gaec, time.time() - t0, extra={"energy_f64": cut_energy_f64(uv_ids, cost_arr, lbl_gaec)})
        # GAEC+KL
        t0 = time.time()
        lbl_kl = np.asarray(mc.multicut_kernighan_lin(graph, cost_arr), dtype=np.uint64)
        log_run("A7_Solver_Comparison", f"{cost_tag}__GAEC+KL", {"cost": cost_tag, "solver": "GAEC+KL"},
                lbl_kl, time.time() - t0, extra={"energy_f64": cut_energy_f64(uv_ids, cost_arr, lbl_kl)},
                save_tag="A_best_MC_GAEC_KL" if cost_tag == "MC_best_val" else None)
        # RAMA P
        lbl_rp, t_rp = rama_solve(uv_ids, cost_arr, mode="P")
        log_run("A7_Solver_Comparison", f"{cost_tag}__RAMA_P", {"cost": cost_tag, "solver": "RAMA_P"},
                lbl_rp, t_rp, extra={"energy_f64": cut_energy_f64(uv_ids, cost_arr, lbl_rp)})
        # RAMA PD+
        lbl_rpd, t_rpd = rama_solve(uv_ids, cost_arr, mode="PD+")
        log_run("A7_Solver_Comparison", f"{cost_tag}__RAMA_PD+", {"cost": cost_tag, "solver": "RAMA_PD+"},
                lbl_rpd, t_rpd, extra={"energy_f64": cut_energy_f64(uv_ids, cost_arr, lbl_rpd)})
        # RAMA PD+ + Quotient KL
        lbl_rqkl, t_qkl = quotient_kl_refine(uv_ids, cost_arr, lbl_rpd)
        log_run("A7_Solver_Comparison", f"{cost_tag}__RAMA_PD+_qKL", {"cost": cost_tag, "solver": "RAMA_PD++qKL"},
                lbl_rqkl, t_rpd + t_qkl, extra={"energy_f64": cut_energy_f64(uv_ids, cost_arr, lbl_rqkl)},
                save_tag="A_best_MC_RAMA_qKL" if cost_tag == "MC_best_val" else None)

    # ===================== GROUP B: AGGLOMERATION / WATERZ / GASP =====================
    print("\n=== GROUP B: AGGLOMERATION / WATERZ / GASP FAMILY ===", flush=True)
    thr_grid_avg = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

    # B1: GASP-Average Size-Weighted (= exact Waterz OneMinus<MeanAffinity>)
    for thr in thr_grid_avg:
        lbl, rt = gasp.run_GASP(graph, thr - bprob_mean, linkage_criteria="mean", edge_sizes=aff_size)
        log_run("B1_Waterz_Mean_GASP_AvgW", f"GASP_AvgW_t{thr:.2f}",
                {"thr_bprob": thr, "linkage": "mean", "weighted": True, "feat": "mean"},
                np.asarray(lbl, dtype=np.uint64), rt)

    # B2: GASP-Average Unweighted
    for thr in thr_grid_avg:
        lbl, rt = gasp.run_GASP(graph, thr - bprob_mean, linkage_criteria="mean", edge_sizes=None)
        log_run("B2_GASP_Avg_Unweighted", f"GASP_AvgU_t{thr:.2f}",
                {"thr_bprob": thr, "linkage": "mean", "weighted": False, "feat": "mean"},
                np.asarray(lbl, dtype=np.uint64), rt)

    # B3: GASP-Average Size-Weighted on Median (p50) (Waterz Quantile-50 proxy)
    for thr in thr_grid_avg:
        lbl, rt = gasp.run_GASP(graph, thr - bprob_p50, linkage_criteria="mean", edge_sizes=aff_size)
        log_run("B3_GASP_AvgW_Median_p50", f"GASP_AvgW_p50_t{thr:.2f}",
                {"thr_bprob": thr, "linkage": "mean", "weighted": True, "feat": "median"},
                np.asarray(lbl, dtype=np.uint64), rt)

    # B4: GASP-Average Unweighted on Median (p50)
    for thr in thr_grid_avg:
        lbl, rt = gasp.run_GASP(graph, thr - bprob_p50, linkage_criteria="mean", edge_sizes=None)
        log_run("B4_GASP_AvgU_Median_p50", f"GASP_AvgU_p50_t{thr:.2f}",
                {"thr_bprob": thr, "linkage": "mean", "weighted": False, "feat": "median"},
                np.asarray(lbl, dtype=np.uint64), rt)

    # B5: GASP-Sum (linear signed weights * normalized size)
    size_norm = ro(aff_size / float(aff_size.max()))
    for thr in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85]:
        lbl, rt = gasp.run_GASP(graph, (thr - bprob_mean) * size_norm, linkage_criteria="sum")
        log_run("B5_GASP_Sum", f"GASP_Sum_t{thr:.2f}",
                {"thr_bprob": thr, "linkage": "sum", "weighted": True, "feat": "mean"},
                np.asarray(lbl, dtype=np.uint64), rt)

    # B6: GASP-Complete (Min-affinity / Max-bprob)
    for thr in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90]:
        lbl, rt = gasp.run_GASP(graph, thr - bprob_mean, linkage_criteria="min")
        log_run("B6_GASP_Complete", f"GASP_Complete_t{thr:.2f}",
                {"thr_bprob": thr, "linkage": "min", "feat": "mean"},
                np.asarray(lbl, dtype=np.uint64), rt)

    # B7: MALA Single-Linkage (Max-affinity / Min-bprob)
    for thr in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        t0 = time.time()
        lbl = np.asarray(cl.mala_clustering(graph, bprob_mean, aff_size, threshold=thr), dtype=np.uint64)
        log_run("B7_MALA_SingleLinkage", f"MALA_SL_t{thr:.2f}",
                {"thr_bprob": thr, "linkage": "single_min_bprob", "feat": "mean"},
                lbl, time.time() - t0)

    # B8: Threshold Connected Components
    for thr in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
        t0 = time.time()
        lbl = np.asarray(bic.graph.connected_components(graph, edge_mask=(bprob_mean < thr)), dtype=np.uint64)
        log_run("B8_CC_Threshold", f"CC_t{thr:.2f}",
                {"thr_bprob": thr}, lbl, time.time() - t0)

    # Save best GASP-AvgW and best GASP-AvgU node labels
    for fam, tag in [("B1_Waterz_Mean_GASP_AvgW", "B1_best_Waterz_Mean"), ("B2_GASP_Avg_Unweighted", "B2_best_GASP_AvgU")]:
        best_r = min([r for r in records if r["family"] == fam], key=lambda r: r["metrics"]["val"]["vi_total"])
        thr = best_r["params"]["thr_bprob"]
        es = aff_size if best_r["params"]["weighted"] else None
        lbl, _ = gasp.run_GASP(graph, thr - bprob_mean, linkage_criteria="mean", edge_sizes=es)
        np.save(LBL_DIR / f"{tag}.npy", np.asarray(lbl, dtype=np.uint32))

    # ===================== GROUP C: MUTEX WATERSHED FAMILY =====================
    print("\n=== GROUP C: MUTEX WATERSHED FAMILY ===", flush=True)
    # C1: Superpixel MWS (linear signed weights)
    for thr in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
        lbl, rt = run_mws_safe(n_nodes, uv_ids, thr - bprob_mean)
        log_run("C1_Superpixel_MWS", f"MWS_lin_t{thr:.2f}",
                {"thr_bprob": thr, "weight": "linear"}, lbl, rt)

    # C2: Superpixel MWS (log-odds signed weights)
    for beta in [0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75]:
        c_lo = ro(mc.transform_probabilities_to_costs(bprob_mean, beta=beta, edge_sizes=None))
        lbl, rt = run_mws_safe(n_nodes, uv_ids, c_lo)
        log_run("C2_Superpixel_MWS_LogOdds", f"MWS_logodds_b{beta:.2f}",
                {"beta": beta, "weight": "log_odds"}, lbl, rt)

    best_c1 = min([r for r in records if r["family"] == "C1_Superpixel_MWS"], key=lambda r: r["metrics"]["val"]["vi_total"])
    lbl_c1, _ = run_mws_safe(n_nodes, uv_ids, best_c1["params"]["thr_bprob"] - bprob_mean)
    np.save(LBL_DIR / "C1_best_MWS.npy", np.asarray(lbl_c1, dtype=np.uint32))

    # C3: Semantic Mutex Watershed (2 classes: 1=foreground/cell, 0=membrane/background from node_mean_bound)
    node_ids = np.arange(n_nodes, dtype=np.uint64)
    sem_uts = np.vstack([
        np.column_stack((node_ids, np.ones(n_nodes, dtype=np.uint64))),
        np.column_stack((node_ids, np.zeros(n_nodes, dtype=np.uint64))),
    ])
    sem_w = np.concatenate([node_mean_bound.astype(np.float32), (1.0 - node_mean_bound).astype(np.float32)])
    for thr in [0.35, 0.45, 0.55, 0.65]:
        signed = ro((thr - bprob_mean).astype(np.float32))
        att_mask = ro(signed >= 0.0)
        mut_mask = ro(signed < 0.0)
        att_uv = ro(uv_ids[att_mask])
        att_w = ro(signed[att_mask])
        mut_uv = ro(uv_ids[mut_mask])
        mut_w = ro(-signed[mut_mask])
        for kappa in [0.25, 0.5, 1.0, 2.0]:
            t0 = time.time()
            ins_lbl, sem_lbl = mws.semantic_mutex_watershed_clustering(
                att_uv, mut_uv, att_w, mut_w, sem_uts, sem_w, n_nodes=n_nodes, kappa=kappa
            )
            rt = time.time() - t0
            ins_lbl = np.asarray(ins_lbl, dtype=np.uint64)
            sem_lbl = np.asarray(sem_lbl, dtype=np.uint8)
            frac_mem = float(np.mean(sem_lbl == 0))
            log_run("C3_Semantic_MWS", f"SMWS_t{thr:.2f}_k{kappa:.2f}",
                    {"thr_bprob": thr, "kappa": kappa}, ins_lbl, rt,
                    extra={"frac_nodes_sem0_membrane": round(frac_mem, 4)})

    best_c3 = min([r for r in records if r["family"] == "C3_Semantic_MWS"], key=lambda r: r["metrics"]["val"]["vi_total"])
    thr3, kap3 = best_c3["params"]["thr_bprob"], best_c3["params"]["kappa"]
    s3 = ro((thr3 - bprob_mean).astype(np.float32))
    am3 = ro(s3 >= 0.0)
    mm3 = ro(s3 < 0.0)
    ins3, sem3 = mws.semantic_mutex_watershed_clustering(
        uv_ids[am3], uv_ids[mm3], s3[am3], -s3[mm3], sem_uts, sem_w, n_nodes=n_nodes, kappa=kap3
    )
    np.save(LBL_DIR / "C3_best_Semantic_MWS.npy", np.asarray(ins3, dtype=np.uint32))

    # ===================== GROUP D: MEMBRANE-FRAGMENT BRIDGE ABLATION =====================
    print("\n=== GROUP D: MEMBRANE-FRAGMENT BRIDGE ABLATION (SHARED WS) ===", flush=True)
    # Prevent low-bound fragments (node_mean_bound < tau_mem) from bridging adjacent cells:
    # Any edge incident to a membrane fragment gets forced strongly repulsive.
    best_b1 = min([r for r in records if r["family"] == "B1_Waterz_Mean_GASP_AvgW"], key=lambda r: r["metrics"]["val"]["vi_total"])
    best_b1_thr = best_b1["params"]["thr_bprob"]
    for tau in [0.25, 0.35, 0.45, 0.55]:
        is_mem_node = node_mean_bound < tau
        mem_edge = is_mem_node[uv_ids[:, 0]] | is_mem_node[uv_ids[:, 1]]
        frac_mem_nodes = float(np.mean(is_mem_node))

        # D1: Applied to FRMC default
        t0 = time.time()
        c_d1 = frmc_costs.copy()
        c_d1[mem_edge] = -10.0
        lbl_d1 = np.asarray(mc.multicut_kernighan_lin(graph, c_d1), dtype=np.uint64)
        log_run("D1_MemBridge_FRMC_default", f"FRMC_def_cutMem{tau:.2f}",
                {"base": "FRMC_default", "tau_mem_bound": tau}, lbl_d1, time.time() - t0,
                extra={"frac_mem_nodes": round(frac_mem_nodes, 4)})

        # D2: Applied to Best Calibrated Multicut
        t0 = time.time()
        c_d2 = best_mc_costs.copy()
        c_d2[mem_edge] = -10.0
        lbl_d2 = np.asarray(mc.multicut_kernighan_lin(graph, c_d2), dtype=np.uint64)
        log_run("D2_MemBridge_BestMC", f"BestMC_cutMem{tau:.2f}",
                {"base": best_mc["name"], "tau_mem_bound": tau}, lbl_d2, time.time() - t0,
                extra={"frac_mem_nodes": round(frac_mem_nodes, 4)})

        # D3: Applied to Best Waterz-Mean (GASP-AvgW)
        w_d3 = (best_b1_thr - bprob_mean).copy()
        w_d3[mem_edge] = -1.0
        lbl_d3, rt_d3 = gasp.run_GASP(graph, w_d3, linkage_criteria="mean", edge_sizes=aff_size)
        log_run("D3_MemBridge_WaterzMean", f"WaterzMean_cutMem{tau:.2f}",
                {"base": best_b1["name"], "tau_mem_bound": tau}, np.asarray(lbl_d3, dtype=np.uint64), rt_d3,
                extra={"frac_mem_nodes": round(frac_mem_nodes, 4)})

    # Save full results
    summary_by_family = {}
    for fam in sorted(set(r["family"] for r in records)):
        fam_recs = [r for r in records if r["family"] == fam]
        best_val = min(fam_recs, key=lambda r: r["metrics"]["val"]["vi_total"])
        best_tst_oracle = min(fam_recs, key=lambda r: r["metrics"]["test"]["vi_total"])
        summary_by_family[fam] = {
            "n_configs": len(fam_recs),
            "val_selected": best_val,
            "test_oracle_name": best_tst_oracle["name"],
            "test_oracle_vi": best_tst_oracle["metrics"]["test"]["vi_total"],
        }

    out_payload = {
        "total_runs": len(records),
        "total_wall_seconds": round(time.time() - t_all, 2),
        "selection_criterion": "min val.vi_total on disjoint lower half Z:[64, 230)",
        "summary_by_family": summary_by_family,
        "all_runs": records,
    }
    (OUT_DIR / "all_baselines.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\n[done] Completed {len(records)} baseline runs in {out_payload['total_wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
