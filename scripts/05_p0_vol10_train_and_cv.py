#!/usr/bin/env python3
"""P0 Step 1 (STRICTLY vol10 ONLY — zero vol11 access):
1. Extract F1 (12-dim aff) + F2 (15-dim node/raw/bound) + F3 (9-dim z-overlap/xy-interface) features on vol10.
2. Run 2-fold spatial CV (Fold 0: Z[64:230), Fold 1: Z[230:396)) for feature ablation (F1 vs F1+F2 vs F1+F2+F3):
   - Edge-level OOF ROC-AUC, PR-AUC, LogLoss, Brier (Z and XY separately)
   - Segmentation-level OOF VI across all 8 individual vol10 blocks (B1-B8, equal block weighting!) + Full + Non-Giant
3. Select frozen hyperparameters for all pre-registered methods (M0..M7) strictly from vol10 OOF mean-block VI.
4. Run clean GT-bbox-only counterfactual membrane-bridge test on vol10 FRMC_default.
5. Train final frozen Z & XY HistGradientBoosting classifiers on full vol10 GT and save frozen bundle for blind vol11 test.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import elf.segmentation.gasp as gasp
import elf.segmentation.multicut as mc
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
import p0_features as pf  # noqa: E402
import rama_py  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
RAG_DIR = ROOT / "shared_rag"
OUT_DIR = ROOT / "p0_vol10"
RAW_TIF = Path("/mnt/sda/yaqi/40_gt/wk_dataset/raw/vol10.tif")
H5_PATH = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_official_segneuron_pad32_128_128/vol10_roi_official_segneuron_predictions.h5")

# vol10 ROI & GT coords
ROI_BBOX = ((32, 428), (0, 1762), (0, 1722))
REL_Z0, REL_Z1 = 32, 364
REL_Y0, REL_Y1 = 128, 1634
REL_X0, REL_X1 = 128, 1594

# Exact 8 vol10 blocks (global XYZ origins from stitch_vol10_bboxes.py, size XYZ=(768,768,168))
VOL10_BLOCKS_ZYX = [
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


def prob_to_cost(probs: np.ndarray, beta: float, weights: np.ndarray | None, exp: float) -> np.ndarray:
    p = ro(0.998 * np.clip(probs.astype(np.float64), 0.0, 1.0) + 0.001)
    c = ro(np.log((1.0 - p) / p) + np.log((1.0 - beta) / beta))
    if weights is not None and exp != 0.0:
        w = ro(weights.astype(np.float64) / float(weights.max()))
        if exp != 1.0:
            w = ro(w ** exp)
        c = ro(c * w)
    return c


def make_hgb() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300,
        max_depth=8,
        learning_rate=0.06,
        min_samples_leaf=50,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
    )


def counterfactual_membrane_bridge_audit(
    ws_gt: np.ndarray,
    gt_roi: np.ndarray,
    uv_ids: np.ndarray,
    node_labels: np.ndarray,
    node_gt_maj: np.ndarray,
    node_fg_frac_in_gt: np.ndarray,
    node_mean_bound: np.ndarray,
) -> dict:
    """Strict GT-bbox-only counterfactual test:
    Remove pure-membrane fragments inside GT bbox from predicted instances, recompute connected components
    of each predicted instance on the GT-interior RAG, and measure how much VI_merge drops!
    """
    n_nodes = len(node_labels)
    in_gt_nodes = np.zeros(n_nodes, dtype=bool)
    in_gt_nodes[np.unique(ws_gt)] = True
    in_gt_nodes = ro(in_gt_nodes)

    u, v = uv_ids[:, 0], uv_ids[:, 1]
    e_in_gt = ro(in_gt_nodes[u] & in_gt_nodes[v])
    e_same_pred = ro(e_in_gt & (node_labels[u] == node_labels[v]))

    # Baseline contingency (full GT)
    ff, fg, fc = build_contingency(ws_gt, gt_roi)
    base_m = eval_cont(ff, fg, fc, node_labels)

    out = {"baseline_full": base_m, "counterfactuals": {}}
    # Test two definitions of "membrane fragment strictly inside GT bbox":
    # (1) pure_gt0_mem: fragment inside GT bbox with <10% GT>0 voxels (i.e. >=90% GT=0 membrane/myelin)
    # (2) low_bound_gt0_mem: pure_gt0_mem AND node_mean_bound < 0.5
    defs = {
        "gt0_ge90pct": ro(in_gt_nodes & (node_fg_frac_in_gt < 0.10)),
        "gt0_ge90pct_and_bound_lt0.5": ro(in_gt_nodes & (node_fg_frac_in_gt < 0.10) & (node_mean_bound < 0.5)),
        "gt0_100pct": ro(in_gt_nodes & (node_gt_maj == 0)),
    }
    for dname, is_mem in defs.items():
        keep_edge = ro(e_same_pred & (~is_mem[u]) & (~is_mem[v]))
        g_cf = bic.graph.UndirectedGraph.from_edges(n_nodes, uv_ids[keep_edge])
        cc_lbl = ro(np.asarray(bic.graph.connected_components(g_cf), dtype=np.uint64))
        cf_m = eval_cont(ff, fg, fc, cc_lbl)
        # Count how many distinct GT-majority pairs were disconnected
        out["counterfactuals"][dname] = {
            "n_membrane_nodes_removed": int(np.count_nonzero(is_mem)),
            "vi_split_before": base_m["vi_split"],
            "vi_split_after": cf_m["vi_split"],
            "vi_merge_before": base_m["vi_merge"],
            "vi_merge_after": cf_m["vi_merge"],
            "delta_vi_merge": cf_m["vi_merge"] - base_m["vi_merge"],
            "delta_vi_split": cf_m["vi_split"] - base_m["vi_split"],
            "delta_vi_total": cf_m["vi_total"] - base_m["vi_total"],
            "arand_before": base_m["arand"],
            "arand_after": cf_m["arand"],
        }
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("[1/6] Loading vol10 shared RAG & extracting P0 node + edge features...", flush=True)
    ws_full = np.load(RAG_DIR / "watershed.npy", mmap_mode="r")
    uv_ids = ro(np.load(RAG_DIR / "uv_ids.npy"))
    aff_feats = ro(np.load(RAG_DIR / "aff_feats.npy"))
    is_z_edge = ro(np.load(RAG_DIR / "is_z_edge.npy"))
    slice_of_node = ro(np.load(RAG_DIR / "slice_of_node.npy"))
    gt_roi = np.load(RAG_DIR / "gt_roi.npy")
    n_nodes = len(slice_of_node)
    n_edges = len(uv_ids)
    graph = bic.graph.UndirectedGraph.from_edges(n_nodes, uv_ids)

    node_stats_path = OUT_DIR / "vol10_p0_node_stats_v2.npz"
    if node_stats_path.exists():
        ns_npz = np.load(node_stats_path)
        node_stats = {k: ro(ns_npz[k]) for k in ns_npz.files}
        print("  loaded cached vol10 v2 node stats", flush=True)
    else:
        node_stats = pf.compute_extended_node_stats(ws_full, RAW_TIF, H5_PATH, ROI_BBOX, n_nodes)
        np.savez(node_stats_path, **node_stats)

    feat_pack = pf.build_edge_feature_matrices(uv_ids, aff_feats, is_z_edge, slice_of_node, node_stats)
    z_idx, xy_idx = feat_pack["z_idx"], feat_pack["xy_idx"]
    X_z, X_xy = feat_pack["X_z"], feat_pack["X_xy"]

    print("[2/6] Building per-block (B1-B8) contingencies and strict pure-fragment edge labels...", flush=True)
    ws_gt = ws_full[REL_Z0:REL_Z1, REL_Y0:REL_Y1, REL_X0:REL_X1]
    cont = np.load(RAG_DIR / "contingencies.npz")
    ful_c = (ro(cont["ful_f"]), ro(cont["ful_g"]), ro(cont["ful_c"]))
    giant_ids = list(int(x) for x in cont["giant_gt_ids"])
    m_neu = ~np.isin(ful_c[1], giant_ids)
    neu_c = (ro(ful_c[0][m_neu]), ro(ful_c[1][m_neu]), ro(ful_c[2][m_neu]))

    block_conts = {}
    for bname, (bz0, bz1), (by0, by1), (bx0, bx1) in VOL10_BLOCKS_ZYX:
        lz0, lz1 = bz0 - 64, bz1 - 64
        ly0, ly1 = by0 - 128, by1 - 128
        lx0, lx1 = bx0 - 128, bx1 - 128
        block_conts[bname] = build_contingency(ws_gt[lz0:lz1, ly0:ly1, lx0:lx1], gt_roi[lz0:lz1, ly0:ly1, lx0:lx1])

    def eval_vol10_all(nl: np.ndarray) -> dict:
        b_metrics = {b: eval_cont(*bc, nl) for b, bc in block_conts.items()}
        mean_b_vi = float(np.mean([m["vi_total"] for m in b_metrics.values()]))
        mean_b_s = float(np.mean([m["vi_split"] for m in b_metrics.values()]))
        mean_b_m = float(np.mean([m["vi_merge"] for m in b_metrics.values()]))
        mean_b_are = float(np.mean([m["arand"] for m in b_metrics.values()]))
        return {
            "mean_block_vi": mean_b_vi,
            "mean_block_split": mean_b_s,
            "mean_block_merge": mean_b_m,
            "mean_block_arand": mean_b_are,
            "blocks": b_metrics,
            "full": eval_cont(*ful_c, nl),
            "non_giant": eval_cont(*neu_c, nl),
        }

    # Fragment GT majority, purity, and foreground fraction inside GT
    ff, fg, fc = ful_c
    neg_fc = -fc
    order = np.lexsort((neg_fc, ff))
    fo, go, co = ro(ff[order]), ro(fg[order]), ro(fc[order])
    first = np.r_[0, np.flatnonzero(fo[1:] != fo[:-1]) + 1]
    node_gt_maj = np.zeros(n_nodes, dtype=np.uint32)
    node_gt_maj[fo[first]] = go[first]
    node_gt_top = np.zeros(n_nodes, dtype=np.int64)
    node_gt_top[fo[first]] = co[first]
    node_gt_top = ro(node_gt_top)
    node_gt_tot = ro(np.bincount(ff, weights=fc, minlength=n_nodes))
    node_purity = ro((node_gt_top / np.maximum(node_gt_tot, 1)).astype(np.float32))
    node_fg_frac = ro((node_gt_tot / np.maximum(node_stats["node_area"], 1)).astype(np.float32))
    node_gt_maj = ro(node_gt_maj)

    # Clean counterfactual membrane-bridge audit on FRMC_default
    print("[2b/6] Running GT-bbox-only counterfactual membrane-bridge audit on FRMC_default...", flush=True)
    frmc_lbl = ro(np.load(ROOT / "results_shared_rag/saved_node_labels/A1_FRMC_default.npy").astype(np.uint64))
    cf_audit = counterfactual_membrane_bridge_audit(
        ws_gt, gt_roi, uv_ids, frmc_lbl, node_gt_maj, node_fg_frac, node_stats["node_b_mean"]
    )
    print("  COUNTERFACTUAL MEMBRANE-BRIDGE AUDIT:", json.dumps(cf_audit["counterfactuals"], indent=2), flush=True)

    # Strict pure-fragment training masks for Z and XY edges + 2-fold spatial split at global Z=230 (roi Z=198)
    u, v = uv_ids[:, 0], uv_ids[:, 1]
    node_valid = ro((node_gt_maj > 0) & (node_purity >= 0.80) & (node_fg_frac >= 0.50))
    edge_valid = ro(node_valid[u] & node_valid[v])
    y_all = ro((node_gt_maj[u] != node_gt_maj[v]).astype(np.uint8))

    # Fold 0: both endpoints in ROI Z [32, 198); Fold 1: both endpoints in ROI Z [198, 364)
    su = ro(slice_of_node[u])
    sv = ro(slice_of_node[v])
    edge_fold0 = ro((su >= 32) & (su < 198) & (sv >= 32) & (sv < 198))
    edge_fold1 = ro((su >= 198) & (su < 364) & (sv >= 198) & (sv < 364))

    print(
        f"  valid edges: total={int(edge_valid.sum()):,} | "
        f"Z(f0={int((edge_valid & is_z_edge & edge_fold0).sum()):,}, f1={int((edge_valid & is_z_edge & edge_fold1).sum()):,}) | "
        f"XY(f0={int((edge_valid & (~is_z_edge) & edge_fold0).sum()):,}, f1={int((edge_valid & (~is_z_edge) & edge_fold1).sum()):,})",
        flush=True,
    )

    print("\n[3/6] Running 2-fold spatial CV feature ablation (F1 vs F1+F2 vs F1+F2+F3)...", flush=True)
    bprob_raw = ro(aff_feats[:, 0].astype(np.float64))
    contact = ro(aff_feats[:, 11].astype(np.float64))
    phys_area = ro(np.where(is_z_edge, contact * 1.0, contact * 5.0))

    ablation_results = {}
    oof_probs_by_fset = {}
    for fset_name, fslice in [("F1_aff12", feat_pack["slice_F1"]), ("F12_aff_node_raw", feat_pack["slice_F12"]), ("F123_full_geom", feat_pack["slice_F123"])]:
        t1 = time.time()
        oof_prob = np.zeros(n_edges, dtype=np.float64)
        edge_metrics = {}
        for etype, eidx, X_full in [("Z", z_idx, X_z), ("XY", xy_idx, X_xy)]:
            X_sub = X_full[:, fslice]
            ev = ro(edge_valid[eidx])
            ef0 = ro(edge_fold0[eidx])
            ef1 = ro(edge_fold1[eidx])
            yv = ro(y_all[eidx])

            m0 = ro(ev & ef0)
            m1 = ro(ev & ef1)
            clf0 = make_hgb()
            clf0.fit(X_sub[m0], yv[m0])
            p_from_0 = clf0.predict_proba(X_sub)[:, 1]

            clf1 = make_hgb()
            clf1.fit(X_sub[m1], yv[m1])
            p_from_1 = clf1.predict_proba(X_sub)[:, 1]

            # Honest out-of-fold assignment: Fold 1 predicted ONLY by Fold-0 model, Fold 0 ONLY by Fold-1 model
            p_oof = 0.5 * (p_from_0 + p_from_1)
            p_oof[ef1] = p_from_0[ef1]
            p_oof[ef0] = p_from_1[ef0]
            oof_prob[eidx] = p_oof

            eval_mask = ro(ev & ro(ef0 | ef1))
            yt = ro(yv[eval_mask])
            yp = ro(p_oof[eval_mask])
            yp_raw = ro(bprob_raw[eidx][eval_mask])
            m_raw = pf.binary_edge_metrics(yt, yp_raw)
            m_oof = pf.binary_edge_metrics(yt, yp)
            edge_metrics[etype] = {
                "n_eval_edges": int(eval_mask.sum()),
                "cut_rate": round(float(yt.mean()), 4),
                "raw_bprob_auc": round(m_raw["auc"], 5),
                "raw_bprob_ap": round(m_raw["ap"], 5),
                "raw_bprob_brier": round(m_raw["brier"], 5),
                "oof_auc": round(m_oof["auc"], 5),
                "oof_ap": round(m_oof["ap"], 5),
                "oof_brier": round(m_oof["brier"], 5),
                "oof_logloss": round(m_oof["logloss"], 5),
            }
        oof_probs_by_fset[fset_name] = ro(oof_prob)
        # Segmentation check across broad beta grid with RAMA+qKL (physArea exp=0.5)
        seg_checks = {}
        for beta in [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
            c = prob_to_cost(oof_prob, beta=beta, weights=phys_area, exp=0.5)
            nl, rt = rama_qkl(uv_ids, c)
            ev_s = eval_vol10_all(nl)
            seg_checks[f"b{beta:.2f}"] = {
                "mean_block_vi": ev_s["mean_block_vi"],
                "mean_block_split": ev_s["mean_block_split"],
                "mean_block_merge": ev_s["mean_block_merge"],
                "full_vi": ev_s["full"]["vi_total"],
                "non_giant_vi": ev_s["non_giant"]["vi_total"],
                "runtime_s": round(rt, 3),
            }
        best_bk = min(seg_checks, key=lambda k: seg_checks[k]["mean_block_vi"])
        ablation_results[fset_name] = {
            "n_features": int(X_z[:, fslice].shape[1]),
            "feature_slice": [int(fslice.start), int(fslice.stop)],
            "train_predict_seconds": round(time.time() - t1, 2),
            "edge_metrics": edge_metrics,
            "seg_oof_physArea_e0.5": seg_checks,
            "best_beta": best_bk,
            "best_mean_block_vi": seg_checks[best_bk]["mean_block_vi"],
        }
        print(
            f"  [{fset_name:16s}] Z AUC: {edge_metrics['Z']['raw_bprob_auc']:.4f}->{edge_metrics['Z']['oof_auc']:.4f} "
            f"(Brier {edge_metrics['Z']['raw_bprob_brier']:.4f}->{edge_metrics['Z']['oof_brier']:.4f}) | "
            f"XY AUC: {edge_metrics['XY']['raw_bprob_auc']:.4f}->{edge_metrics['XY']['oof_auc']:.4f} | "
            f"Best OOF mean-block VI={seg_checks[best_bk]['mean_block_vi']:.4f} ({best_bk}, "
            f"full={seg_checks[best_bk]['full_vi']:.4f}, nonGiant={seg_checks[best_bk]['non_giant_vi']:.4f})",
            flush=True,
        )

    best_fset = min(ablation_results, key=lambda k: ablation_results[k]["best_mean_block_vi"])
    f_start, f_stop = ablation_results[best_fset]["feature_slice"]
    best_fslice = slice(f_start, f_stop)
    print(f"\n  >>> AUTO-SELECTED BEST FEATURE SET ON vol10 2-FOLD OOF: {best_fset} (cols [{f_start}:{f_stop}], OOF meanB={ablation_results[best_fset]['best_mean_block_vi']:.4f})", flush=True)

    print("\n[4/6] Selecting frozen hyperparameters strictly on vol10 OOF mean-block VI (all pre-registered M0..M7)...", flush=True)
    p_oof_best = oof_probs_by_fset[best_fset]

    # M0 & M1: FRMC default (fixed beta=0.25, global linear contact)
    c_frmc = prob_to_cost(bprob_raw, beta=0.25, weights=contact, exp=1.0)
    t1 = time.time()
    nl_m0 = ro(np.asarray(mc.multicut_kernighan_lin(graph, c_frmc), dtype=np.uint64))
    rt_m0 = time.time() - t1
    nl_m1, rt_m1 = rama_qkl(uv_ids, c_frmc)
    ev_m0, ev_m1 = eval_vol10_all(nl_m0), eval_vol10_all(nl_m1)
    print(f"  M0 FRMC_default (GAEC+KL)   : meanB={ev_m0['mean_block_vi']:.4f} full={ev_m0['full']['vi_total']:.4f} nonG={ev_m0['non_giant']['vi_total']:.4f} ({rt_m0:.2f}s)", flush=True)
    print(f"  M1 FRMC_RAMA_qKL            : meanB={ev_m1['mean_block_vi']:.4f} full={ev_m1['full']['vi_total']:.4f} nonG={ev_m1['non_giant']['vi_total']:.4f} ({rt_m1:.2f}s)", flush=True)

    # M2: Waterz-Mean (raw bprob) — select thr on vol10 mean-block VI
    m2_grid = {}
    for thr in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
        nl, rt = gasp.run_GASP(graph, thr - bprob_raw, linkage_criteria="mean", edge_sizes=contact)
        ev = eval_vol10_all(ro(np.asarray(nl, dtype=np.uint64)))
        m2_grid[thr] = (ev["mean_block_vi"], ev, rt)
    m2_thr = min(m2_grid, key=lambda k: m2_grid[k][0])
    print(f"  M2 Waterz_Mean (best t={m2_thr:.2f}): meanB={m2_grid[m2_thr][0]:.4f} full={m2_grid[m2_thr][1]['full']['vi_total']:.4f} nonG={m2_grid[m2_thr][1]['non_giant']['vi_total']:.4f} ({m2_grid[m2_thr][2]:.2f}s)", flush=True)

    # M3/M4: Analytic Physical Surface Area Multicut (select beta & exp on vol10 using RAMA+qKL, then verify with GAEC+KL!)
    m34_grid = {}
    for exp in [1.0, 0.5]:
        for beta in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
            c = prob_to_cost(bprob_raw, beta=beta, weights=phys_area, exp=exp)
            nl, rt = rama_qkl(uv_ids, c)
            ev = eval_vol10_all(nl)
            m34_grid[(exp, beta)] = (ev["mean_block_vi"], ev, rt)
    m34_exp, m34_beta = min(m34_grid, key=lambda k: m34_grid[k][0])
    c_m34 = prob_to_cost(bprob_raw, beta=m34_beta, weights=phys_area, exp=m34_exp)
    t1 = time.time()
    nl_m3 = ro(np.asarray(mc.multicut_kernighan_lin(graph, c_m34), dtype=np.uint64))
    rt_m3 = time.time() - t1
    ev_m3 = eval_vol10_all(nl_m3)
    ev_m4 = m34_grid[(m34_exp, m34_beta)][1]
    rt_m4 = m34_grid[(m34_exp, m34_beta)][2]
    print(f"  M3 MC_physArea GAEC+KL (e={m34_exp},b={m34_beta}): meanB={ev_m3['mean_block_vi']:.4f} full={ev_m3['full']['vi_total']:.4f} nonG={ev_m3['non_giant']['vi_total']:.4f} ({rt_m3:.2f}s)", flush=True)
    print(f"  M4 MC_physArea RAMA+qKL(e={m34_exp},b={m34_beta}): meanB={ev_m4['mean_block_vi']:.4f} full={ev_m4['full']['vi_total']:.4f} nonG={ev_m4['non_giant']['vi_total']:.4f} ({rt_m4:.2f}s)", flush=True)

    # M5/M6: P0 Learned Edge Classifier (auto-selected feature set) + Multicut — select (weight_mode, exp, beta) strictly on vol10 OOF mean-block VI
    m56_grid = {}
    for wmode, warr in [("phys_area", phys_area), ("contact", contact), ("unweighted", None)]:
        exps = [0.0] if warr is None else [1.0, 0.5]
        for exp in exps:
            for beta in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
                c = prob_to_cost(p_oof_best, beta=beta, weights=warr, exp=exp)
                nl, rt = rama_qkl(uv_ids, c)
                ev = eval_vol10_all(nl)
                m56_grid[(wmode, exp, beta)] = (ev["mean_block_vi"], ev, rt)
    m56_wmode, m56_exp, m56_beta = min(m56_grid, key=lambda k: m56_grid[k][0])
    warr_sel = phys_area if m56_wmode == "phys_area" else (contact if m56_wmode == "contact" else None)
    c_m56 = prob_to_cost(p_oof_best, beta=m56_beta, weights=warr_sel, exp=m56_exp)
    t1 = time.time()
    nl_m5 = ro(np.asarray(mc.multicut_kernighan_lin(graph, c_m56), dtype=np.uint64))
    rt_m5 = time.time() - t1
    ev_m5 = eval_vol10_all(nl_m5)
    ev_m6 = m56_grid[(m56_wmode, m56_exp, m56_beta)][1]
    rt_m6 = m56_grid[(m56_wmode, m56_exp, m56_beta)][2]
    print(f"  M5 P0_Learned GAEC+KL ({best_fset},{m56_wmode},e={m56_exp},b={m56_beta}): meanB={ev_m5['mean_block_vi']:.4f} full={ev_m5['full']['vi_total']:.4f} nonG={ev_m5['non_giant']['vi_total']:.4f} ({rt_m5:.2f}s)", flush=True)
    print(f"  M6 P0_Learned RAMA+qKL({best_fset},{m56_wmode},e={m56_exp},b={m56_beta}): meanB={ev_m6['mean_block_vi']:.4f} full={ev_m6['full']['vi_total']:.4f} nonG={ev_m6['non_giant']['vi_total']:.4f} ({rt_m6:.2f}s)", flush=True)

    # M7: P0 Learned Edge Probabilities + Waterz-Mean (size-weighted GASP-Avg)
    m7_grid = {}
    for thr in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        nl, rt = gasp.run_GASP(graph, thr - p_oof_best, linkage_criteria="mean", edge_sizes=phys_area)
        ev = eval_vol10_all(ro(np.asarray(nl, dtype=np.uint64)))
        m7_grid[thr] = (ev["mean_block_vi"], ev, rt)
    m7_thr = min(m7_grid, key=lambda k: m7_grid[k][0])
    ev_m7, rt_m7 = m7_grid[m7_thr][1], m7_grid[m7_thr][2]
    print(f"  M7 P0_Learned WaterzMean (t={m7_thr:.2f})        : meanB={ev_m7['mean_block_vi']:.4f} full={ev_m7['full']['vi_total']:.4f} nonG={ev_m7['non_giant']['vi_total']:.4f} ({rt_m7:.2f}s)", flush=True)

    print(f"\n[5/6] Training final FROZEN P0 Z & XY classifiers ({best_fset}) on ALL vol10 GT (B1-B8)...", flush=True)
    t_fit = time.time()
    ev_z = ro(edge_valid[z_idx])
    ev_xy = ro(edge_valid[xy_idx])
    clf_z_final = make_hgb()
    clf_z_final.fit(X_z[:, best_fslice][ev_z], y_all[z_idx][ev_z])
    clf_xy_final = make_hgb()
    clf_xy_final.fit(X_xy[:, best_fslice][ev_xy], y_all[xy_idx][ev_xy])
    fit_s = time.time() - t_fit
    print(f"  final frozen P0 models trained in {fit_s:.2f}s (Z n_train={int(ev_z.sum()):,}, XY n_train={int(ev_xy.sum()):,})", flush=True)

    with (OUT_DIR / "p0_models_frozen.pkl").open("wb") as f:
        pickle.dump({
            "clf_z": clf_z_final,
            "clf_xy": clf_xy_final,
            "selected_feature_set": best_fset,
            "feature_slice": [f_start, f_stop],
            "z_names": feat_pack["z_names"][best_fslice],
            "xy_names": feat_pack["xy_names"][best_fslice],
            "train_volume": "vol10_B1-B8",
        }, f)

    frozen_cfg = {
        "selection_criterion": "min mean_block_vi across vol10 B1-B8 (2-fold spatial OOF for learned P0)",
        "selected_feature_set": best_fset,
        "feature_slice": [f_start, f_stop],
        "M0_FRMC_default": {"beta": 0.25, "weight": "contact", "exp": 1.0, "solver": "GAEC+KL"},
        "M1_FRMC_RAMA_qKL": {"beta": 0.25, "weight": "contact", "exp": 1.0, "solver": "RAMA_PD++qKL"},
        "M2_Waterz_Mean": {"thr_bprob": m2_thr, "weight": "contact"},
        "M3_MC_physArea_GAEC_KL": {"beta": m34_beta, "weight": "phys_area", "exp": m34_exp, "solver": "GAEC+KL"},
        "M4_MC_physArea_RAMA_qKL": {"beta": m34_beta, "weight": "phys_area", "exp": m34_exp, "solver": "RAMA_PD++qKL"},
        "M5_P0_Learned_GAEC_KL": {"feature_set": best_fset, "beta": m56_beta, "weight": m56_wmode, "exp": m56_exp, "solver": "GAEC+KL"},
        "M6_P0_Learned_RAMA_qKL": {"feature_set": best_fset, "beta": m56_beta, "weight": m56_wmode, "exp": m56_exp, "solver": "RAMA_PD++qKL"},
        "M7_P0_Learned_WaterzMean": {"feature_set": best_fset, "thr_bprob": m7_thr, "weight": "phys_area"},
    }
    (OUT_DIR / "frozen_config.json").write_text(json.dumps(frozen_cfg, indent=2), encoding="utf-8")

    summary = {
        "feature_ablation_2fold_oof": ablation_results,
        "vol10_oof_comparison": {
            "M0_FRMC_default": {"runtime_s": round(rt_m0, 3), **{k: v for k, v in ev_m0.items() if k != "blocks"}, "block_vi": {b: m["vi_total"] for b, m in ev_m0["blocks"].items()}},
            "M1_FRMC_RAMA_qKL": {"runtime_s": round(rt_m1, 3), **{k: v for k, v in ev_m1.items() if k != "blocks"}, "block_vi": {b: m["vi_total"] for b, m in ev_m1["blocks"].items()}},
            "M2_Waterz_Mean": {"runtime_s": round(m2_grid[m2_thr][2], 3), **{k: v for k, v in m2_grid[m2_thr][1].items() if k != "blocks"}, "block_vi": {b: m["vi_total"] for b, m in m2_grid[m2_thr][1]["blocks"].items()}},
            "M3_MC_physArea_GAEC_KL": {"runtime_s": round(rt_m3, 3), **{k: v for k, v in ev_m3.items() if k != "blocks"}, "block_vi": {b: m["vi_total"] for b, m in ev_m3["blocks"].items()}},
            "M4_MC_physArea_RAMA_qKL": {"runtime_s": round(rt_m4, 3), **{k: v for k, v in ev_m4.items() if k != "blocks"}, "block_vi": {b: m["vi_total"] for b, m in ev_m4["blocks"].items()}},
            "M5_P0_Learned_GAEC_KL": {"runtime_s": round(rt_m5, 3), **{k: v for k, v in ev_m5.items() if k != "blocks"}, "block_vi": {b: m["vi_total"] for b, m in ev_m5["blocks"].items()}},
            "M6_P0_Learned_RAMA_qKL": {"runtime_s": round(rt_m6, 3), **{k: v for k, v in ev_m6.items() if k != "blocks"}, "block_vi": {b: m["vi_total"] for b, m in ev_m6["blocks"].items()}},
            "M7_P0_Learned_WaterzMean": {"runtime_s": round(rt_m7, 3), **{k: v for k, v in ev_m7.items() if k != "blocks"}, "block_vi": {b: m["vi_total"] for b, m in ev_m7["blocks"].items()}},
        },
        "counterfactual_membrane_bridge_audit": cf_audit,
        "frozen_config": frozen_cfg,
        "final_fit_seconds": round(fit_s, 2),
        "wall_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "vol10_p0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[6/6] Done! vol10 P0 CV & frozen models saved in {summary['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
