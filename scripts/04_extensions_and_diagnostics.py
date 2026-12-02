#!/usr/bin/env python3
"""Step 4 of vol10 B1-B8 postprocessing benchmark:
1. Complete edge-of-grid sweeps that had not yet turned upward on Val:
   - B7_MALA_SingleLinkage: thr 0.55..0.85
   - C2_Superpixel_MWS_LogOdds: beta 0.10, 0.15, 0.20
   - A4a_MC_global_sqrt: beta 0.15, 0.20 (+ RAMA_PD+_qKL)
   - A8_MC_physical_area (XY face 320 nm^2 = 5x Z face 64 nm^2) & A9_MC_median_norm_zxy (RAMA_PD+_qKL)
2. Quantitative error diagnosis on Test (Z:[230, 396)) and Full (B1-B8):
   - Compare top merge & split errors of FRMC_default, RAMA_PD+_qKL, Waterz-Mean, and MWS_LogOdds
   - Quantify how many cross-GT-instance false-merge edges pass through low-bound/thick-membrane regions
     vs direct thin-membrane gaps vs Z-edges vs XY-edges!
3. Export compact visualization slices (Z=150, Z=308 myelin, Z=380 thick sheath) for side-by-side figures!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import elf.segmentation.clustering as cl
import elf.segmentation.multicut as mc
import numpy as np

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
import rama_py  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
RAG_DIR = ROOT / "shared_rag"
RES_DIR = ROOT / "results_shared_rag"
LBL_DIR = RES_DIR / "saved_node_labels"
OUT_DIR = ROOT / "diagnostics"


def ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def eval_from_contingency(frag_ids, gt_ids, counts, node_labels) -> dict:
    pred_ids = ro(node_labels[frag_ids].astype(np.uint64, copy=True))
    u_pred, inv_p = np.unique(pred_ids, return_inverse=True)
    u_gt, inv_g = np.unique(gt_ids, return_inverse=True)
    n_p, n_g = len(u_pred), len(u_gt)
    keys = ro(inv_p.astype(np.uint64) * np.uint64(n_g) + inv_g.astype(np.uint64))
    order = np.argsort(keys)
    keys, c_sorted = ro(keys[order]), ro(counts[order])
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
    precision = sum_pij2 / float(np.sum(b_p * b_p))
    recall = sum_pij2 / float(np.sum(a_g * a_g))
    fscore = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    are = 1.0 - fscore
    return {
        "pred_instances": int(n_p),
        "vi_split": vi_split,
        "vi_merge": vi_merge,
        "vi_total": vi_total,
        "arand": are,
        "rand_precision": precision,
        "rand_recall": recall,
        "cremi": float(np.sqrt(max(0.0, are) * max(0.0, vi_total))),
    }


def run_mws_safe(n_nodes: int, uv_ids: np.ndarray, signed_weights: np.ndarray):
    t0 = time.time()
    sw = ro(np.asarray(signed_weights, dtype=np.float32))
    att_mask = ro(sw >= 0.0)
    mut_mask = ro(sw < 0.0)
    att_graph = bic.graph.UndirectedGraph.from_edges(n_nodes, uv_ids[att_mask])
    labels = bic.graph.mutex_watershed.mutex_watershed_clustering(
        att_graph, sw[att_mask], uv_ids[mut_mask], -sw[mut_mask]
    )
    return ro(np.asarray(labels, dtype=np.uint64)), time.time() - t0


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
    n_q = int(dense.max()) + 1
    qu, qv = dense[uv[:, 0]].astype(np.uint64), dense[uv[:, 1]].astype(np.uint64)
    mask = ro(qu != qv)
    if np.any(mask):
        a = np.minimum(qu[mask], qv[mask])
        b = np.maximum(qu[mask], qv[mask])
        keys = ro(a * np.uint64(n_q) + b)
        order = np.argsort(keys)
        keys, c_ord = ro(keys[order]), ro(costs_f64[mask][order])
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
        uk = ro(keys[starts])
        q_costs = ro(np.add.reduceat(c_ord, starts))
        q_uv = np.column_stack((uk // np.uint64(n_q), uk % np.uint64(n_q))).astype(np.uint64)
        q_graph = bic.graph.UndirectedGraph.from_edges(n_q, q_uv)
        q_obj = bic.graph.multicut.MulticutObjective(q_graph, q_costs)
        q_lbl = np.asarray(bic.graph.multicut.KernighanLinMulticut().optimize(q_obj), dtype=np.uint64)
        lbl = q_lbl[dense]
    return ro(lbl), time.time() - t0


def diagnose_errors(
    name: str,
    node_labels: np.ndarray,
    uv_ids: np.ndarray,
    is_z_edge: np.ndarray,
    bprob_mean: np.ndarray,
    aff_size: np.ndarray,
    node_mean_bound: np.ndarray,
    node_gt_maj: np.ndarray,
    node_gt_purity: np.ndarray,
    node_in_gt: np.ndarray,
) -> dict:
    """Decompose false-merge and false-split RAG edges inside the GT region."""
    u, v = uv_ids[:, 0], uv_ids[:, 1]
    both_gt = ro(node_in_gt[u] & node_in_gt[v] & (node_gt_maj[u] > 0) & (node_gt_maj[v] > 0))
    same_gt = ro(both_gt & (node_gt_maj[u] == node_gt_maj[v]))
    diff_gt = ro(both_gt & (node_gt_maj[u] != node_gt_maj[v]))

    pred_same = ro(node_labels[u] == node_labels[v])
    # Direct false-merge edges: adjacent fragments with different majority GT merged into same pred instance
    fm_edge = ro(diff_gt & pred_same)
    # Direct false-split edges: adjacent fragments with same majority GT cut into different pred instances
    fs_edge = ro(same_gt & (~pred_same))

    # Indirect / membrane-bridge check: among ALL pairs of fragments with different majority GT
    # that ended up in the SAME predicted instance, check if there is a pure-membrane fragment (node_mean_bound < 0.5
    # or node_gt_maj == 0) in that predicted instance bridging them!
    def edge_breakdown(mask: np.ndarray) -> dict:
        n = int(np.count_nonzero(mask))
        if n == 0:
            return {"count": 0}
        nz = int(np.count_nonzero(mask & is_z_edge))
        nxy = n - nz
        low_b_end = int(np.count_nonzero(mask & ((node_mean_bound[u] < 0.5) | (node_mean_bound[v] < 0.5))))
        impure_end = int(np.count_nonzero(mask & ((node_gt_purity[u] < 0.8) | (node_gt_purity[v] < 0.8))))
        return {
            "count": n,
            "z_edges": nz,
            "z_frac": round(nz / n, 4),
            "xy_edges": nxy,
            "xy_frac": round(nxy / n, 4),
            "low_bound_endpoint_edges": low_b_end,
            "low_bound_endpoint_frac": round(low_b_end / n, 4),
            "impure_frag_endpoint_edges": impure_end,
            "impure_frag_endpoint_frac": round(impure_end / n, 4),
            "mean_bprob": round(float(bprob_mean[mask].mean()), 4),
            "median_edge_size": float(np.median(aff_size[mask])),
        }

    # Check membrane-only fragments (gt_maj == 0 inside GT region, i.e., sitting purely inside GT=0 membrane/myelin)
    # that touch >= 2 different GT instances and got merged into the same pred instance!
    mem_only_nodes = ro((node_gt_maj == 0) & (node_mean_bound < 0.7))
    # Edges connecting a mem_only_node to a gt>0 node that were NOT cut
    bridge_edge = ro(pred_same & ((mem_only_nodes[u] & (node_gt_maj[v] > 0)) | (mem_only_nodes[v] & (node_gt_maj[u] > 0))))
    # Count how many mem_only_nodes connect >= 2 distinct GT IDs in the SAME predicted instance
    mem_node_to_gts: dict[int, set[int]] = {}
    be_idx = np.flatnonzero(bridge_edge)
    for e in be_idx:
        a, b = int(u[e]), int(v[e])
        if mem_only_nodes[a]:
            mem_node_to_gts.setdefault(a, set()).add(int(node_gt_maj[b]))
        else:
            mem_node_to_gts.setdefault(b, set()).add(int(node_gt_maj[a]))
    active_bridge_nodes = sum(1 for s in mem_node_to_gts.values() if len(s) >= 2)

    return {
        "method": name,
        "direct_false_merge_edges": edge_breakdown(fm_edge),
        "direct_false_split_edges": edge_breakdown(fs_edge),
        "membrane_only_bridge_nodes_linking_2plus_gt": int(active_bridge_nodes),
        "total_membrane_only_nodes_merged_with_any_gt": len(mem_node_to_gts),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    uv_ids = ro(np.load(RAG_DIR / "uv_ids.npy"))
    aff_feats = ro(np.load(RAG_DIR / "aff_feats.npy"))
    is_z_edge = ro(np.load(RAG_DIR / "is_z_edge.npy"))
    nstats = np.load(RAG_DIR / "node_stats.npz")
    node_voxels = ro(nstats["node_voxels"])
    node_mean_bound = ro(nstats["node_mean_bound"])
    n_nodes = len(node_voxels)
    bprob_mean = ro(aff_feats[:, 0].astype(np.float64))
    aff_size = ro(aff_feats[:, 11].astype(np.float64))
    z_idx = ro(np.flatnonzero(is_z_edge))
    xy_idx = ro(np.flatnonzero(~is_z_edge))
    graph = bic.graph.UndirectedGraph.from_edges(n_nodes, uv_ids)

    cont = np.load(RAG_DIR / "contingencies.npz")
    val_c = (ro(cont["val_f"]), ro(cont["val_g"]), ro(cont["val_c"]))
    tst_c = (ro(cont["tst_f"]), ro(cont["tst_g"]), ro(cont["tst_c"]))
    ful_c = (ro(cont["ful_f"]), ro(cont["ful_g"]), ro(cont["ful_c"]))
    giant_ids = list(int(x) for x in cont["giant_gt_ids"])
    m_neu = ~np.isin(ful_c[1], giant_ids)
    neu_c = (ro(ful_c[0][m_neu]), ro(ful_c[1][m_neu]), ro(ful_c[2][m_neu]))

    def eval_all(nl):
        return {
            "val": eval_from_contingency(*val_c, nl),
            "test": eval_from_contingency(*tst_c, nl),
            "full": eval_from_contingency(*ful_c, nl),
            "neurite_full": eval_from_contingency(*neu_c, nl),
        }

    ext_runs = []

    def add_ext(fam, name, params, nl, rt, save_tag=None):
        m = eval_all(nl)
        ext_runs.append({"family": fam, "name": name, "params": params, "runtime_s": round(rt, 3), "metrics": m})
        v, t, n_ = m["val"], m["test"], m["neurite_full"]
        print(f"  [{fam}] {name:34s} | VAL VI={v['vi_total']:.4f} (S={v['vi_split']:.3f}/M={v['vi_merge']:.3f}) | TST VI={t['vi_total']:.4f} (S={t['vi_split']:.3f}/M={t['vi_merge']:.3f}) ARE={t['arand']:.4f} | NEU VI={n_['vi_total']:.4f} | {rt:.2f}s", flush=True)
        if save_tag:
            np.save(LBL_DIR / f"{save_tag}.npy", nl.astype(np.uint32))

    print("=== 1. EXTENDING EDGE-OF-GRID SWEEPS ===", flush=True)
    # 1a. Extend MALA SingleLinkage 0.55..0.85
    for thr in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
        t1 = time.time()
        nl = ro(np.asarray(cl.mala_clustering(graph, bprob_mean, aff_size, threshold=thr), dtype=np.uint64))
        add_ext("B7_MALA_SingleLinkage_ext", f"MALA_SL_t{thr:.2f}", {"thr_bprob": thr}, nl, time.time() - t1)

    # 1b. Extend MWS LogOdds down to 0.10, 0.15, 0.20
    for beta in [0.10, 0.15, 0.20]:
        c_lo = ro(mc.transform_probabilities_to_costs(bprob_mean, beta=beta, edge_sizes=None))
        nl, rt = run_mws_safe(n_nodes, uv_ids, c_lo)
        add_ext("C2_MWS_LogOdds_ext", f"MWS_logodds_b{beta:.2f}", {"beta": beta}, nl, rt,
                save_tag="C2_MWS_logodds_b0.20" if beta == 0.20 else None)

    # 1c. Extend MC_global_sqrt to 0.15, 0.20, 0.25 with RAMA_PD+_qKL (~3s each!)
    for beta in [0.15, 0.20, 0.25, 0.30]:
        c = ro(mc.transform_probabilities_to_costs(bprob_mean, beta=beta, edge_sizes=aff_size, weighting_exponent=0.5))
        nl, rt = rama_qkl(uv_ids, c)
        add_ext("A4a_MC_global_sqrt_RAMA", f"MC_sqrt_RAMA_b{beta:.2f}", {"beta": beta, "exp": 0.5, "solver": "RAMA_PD++qKL"},
                nl, rt, save_tag="A4a_best_MC_sqrt_RAMA" if beta == 0.25 else None)

    # 1d. Physical surface-area weighted Multicut (1 XY face = 320 nm^2 = 5x Z face 64 nm^2)
    phys_area = np.where(is_z_edge, aff_size * 1.0, aff_size * 5.0)
    phys_area = ro(phys_area)
    for exp in [1.0, 0.5]:
        for beta in [0.15, 0.20, 0.25, 0.30, 0.35]:
            c = ro(mc.transform_probabilities_to_costs(bprob_mean, beta=beta, edge_sizes=phys_area, weighting_exponent=exp))
            nl, rt = rama_qkl(uv_ids, c)
            add_ext(f"A8_MC_physArea_e{exp:.1f}", f"MC_physArea_e{exp:.1f}_b{beta:.2f}",
                    {"beta": beta, "weight": "phys_area_5to1", "exp": exp, "solver": "RAMA_PD++qKL"}, nl, rt)

    # 1e. Median-normalized Z/XY Multicut (avoids 245x soma-outlier max distortion!)
    z_med = float(np.median(aff_size[z_idx]))
    xy_med = float(np.median(aff_size[xy_idx]))
    med_norm_size = ro(np.where(is_z_edge, aff_size / z_med, aff_size / xy_med))
    for exp in [1.0, 0.5]:
        for beta in [0.15, 0.20, 0.25, 0.30, 0.35]:
            p_clip = 0.998 * bprob_mean + 0.001
            lo = np.log((1.0 - p_clip) / p_clip) + np.log((1.0 - beta) / beta)
            w = med_norm_size if exp == 1.0 else np.sqrt(med_norm_size)
            c = ro(lo * (w / float(w.max())))
            nl, rt = rama_qkl(uv_ids, c)
            add_ext(f"A9_MC_medNormZXY_e{exp:.1f}", f"MC_medNormZXY_e{exp:.1f}_b{beta:.2f}",
                    {"beta": beta, "weight": "zxy_median_norm", "exp": exp, "solver": "RAMA_PD++qKL"}, nl, rt)

    print("\n=== 2. ERROR DECOMPOSITION & MEMBRANE-BRIDGE DIAGNOSTICS ===", flush=True)
    # Compute majority GT ID and purity for each fragment (over full GT)
    ff, fg, fc = ful_c
    neg_fc = -fc
    order = np.lexsort((neg_fc, ff))
    fo, go, co = ro(ff[order]), ro(fg[order]), ro(fc[order])
    first = np.r_[0, np.flatnonzero(fo[1:] != fo[:-1]) + 1]
    node_gt_maj = np.zeros(n_nodes, dtype=np.uint32)
    node_gt_maj[fo[first]] = go[first]
    node_gt_top_cnt = np.zeros(n_nodes, dtype=np.int64)
    node_gt_top_cnt[fo[first]] = co[first]
    node_gt_tot_cnt = np.bincount(ff, weights=fc, minlength=n_nodes)
    node_gt_purity = ro((node_gt_top_cnt / np.maximum(node_gt_tot_cnt, 1)).astype(np.float32))
    node_gt_maj = ro(node_gt_maj)
    # Mark which fragments intersect the GT bounding box (including GT=0 membrane fragments inside GT bbox!)
    ws_gt = np.load(RAG_DIR / "watershed.npy", mmap_mode="r")[32:364, 128:1634, 128:1594]
    in_gt_ids = np.unique(ws_gt)
    node_in_gt = np.zeros(n_nodes, dtype=bool)
    node_in_gt[in_gt_ids] = True
    node_in_gt = ro(node_in_gt)

    diag_targets = [
        ("FRMC_default (GAEC+KL, b=0.25)", LBL_DIR / "A1_FRMC_default.npy"),
        ("RAMA_PD+_qKL (FRMC cost, b=0.25)", LBL_DIR / "A_best_MC_RAMA_qKL.npy"),
        ("MC_global_sqrt (RAMA_qKL, b=0.25)", LBL_DIR / "A4a_best_MC_sqrt_RAMA.npy"),
        ("Waterz-Mean / GASP-AvgW (t=0.70)", LBL_DIR / "B1_best_Waterz_Mean.npy"),
        ("GASP-Avg Unweighted (t=0.80)", LBL_DIR / "B2_best_GASP_AvgU.npy"),
        ("MWS LogOdds (b=0.20)", LBL_DIR / "C2_MWS_logodds_b0.20.npy"),
        ("Superpixel MWS Linear (t=0.60)", LBL_DIR / "C1_best_MWS.npy"),
    ]
    diags = []
    for label_name, path in diag_targets:
        if not path.exists():
            continue
        nl = ro(np.load(path).astype(np.uint64))
        d = diagnose_errors(
            label_name, nl, uv_ids, is_z_edge, bprob_mean, aff_size,
            node_mean_bound, node_gt_maj, node_gt_purity, node_in_gt
        )
        diags.append(d)
        fm, fs = d["direct_false_merge_edges"], d["direct_false_split_edges"]
        print(
            f"  {label_name:36s} | FM={fm['count']:6d} (z={100*fm['z_frac']:.1f}%, lowB={100*fm['low_bound_endpoint_frac']:.1f}%) "
            f"| FS={fs['count']:6d} (z={100*fs['z_frac']:.1f}%, lowB={100*fs['low_bound_endpoint_frac']:.1f}%) "
            f"| memOnlyBridges={d['membrane_only_bridge_nodes_linking_2plus_gt']}",
            flush=True,
        )

    print("\n=== 3. EXPORTING REPRESENTATIVE COMPARISON SLICES FOR VISUALIZATION ===", flush=True)
    # Save compact 2D slices at global Z=150 (Val), Z=308 (Test myelin), Z=380 (Test thick sheath)
    gt_roi = np.load(RAG_DIR / "gt_roi.npy", mmap_mode="r")
    ws_full = np.load(RAG_DIR / "watershed.npy", mmap_mode="r")
    vis_zs_global = [150, 308, 380]
    slice_pack = {}
    for gz in vis_zs_global:
        lz_gt = gz - 64
        lz_roi = gz - 32
        ws_sl = np.asarray(ws_full[lz_roi, 128:1634, 128:1594], dtype=np.uint32)
        slice_pack[f"gt_z{gz}"] = np.asarray(gt_roi[lz_gt], dtype=np.uint32)
        for tag, path in [
            ("frmc", LBL_DIR / "A1_FRMC_default.npy"),
            ("rama", LBL_DIR / "A_best_MC_RAMA_qKL.npy"),
            ("waterz", LBL_DIR / "B1_best_Waterz_Mean.npy"),
            ("mws_lo", LBL_DIR / "C2_MWS_logodds_b0.20.npy"),
        ]:
            if path.exists():
                nl = np.load(path).astype(np.uint32)
                slice_pack[f"{tag}_z{gz}"] = nl[ws_sl]
    np.savez_compressed(OUT_DIR / "comparison_slices.npz", **slice_pack)

    out_payload = {
        "extensions": ext_runs,
        "error_diagnostics": diags,
        "wall_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "extensions_and_diagnostics.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[done] extensions & diagnostics finished in {out_payload['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
