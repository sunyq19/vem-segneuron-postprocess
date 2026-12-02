#!/usr/bin/env python3
"""Part 1: Fair Matched-Space Baselines & Calibration-vs-Ranking Decomposition.
- Trains / selects ALL models & hyperparameters strictly on vol10 (2-fold spatial CV for learned/calibrated models).
- Uses the EXACT SAME matched search space across Raw, DirBeta, 1D Z/XY Isotonic, RF (F1_aff12), and HGBDT (F1_aff12).
- Saves reusable vol11_shared_rag/ cache on disk for Part 2 error attribution.
- Evaluates every frozen configuration on vol11 (B1-B8) with paired bootstrap 95% CIs, exact permutation p-values,
  3x median timing, and cross-volume edge calibration/ranking metrics.
"""
from __future__ import annotations

import concurrent.futures as futures
import json
import pickle
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import elf.segmentation.features as feats
import elf.segmentation.gasp as gasp
import elf.segmentation.multicut as mc
import elf.segmentation.watershed as ws
import h5py
import numpy as np
import tifffile
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
import p0_features as pf  # noqa: E402
import rama_py  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
V10_RAG = ROOT / "shared_rag"
V11_RAG = ROOT / "vol11_shared_rag"
OUT_DIR = ROOT / "diag_part1_fair_baselines"
VOL11_H5 = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol11_B1-B8_official_segneuron_pad32_128_128/vol11_roi_official_segneuron_predictions.h5")
VOL11_RAW = Path("/mnt/sda/yaqi/40_gt/wk_dataset/raw/vol11.tif")
VOL11_GT_DIR = ROOT / "vol11_gt"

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


def prob_to_cost(probs: np.ndarray, beta: float | np.ndarray, weights: np.ndarray | None, exp: float) -> np.ndarray:
    p = ro(0.998 * np.clip(probs.astype(np.float64), 0.0, 1.0) + 0.001)
    if np.ndim(beta) == 0:
        bias = float(np.log((1.0 - float(beta)) / float(beta)))
    else:
        b = ro(np.asarray(beta, dtype=np.float64))
        bias = ro(np.log((1.0 - b) / b))
    c = ro(np.log((1.0 - p) / p) + bias)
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


def gaec_kl(graph, costs_f64: np.ndarray) -> tuple[np.ndarray, float]:
    t0 = time.time()
    lbl = ro(np.asarray(mc.multicut_kernighan_lin(graph, costs_f64), dtype=np.uint64))
    return lbl, time.time() - t0


def waterz_mean(graph, probs: np.ndarray, thr: float, edge_sizes: np.ndarray | None) -> tuple[np.ndarray, float]:
    res = gasp.run_GASP(graph, thr - probs, linkage_criteria="mean", edge_sizes=edge_sizes)
    return ro(np.asarray(res[0], dtype=np.uint64)), float(res[1])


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


def make_f1_matrix(aff_feats: np.ndarray) -> np.ndarray:
    X = np.empty((len(aff_feats), 12), dtype=np.float32)
    X[:, :11] = aff_feats[:, :11]
    X[:, 11] = np.log1p(aff_feats[:, 11])
    return ro(X)


def make_hgb() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300, max_depth=8, learning_rate=0.06, min_samples_leaf=50,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=20, random_state=42,
    )


def make_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200, max_depth=16, min_samples_leaf=20,
        n_jobs=16, random_state=42,
    )


def build_or_load_vol11_rag() -> dict:
    V11_RAG.mkdir(parents=True, exist_ok=True)
    marker = V11_RAG / "summary.json"
    if marker.exists():
        print("  [vol11] loading cached vol11_shared_rag/", flush=True)
        ns_npz = np.load(V11_RAG / "node_stats.npz")
        return {
            "watershed": np.load(V11_RAG / "watershed.npy", mmap_mode="r"),
            "uv_ids": ro(np.load(V11_RAG / "uv_ids.npy")),
            "aff_feats": ro(np.load(V11_RAG / "aff_feats.npy")),
            "is_z_edge": ro(np.load(V11_RAG / "is_z_edge.npy")),
            "slice_of_node": ro(np.load(V11_RAG / "slice_of_node.npy")),
            "node_stats": {k: ro(ns_npz[k]) for k in ns_npz.files},
        }
    print("  [vol11] building and caching vol11_shared_rag/...", flush=True)
    with h5py.File(VOL11_H5, "r") as f:
        affs_u8 = f["affs"][:]
        bound_u8 = f["bound"][:]
    Z, Y, X = bound_u8.shape
    restricted_u8 = np.minimum(affs_u8, bound_u8[None])
    inv_aff = ro((255 - restricted_u8).astype(np.float32) / 255.0)
    del restricted_u8, affs_u8, bound_u8
    boundary_xy = ro(np.maximum(inv_aff[1], inv_aff[2]))

    def ws_slice(z: int):
        wsz, _ = ws.distance_transform_watershed(boundary_xy[z], threshold=0.25, sigma_seeds=2.0)
        wsz = np.asarray(wsz, dtype=np.uint32)
        u, inv = np.unique(wsz, return_inverse=True)
        return z, inv.reshape(wsz.shape).astype(np.uint32), len(u)

    watershed = np.empty((Z, Y, X), dtype=np.uint32)
    res_ws = [None] * Z
    with futures.ThreadPoolExecutor(max_workers=16) as pool:
        for z, wsz, cnt in pool.map(ws_slice, range(Z)):
            res_ws[z] = (wsz, cnt)
    offset = 0
    sl_chunks = []
    for z in range(Z):
        wsz, cnt = res_ws[z]
        watershed[z] = wsz + np.uint32(offset)
        sl_chunks.append(np.full(cnt, z, dtype=np.uint16))
        offset += cnt
        res_ws[z] = None
    n_nodes = int(offset)
    slice_of_node = ro(np.concatenate(sl_chunks))
    rag = feats.compute_rag(watershed, n_threads=16)
    uv_ids = ro(np.asarray(rag.uv_ids(), dtype=np.uint64))
    aff_feats = ro(np.asarray(feats.compute_affinity_features(rag, watershed, inv_aff, [[-1, 0, 0], [0, -1, 0], [0, 0, -1]], n_threads=16), dtype=np.float32))
    is_z_edge = ro(slice_of_node[uv_ids[:, 0]] != slice_of_node[uv_ids[:, 1]])
    node_stats = pf.compute_extended_node_stats(watershed, VOL11_RAW, VOL11_H5, ((0, 316), (0, 1192), (0, 1192)), n_nodes)

    np.save(V11_RAG / "watershed.npy", watershed)
    np.save(V11_RAG / "uv_ids.npy", uv_ids)
    np.save(V11_RAG / "aff_feats.npy", aff_feats)
    np.save(V11_RAG / "is_z_edge.npy", is_z_edge)
    np.save(V11_RAG / "slice_of_node.npy", slice_of_node)
    np.savez(V11_RAG / "node_stats.npz", **node_stats)
    marker.write_text(json.dumps({"n_nodes": n_nodes, "n_edges": int(len(uv_ids))}, indent=2))
    return {
        "watershed": watershed,
        "uv_ids": uv_ids,
        "aff_feats": aff_feats,
        "is_z_edge": is_z_edge,
        "slice_of_node": slice_of_node,
        "node_stats": node_stats,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("[1/5] Loading vol10 shared RAG & building vol10 2-fold OOF probabilities (Raw / Iso1D / RF / HGB)...", flush=True)
    ws10 = np.load(V10_RAG / "watershed.npy", mmap_mode="r")
    uv10 = ro(np.load(V10_RAG / "uv_ids.npy"))
    af10 = ro(np.load(V10_RAG / "aff_feats.npy"))
    iz10 = ro(np.load(V10_RAG / "is_z_edge.npy"))
    sl10 = ro(np.load(V10_RAG / "slice_of_node.npy"))
    gt10 = np.load(V10_RAG / "gt_roi.npy")
    ns10_npz = np.load(ROOT / "p0_vol10/vol10_p0_node_stats_v2.npz")
    ns10_area = ro(ns10_npz["node_area"])
    n_nodes10, n_edges10 = len(sl10), len(uv10)
    g10 = bic.graph.UndirectedGraph.from_edges(n_nodes10, uv10)

    ws10_gt = ws10[32:364, 128:1634, 128:1594]
    v10_blocks = {
        b: build_contingency(ws10_gt[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128],
                             gt10[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128])
        for b, (z0, z1), (y0, y1), (x0, x1) in VOL10_BLOCKS
    }

    cont10 = np.load(V10_RAG / "contingencies.npz")
    ff, fg, fc = ro(cont10["ful_f"]), ro(cont10["ful_g"]), ro(cont10["ful_c"])
    order = ro(np.lexsort((-fc, ff)))
    fo, go, co = ro(ff[order]), ro(fg[order]), ro(fc[order])
    first = ro(np.r_[0, np.flatnonzero(fo[1:] != fo[:-1]) + 1])
    maj10 = np.zeros(n_nodes10, dtype=np.uint32); maj10[fo[first]] = go[first]; maj10 = ro(maj10)
    top10 = np.zeros(n_nodes10, dtype=np.int64); top10[fo[first]] = co[first]; top10 = ro(top10)
    tot10 = ro(np.bincount(ff, weights=fc, minlength=n_nodes10))
    nval10 = ro((maj10 > 0) & ((top10 / np.maximum(tot10, 1)) >= 0.80) & ((tot10 / np.maximum(ns10_area, 1)) >= 0.50))

    u10, v10 = ro(uv10[:, 0]), ro(uv10[:, 1])
    ev10 = ro(nval10[u10] & nval10[v10])
    y10 = ro((maj10[u10] != maj10[v10]).astype(np.uint8))
    su10, sv10 = ro(sl10[u10]), ro(sl10[v10])
    ef0_10 = ro((su10 >= 32) & (su10 < 198) & (sv10 >= 32) & (sv10 < 198))
    ef1_10 = ro((su10 >= 198) & (su10 < 364) & (sv10 >= 198) & (sv10 < 364))

    z10_idx = ro(np.flatnonzero(iz10))
    xy10_idx = ro(np.flatnonzero(~iz10))
    raw10 = ro(af10[:, 0].astype(np.float64))
    cnt10 = ro(af10[:, 11].astype(np.float64))
    phys10 = ro(np.where(iz10, cnt10 * 1.0, cnt10 * 5.0))
    X10_f1 = make_f1_matrix(af10)

    def fit_oof_and_final(kind: str):
        t_k = time.time()
        oof = np.zeros(n_edges10, dtype=np.float64)
        final_models = {}
        for etype, eidx in [("Z", z10_idx), ("XY", xy10_idx)]:
            ev = ro(ev10[eidx])
            f0 = ro(ef0_10[eidx])
            f1 = ro(ef1_10[eidx])
            yt = ro(y10[eidx])
            m0, m1 = ro(ev & f0), ro(ev & f1)
            if kind == "iso1d":
                s_all = ro(raw10[eidx])
                c0 = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(s_all[m0], yt[m0])
                p0 = c0.predict(s_all)
                c1 = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(s_all[m1], yt[m1])
                p1 = c1.predict(s_all)
                cf = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(s_all[ev], yt[ev])
            else:
                X_all = ro(X10_f1[eidx])
                mk = make_rf if kind == "rf" else make_hgb
                c0 = mk().fit(X_all[m0], yt[m0]); p0 = c0.predict_proba(X_all)[:, 1]
                c1 = mk().fit(X_all[m1], yt[m1]); p1 = c1.predict_proba(X_all)[:, 1]
                cf = mk().fit(X_all[ev], yt[ev])
            po = 0.5 * (p0 + p1)
            po[f1] = p0[f1]
            po[f0] = p1[f0]
            oof[eidx] = po
            final_models[etype] = cf
        print(f"  [{kind:6s}] OOF + final vol10 fit done in {time.time() - t_k:.2f}s", flush=True)
        return ro(oof), final_models

    oof_iso, mod_iso = fit_oof_and_final("iso1d")
    oof_rf, mod_rf = fit_oof_and_final("rf")
    oof_hgb, mod_hgb = fit_oof_and_final("hgb")

    print("\n[2/5] Matched-space hyperparameter search strictly on vol10 B1-B8 mean VI...", flush=True)
    w_map10 = {"phys_area": phys10, "contact": cnt10, "unweighted": None}
    beta_grid = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    thr_grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]

    def search_mc_matched(probs10: np.ndarray, tag: str) -> dict:
        best = None
        for wmode, warr in w_map10.items():
            exps = [0.0] if warr is None else [1.0, 0.5]
            for exp in exps:
                for beta in beta_grid:
                    c = prob_to_cost(probs10, beta, warr, exp)
                    nl, _ = rama_qkl(uv10, c)
                    ev = eval_blocks(v10_blocks, nl)
                    if best is None or ev["mean_vi"] < best["vol10_rama_vi"]:
                        best = {"weight": wmode, "exp": exp, "beta": beta, "vol10_rama_vi": ev["mean_vi"], "vol10_split": ev["mean_split"], "vol10_merge": ev["mean_merge"]}
        print(f"  [MC matched {tag:10s}] best={best['weight']}, e={best['exp']}, b={best['beta']:.2f} -> vol10 OOF VI={best['vol10_rama_vi']:.4f} (S={best['vol10_split']:.3f}/M={best['vol10_merge']:.3f})", flush=True)
        return best

    def search_mc_dirbeta(probs10: np.ndarray) -> dict:
        best = None
        bz_coarse = [0.15, 0.20, 0.25, 0.35, 0.50]
        bxy_coarse = [0.15, 0.20, 0.25, 0.35, 0.50]
        for wmode, warr in w_map10.items():
            exps = [0.0] if warr is None else [1.0, 0.5]
            for exp in exps:
                for bz in bz_coarse:
                    for bxy in bxy_coarse:
                        b_arr = ro(np.where(iz10, bz, bxy))
                        c = prob_to_cost(probs10, b_arr, warr, exp)
                        nl, _ = rama_qkl(uv10, c)
                        ev = eval_blocks(v10_blocks, nl)
                        if best is None or ev["mean_vi"] < best["vol10_rama_vi"]:
                            best = {"weight": wmode, "exp": exp, "beta_z": bz, "beta_xy": bxy, "vol10_rama_vi": ev["mean_vi"], "vol10_split": ev["mean_split"], "vol10_merge": ev["mean_merge"]}
        # Fine local grid (+-0.05) around best weight/exp
        warr_b = w_map10[best["weight"]]
        bz0, bxy0 = best["beta_z"], best["beta_xy"]
        for dz in [-0.05, 0.0, 0.05]:
            for dxy in [-0.05, 0.0, 0.05]:
                bz, bxy = round(bz0 + dz, 2), round(bxy0 + dxy, 2)
                if not (0.05 <= bz <= 0.85 and 0.05 <= bxy <= 0.85):
                    continue
                b_arr = ro(np.where(iz10, bz, bxy))
                c = prob_to_cost(probs10, b_arr, warr_b, best["exp"])
                nl, _ = rama_qkl(uv10, c)
                ev = eval_blocks(v10_blocks, nl)
                if ev["mean_vi"] < best["vol10_rama_vi"]:
                    best = {"weight": best["weight"], "exp": best["exp"], "beta_z": bz, "beta_xy": bxy, "vol10_rama_vi": ev["mean_vi"], "vol10_split": ev["mean_split"], "vol10_merge": ev["mean_merge"]}
        print(f"  [MC DirBeta Raw      ] best={best['weight']}, e={best['exp']}, bz={best['beta_z']:.2f}, bxy={best['beta_xy']:.2f} -> vol10 VI={best['vol10_rama_vi']:.4f}", flush=True)
        return best

    def search_waterz_matched(probs10: np.ndarray, tag: str, allowed_weights: list[str] | None = None) -> dict:
        best = None
        w_keys = allowed_weights or ["phys_area", "contact", "unweighted"]
        for wmode in w_keys:
            warr = w_map10[wmode]
            for thr in thr_grid:
                nl, _ = waterz_mean(g10, probs10, thr, warr)
                ev = eval_blocks(v10_blocks, nl)
                if best is None or ev["mean_vi"] < best["vol10_vi"]:
                    best = {"weight": wmode, "thr": thr, "vol10_vi": ev["mean_vi"], "vol10_split": ev["mean_split"], "vol10_merge": ev["mean_merge"]}
        print(f"  [WZ matched {tag:12s}] best={best['weight']}, thr={best['thr']:.2f} -> vol10 OOF VI={best['vol10_vi']:.4f} (S={best['vol10_split']:.3f}/M={best['vol10_merge']:.3f})", flush=True)
        return best

    cfg_mc_raw = search_mc_matched(raw10, "Raw")
    cfg_mc_dir = search_mc_dirbeta(raw10)
    cfg_mc_iso = search_mc_matched(oof_iso, "Iso1D")
    cfg_mc_rf = search_mc_matched(oof_rf, "RF_F1")
    cfg_mc_hgb = search_mc_matched(oof_hgb, "HGB_F1")

    cfg_wz_raw_phys = search_waterz_matched(raw10, "Raw_phys", ["phys_area"])
    cfg_wz_raw_all = search_waterz_matched(raw10, "Raw_all")
    cfg_wz_iso = search_waterz_matched(oof_iso, "Iso1D")
    cfg_wz_rf = search_waterz_matched(oof_rf, "RF_F1")
    cfg_wz_hgb = search_waterz_matched(oof_hgb, "HGB_F1")

    with (OUT_DIR / "part1_frozen_models.pkl").open("wb") as f:
        pickle.dump({"iso": mod_iso, "rf": mod_rf, "hgb": mod_hgb}, f)

    print("\n[3/5] Loading/building vol11 shared RAG & predicting frozen edge probabilities...", flush=True)
    v11 = build_or_load_vol11_rag()
    ws11, uv11, af11, iz11, sl11, ns11 = v11["watershed"], v11["uv_ids"], v11["aff_feats"], v11["is_z_edge"], v11["slice_of_node"], v11["node_stats"]
    n_nodes11, n_edges11 = len(sl11), len(uv11)
    g11 = bic.graph.UndirectedGraph.from_edges(n_nodes11, uv11)
    z11_idx, xy11_idx = ro(np.flatnonzero(iz11)), ro(np.flatnonzero(~iz11))
    raw11 = ro(af11[:, 0].astype(np.float64))
    cnt11 = ro(af11[:, 11].astype(np.float64))
    phys11 = ro(np.where(iz11, cnt11 * 1.0, cnt11 * 5.0))
    w_map11 = {"phys_area": phys11, "contact": cnt11, "unweighted": None}
    X11_f1 = make_f1_matrix(af11)

    t_p = time.time()
    p11_iso = np.zeros(n_edges11, dtype=np.float64)
    p11_iso[z11_idx] = mod_iso["Z"].predict(raw11[z11_idx])
    p11_iso[xy11_idx] = mod_iso["XY"].predict(raw11[xy11_idx])
    p11_iso = ro(p11_iso); t_iso_pred = time.time() - t_p

    t_p = time.time()
    p11_rf = np.zeros(n_edges11, dtype=np.float64)
    p11_rf[z11_idx] = mod_rf["Z"].predict_proba(X11_f1[z11_idx])[:, 1]
    p11_rf[xy11_idx] = mod_rf["XY"].predict_proba(X11_f1[xy11_idx])[:, 1]
    p11_rf = ro(p11_rf); t_rf_pred = time.time() - t_p

    t_p = time.time()
    p11_hgb = np.zeros(n_edges11, dtype=np.float64)
    p11_hgb[z11_idx] = mod_hgb["Z"].predict_proba(X11_f1[z11_idx])[:, 1]
    p11_hgb[xy11_idx] = mod_hgb["XY"].predict_proba(X11_f1[xy11_idx])[:, 1]
    p11_hgb = ro(p11_hgb); t_hgb_pred = time.time() - t_p

    # Save predicted vol11 probs for Part 2!
    np.savez(OUT_DIR / "vol11_predicted_probs.npz", raw=raw11, iso1d=p11_iso, rf=p11_rf, hgb=p11_hgb)
    np.savez(OUT_DIR / "vol10_oof_probs.npz", raw=raw10, iso1d=oof_iso, rf=oof_rf, hgb=oof_hgb)

    # Load vol11 B1-B8 contingencies & pure-neurite edge transfer labels
    v11_blocks = {}
    ez_y, exy_y = [], []
    ez_p = {k: [] for k in ["raw", "iso1d", "rf", "hgb"]}
    exy_p = {k: [] for k in ["raw", "iso1d", "rf", "hgb"]}
    u11, v11_v = ro(uv11[:, 0]), ro(uv11[:, 1])
    for bname, (z0, z1), (y0, y1), (x0, x1) in VOL11_BLOCKS:
        gt_crop = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint32)
        with tifffile.TiffFile(VOL11_GT_DIR / f"vol11_{bname}_1120.tif") as tf:
            for i, gz in enumerate(range(z0, z1)):
                gt_crop[i] = tf.pages[gz].asarray()[y0:y1, x0:x1]
        bc = build_contingency(ws11[z0:z1, y0:y1, x0:x1], gt_crop)
        v11_blocks[bname] = bc
        bf, bg, bcnt = bc
        bo = ro(np.lexsort((-bcnt, bf)))
        bfo, bgo, bco = ro(bf[bo]), ro(bg[bo]), ro(bcnt[bo])
        bfirst = ro(np.r_[0, np.flatnonzero(bfo[1:] != bfo[:-1]) + 1])
        bmaj = np.zeros(n_nodes11, dtype=np.uint32); bmaj[bfo[bfirst]] = bgo[bfirst]; bmaj = ro(bmaj)
        btop = np.zeros(n_nodes11, dtype=np.int64); btop[bfo[bfirst]] = bco[bfirst]; btop = ro(btop)
        btot = ro(np.bincount(bf, weights=bcnt, minlength=n_nodes11))
        vn = ro((bmaj > 0) & ((btop / np.maximum(btot, 1)) >= 0.80) & ((btot / np.maximum(ns11["node_area"], 1)) >= 0.50))
        ve = ro(vn[u11] & vn[v11_v])
        ez = ro(ve & iz11); exy = ro(ve & (~iz11))
        ez_y.append((bmaj[u11[ez]] != bmaj[v11_v[ez]]).astype(np.uint8))
        exy_y.append((bmaj[u11[exy]] != bmaj[v11_v[exy]]).astype(np.uint8))
        for k, parr in [("raw", raw11), ("iso1d", p11_iso), ("rf", p11_rf), ("hgb", p11_hgb)]:
            ez_p[k].append(parr[ez]); exy_p[k].append(parr[exy])

    zy_all, xyy_all = ro(np.concatenate(ez_y)), ro(np.concatenate(exy_y))
    edge_metrics_v11 = {"Z": {}, "XY": {}}
    for k in ["raw", "iso1d", "rf", "hgb"]:
        edge_metrics_v11["Z"][k] = {m: round(val, 5) for m, val in pf.binary_edge_metrics(zy_all, np.concatenate(ez_p[k])).items()}
        edge_metrics_v11["XY"][k] = {m: round(val, 5) for m, val in pf.binary_edge_metrics(xyy_all, np.concatenate(exy_p[k])).items()}
    print("  vol11 EDGE METRICS (Raw vs Iso1D vs RF vs HGB):", json.dumps(edge_metrics_v11, indent=2), flush=True)

    print("\n[4/5] Evaluating ALL matched-space frozen methods on vol11 (3x median timing)...", flush=True)
    v11_res = {}

    def run_eval(key: str, fn, cfg: dict, pred_s: float = 0.0, n_rep: int = 3):
        ts = []
        ev0 = None
        for r in range(n_rep):
            nl, rt = fn()
            ts.append(rt)
            if r == 0:
                ev0 = eval_blocks(v11_blocks, nl)
        med_t = float(np.median(ts))
        v11_res[key] = {"config": cfg, "pred_s": round(pred_s, 3), "median_solve_s": round(med_t, 3), "eval": ev0}
        print(
            f"  [{key:28s}] VI={ev0['mean_vi']:.4f}±{ev0['std_vi']:.4f} (S={ev0['mean_split']:.3f}/M={ev0['mean_merge']:.3f}) "
            f"ARE={ev0['mean_arand']:.4f} CREMI={ev0['mean_cremi']:.4f} | t={med_t:.2f}s (+{pred_s:.2f}s)",
            flush=True,
        )

    # Reference FRMC_default
    c_frmc = prob_to_cost(raw11, 0.25, cnt11, 1.0)
    run_eval("M0_FRMC_default", lambda: gaec_kl(g11, c_frmc), {"beta": 0.25, "weight": "contact", "exp": 1.0})

    # Matched-space Multicut baselines (both GAEC+KL and RAMA+qKL)
    for prefix, parr, cfg, ps in [
        ("Raw_Matched", raw11, cfg_mc_raw, 0.0),
        ("Iso1D_ZXY", p11_iso, cfg_mc_iso, t_iso_pred),
        ("RF_F1aff12", p11_rf, cfg_mc_rf, t_rf_pred),
        ("HGB_F1aff12", p11_hgb, cfg_mc_hgb, t_hgb_pred),
    ]:
        c = prob_to_cost(parr, cfg["beta"], w_map11[cfg["weight"]], cfg["exp"])
        run_eval(f"MC_{prefix}_GAECKL", lambda c=c: gaec_kl(g11, c), cfg, pred_s=ps)
        run_eval(f"MC_{prefix}_RAMAqKL", lambda c=c: rama_qkl(uv11, c), cfg, pred_s=ps)

    # DirBeta (separate beta_Z, beta_XY) on raw bprob
    b_dir11 = ro(np.where(iz11, cfg_mc_dir["beta_z"], cfg_mc_dir["beta_xy"]))
    c_dir11 = prob_to_cost(raw11, b_dir11, w_map11[cfg_mc_dir["weight"]], cfg_mc_dir["exp"])
    run_eval("MC_Raw_DirBeta_GAECKL", lambda: gaec_kl(g11, c_dir11), cfg_mc_dir)
    run_eval("MC_Raw_DirBeta_RAMAqKL", lambda: rama_qkl(uv11, c_dir11), cfg_mc_dir)

    # Matched-space Waterz-Mean baselines
    run_eval("WZ_Raw_physArea", lambda: waterz_mean(g11, raw11, cfg_wz_raw_phys["thr"], phys11), cfg_wz_raw_phys)
    run_eval("WZ_Raw_Matched", lambda: waterz_mean(g11, raw11, cfg_wz_raw_all["thr"], w_map11[cfg_wz_raw_all["weight"]]), cfg_wz_raw_all)
    run_eval("WZ_Iso1D_ZXY", lambda: waterz_mean(g11, p11_iso, cfg_wz_iso["thr"], w_map11[cfg_wz_iso["weight"]]), cfg_wz_iso, pred_s=t_iso_pred)
    run_eval("WZ_RF_F1aff12", lambda: waterz_mean(g11, p11_rf, cfg_wz_rf["thr"], w_map11[cfg_wz_rf["weight"]]), cfg_wz_rf, pred_s=t_rf_pred)
    run_eval("WZ_HGB_F1aff12", lambda: waterz_mean(g11, p11_hgb, cfg_wz_hgb["thr"], w_map11[cfg_wz_hgb["weight"]]), cfg_wz_hgb, pred_s=t_hgb_pred)

    print("\n[5/5] Critical paired comparisons on vol11 B1-B8 (separating search-space vs calibration vs 12-dim features)...", flush=True)
    bnames = [b[0] for b in VOL11_BLOCKS]
    def bvec(key: str, metric: str = "vi_total") -> np.ndarray:
        return np.array([v11_res[key]["eval"]["blocks"][b][metric] for b in bnames])

    contrasts = [
        ("1_SearchSpace_RawMatched_vs_FRMC (GAEC+KL)", "MC_Raw_Matched_GAECKL", "M0_FRMC_default"),
        ("2_DirBeta_vs_RawMatched (GAEC+KL)", "MC_Raw_DirBeta_GAECKL", "MC_Raw_Matched_GAECKL"),
        ("3_Iso1D_vs_RawMatched (GAEC+KL)", "MC_Iso1D_ZXY_GAECKL", "MC_Raw_Matched_GAECKL"),
        ("4_HGB12_vs_Iso1D (GAEC+KL: pure 12d feat gain)", "MC_HGB_F1aff12_GAECKL", "MC_Iso1D_ZXY_GAECKL"),
        ("5_HGB12_vs_RF12 (GAEC+KL)", "MC_HGB_F1aff12_GAECKL", "MC_RF_F1aff12_GAECKL"),
        ("6_Iso1D_vs_RawMatched (RAMA+qKL)", "MC_Iso1D_ZXY_RAMAqKL", "MC_Raw_Matched_RAMAqKL"),
        ("7_HGB12_vs_Iso1D (RAMA+qKL: pure 12d feat gain)", "MC_HGB_F1aff12_RAMAqKL", "MC_Iso1D_ZXY_RAMAqKL"),
        ("8_Iso1D_vs_RawPhys (Waterz-Mean)", "WZ_Iso1D_ZXY", "WZ_Raw_physArea"),
        ("9_HGB12_vs_Iso1D (Waterz-Mean: pure 12d feat gain)", "WZ_HGB_F1aff12", "WZ_Iso1D_ZXY"),
        ("10_HGB12_vs_RF12 (Waterz-Mean)", "WZ_HGB_F1aff12", "WZ_RF_F1aff12"),
    ]
    paired_out = {}
    for cname, ka, kb in contrasts:
        ps = paired_stats(bvec(ka), bvec(kb))
        pa = paired_stats(bvec(ka, "arand"), bvec(kb, "arand"))
        paired_out[cname] = {"vi": ps, "arand": pa}
        print(
            f"  {cname:50s}: ΔVI={ps['mean_delta']:+.4f} CI=[{ps['ci95_lo']:+.4f},{ps['ci95_hi']:+.4f}] ({ps['blocks_improved']}/8, p={ps['exact_perm_p']:.4f}) | "
            f"ΔARE={pa['mean_delta']:+.4f} ({pa['blocks_improved']}/8, p={pa['exact_perm_p']:.4f})",
            flush=True,
        )

    payload = {
        "vol10_matched_selected_configs": {
            "MC_Raw_Matched": cfg_mc_raw,
            "MC_Raw_DirBeta": cfg_mc_dir,
            "MC_Iso1D_ZXY": cfg_mc_iso,
            "MC_RF_F1aff12": cfg_mc_rf,
            "MC_HGB_F1aff12": cfg_mc_hgb,
            "WZ_Raw_physArea": cfg_wz_raw_phys,
            "WZ_Raw_Matched": cfg_wz_raw_all,
            "WZ_Iso1D_ZXY": cfg_wz_iso,
            "WZ_RF_F1aff12": cfg_wz_rf,
            "WZ_HGB_F1aff12": cfg_wz_hgb,
        },
        "vol11_edge_metrics": edge_metrics_v11,
        "vol11_methods": v11_res,
        "paired_contrasts": paired_out,
        "wall_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "part1_fair_baselines_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[done] Part 1 saved in {payload['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
