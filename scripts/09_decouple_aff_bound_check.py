#!/usr/bin/env python3
"""Step 1 Upstream Check: Does min(aff, bound) destroy valid Z/XY affinity at dark organelles?
Compares on the EXACT SAME 2D watershed + 3D RAG (trained/tuned strictly on vol10 2-fold spatial CV,
evaluated frozen on vol11 B1-B8):
  - D0_Restricted12 : 12d stats of (1 - min(aff, bound)) [current standard baseline]
  - D1_PureAff12    : 12d stats of (1 - aff) [unclamped by bound!]
  - D2_Dual23       : 11d stats of (1 - aff) + 11d stats of (1 - min(aff, bound)) + log1p(contact) = 23 dims
  - D3_Dual23_Bound : D2_Dual23 + 5d direct 1-bound interface stats (mean, med, min, max, p90) = 28 dims
Caches pure_aff_feats.npy and bound_edge_feats.npy into shared_rag/ and vol11_shared_rag/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import elf.segmentation.features as feats
import elf.segmentation.gasp as gasp
import elf.segmentation.multicut as mc
import h5py
import numpy as np
import tifffile
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
import p0_features as pf  # noqa: E402
import rama_py  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
V10_RAG = ROOT / "shared_rag"
V11_RAG = ROOT / "vol11_shared_rag"
V10_H5 = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_official_segneuron_pad32_128_128/vol10_roi_official_segneuron_predictions.h5")
V11_H5 = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol11_B1-B8_official_segneuron_pad32_128_128/vol11_roi_official_segneuron_predictions.h5")
VOL11_GT_DIR = ROOT / "vol11_gt"
OUT_DIR = ROOT / "step1_decouple_aff_bound"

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


def ensure_pure_aff_and_bound_feats(rag_dir: Path, h5_path: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
    p_pure = rag_dir / "pure_aff_feats.npy"
    p_bnd = rag_dir / "inv_bound_aff_feats.npy"
    if p_pure.exists() and p_bnd.exists():
        print(f"  [{tag}] loaded cached pure_aff_feats & inv_bound_aff_feats", flush=True)
        return ro(np.load(p_pure)), ro(np.load(p_bnd))
    t0 = time.time()
    ws_arr = np.load(rag_dir / "watershed.npy")
    rag = feats.compute_rag(ws_arr, n_threads=16)
    offsets = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]
    with h5py.File(h5_path, "r") as hf:
        affs_u8 = hf["affs"][:]
        inv_pure = (255 - affs_u8).astype(np.float32) / 255.0
        del affs_u8
        pure_f = np.asarray(feats.compute_affinity_features(rag, ws_arr, inv_pure, offsets, n_threads=16), dtype=np.float32)
        del inv_pure

        bound_u8 = hf["bound"][:]
        inv_b1 = (255 - bound_u8).astype(np.float32) / 255.0
        del bound_u8
        inv_b3 = np.broadcast_to(inv_b1[None], (3,) + inv_b1.shape)
        # Need contiguous array for elf C++ binding
        inv_b3_c = np.ascontiguousarray(inv_b3, dtype=np.float32)
        del inv_b1
        bnd_f = np.asarray(feats.compute_affinity_features(rag, ws_arr, inv_b3_c, offsets, n_threads=16), dtype=np.float32)
        del inv_b3_c

    np.save(p_pure, pure_f)
    np.save(p_bnd, bnd_f)
    print(f"  [{tag}] computed & cached pure_aff_feats + inv_bound_aff_feats in {time.time()-t0:.2f}s", flush=True)
    return ro(pure_f), ro(bnd_f)


def build_feature_sets(rest_f: np.ndarray, pure_f: np.ndarray, bnd_f: np.ndarray) -> dict[str, np.ndarray]:
    log_c = ro(np.log1p(rest_f[:, 11:12]).astype(np.float32))
    d0 = ro(np.hstack([rest_f[:, :11], log_c]).astype(np.float32))
    d1 = ro(np.hstack([pure_f[:, :11], log_c]).astype(np.float32))
    # Include difference (rest - pure) explicitly so trees see exact bound-clamping drop in 1 split!
    diff_mean = ro((rest_f[:, 0:1] - pure_f[:, 0:1]).astype(np.float32))
    diff_med = ro((rest_f[:, 1:2] - pure_f[:, 1:2]).astype(np.float32))
    d2 = ro(np.hstack([pure_f[:, :11], rest_f[:, :11], diff_mean, diff_med, log_c]).astype(np.float32))
    d3 = ro(np.hstack([d2, bnd_f[:, [0, 1, 2, 3, 4, 5, 10]]]).astype(np.float32))
    return {
        "D0_Restricted12": d0,
        "D1_PureAff12": d1,
        "D2_DualAff25": d2,
        "D3_DualAff_PlusBound32": d3,
    }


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
    return {"vi_split": vi_split, "vi_merge": vi_merge, "vi_total": vi_total, "arand": 1.0 - fscore}


def eval_blocks(block_conts: dict, nl: np.ndarray) -> dict:
    bm = {b: eval_cont(*bc, nl) for b, bc in block_conts.items()}
    return {
        "mean_vi": float(np.mean([m["vi_total"] for m in bm.values()])),
        "std_vi": float(np.std([m["vi_total"] for m in bm.values()], ddof=1)),
        "mean_split": float(np.mean([m["vi_split"] for m in bm.values()])),
        "mean_merge": float(np.mean([m["vi_merge"] for m in bm.values()])),
        "mean_arand": float(np.mean([m["arand"] for m in bm.values()])),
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
        "exact_perm_p": p_exact,
    }


def make_hgb() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300, max_depth=8, learning_rate=0.06, min_samples_leaf=50,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=20, random_state=42,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("[1/4] Computing/loading decoupled pure_aff & inv_bound edge features on vol10 & vol11...", flush=True)
    pure10, bnd10 = ensure_pure_aff_and_bound_feats(V10_RAG, V10_H5, "vol10")
    pure11, bnd11 = ensure_pure_aff_and_bound_feats(V11_RAG, V11_H5, "vol11")

    rest10 = ro(np.load(V10_RAG / "aff_feats.npy"))
    rest11 = ro(np.load(V11_RAG / "aff_feats.npy"))
    fsets10 = build_feature_sets(rest10, pure10, bnd10)
    fsets11 = build_feature_sets(rest11, pure11, bnd11)

    # First: check directly on vol11_B1's 1,795 low-fg false-cut edges whether pure_aff was lower than restricted_aff!
    ws11 = np.load(V11_RAG / "watershed.npy", mmap_mode="r")
    uv11 = ro(np.load(V11_RAG / "uv_ids.npy"))
    iz11 = ro(np.load(V11_RAG / "is_z_edge.npy"))
    area11 = ro(np.load(V11_RAG / "node_stats.npz")["node_area"])
    gt_b1 = np.empty((128, 512, 512), dtype=np.uint32)
    with tifffile.TiffFile(VOL11_GT_DIR / "vol11_B1_1120.tif") as tf:
        for i, gz in enumerate(range(32, 160)):
            gt_b1[i] = tf.pages[gz].asarray()[64:576, 64:576]
    bc_b1 = build_contingency(ws11[32:160, 64:576, 64:576], gt_b1)
    bf, bg, bcnt = bc_b1
    oo = ro(np.lexsort((-bcnt, bf))); fo, go, co = ro(bf[oo]), ro(bg[oo]), ro(bcnt[oo])
    fi = ro(np.r_[0, np.flatnonzero(fo[1:] != fo[:-1]) + 1])
    n11 = len(area11)
    maj_b1 = np.zeros(n11, dtype=np.uint32); maj_b1[fo[fi]] = go[fi]; maj_b1 = ro(maj_b1)
    top_b1 = np.zeros(n11, dtype=np.int64); top_b1[fo[fi]] = co[fi]; top_b1 = ro(top_b1)
    tot_b1 = ro(np.bincount(bf, weights=bcnt, minlength=n11))
    inv_b1 = np.zeros(n11, dtype=np.int64)
    for z in range(128):
        inv_b1 += np.bincount(np.asarray(ws11[32 + z, 64:576, 64:576]).ravel(), minlength=n11)
    n_ok = ro((inv_b1 > 0) & (maj_b1 > 0) & ((top_b1 / np.maximum(tot_b1, 1)) >= 0.8))
    n_lfg = ro(n_ok & ((tot_b1 / np.maximum(inv_b1, 1)) < 0.5))
    u11, v11 = ro(uv11[:, 0]), ro(uv11[:, 1])
    p_old = ro(np.load(ROOT / "diag_part1_fair_baselines/vol11_predicted_probs.npz")["hgb"])
    e_fc = ro(n_ok[u11] & n_ok[v11] & (n_lfg[u11] | n_lfg[v11]) & (maj_b1[u11] == maj_b1[v11]) & (p_old >= 0.35) & iz11)
    print(f"  [Direct B1 Z false-cut check, n={int(e_fc.sum())}] restricted bprob med={np.median(rest11[e_fc, 0]):.3f} vs PURE 1-aff med={np.median(pure11[e_fc, 0]):.3f} (inv_bound med={np.median(bnd11[e_fc, 0]):.3f})", flush=True)

    print("\n[2/4] Running vol10 2-fold spatial CV across D0/D1/D2/D3 (alsotesting relaxing train fg_frac>=0.20!)...", flush=True)
    ws10 = np.load(V10_RAG / "watershed.npy", mmap_mode="r")
    uv10 = ro(np.load(V10_RAG / "uv_ids.npy"))
    iz10 = ro(np.load(V10_RAG / "is_z_edge.npy"))
    sl10 = ro(np.load(V10_RAG / "slice_of_node.npy"))
    gt10 = np.load(V10_RAG / "gt_roi.npy")
    area10 = ro(np.load(ROOT / "p0_vol10/vol10_p0_node_stats_v2.npz")["node_area"])
    n10, ne10 = len(sl10), len(uv10)
    g10 = bic.graph.UndirectedGraph.from_edges(n10, uv10)
    cnt10 = ro(rest10[:, 11].astype(np.float64))
    phys10 = ro(np.where(iz10, cnt10, cnt10 * 5.0))
    w_map10 = {"phys_area": phys10, "contact": cnt10}

    ws10_gt = ws10[32:364, 128:1634, 128:1594]
    v10_blocks = {
        b: build_contingency(ws10_gt[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128],
                             gt10[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128])
        for b, (z0, z1), (y0, y1), (x0, x1) in VOL10_BLOCKS
    }
    cont10 = np.load(V10_RAG / "contingencies.npz")
    ff, fg, fc = ro(cont10["ful_f"]), ro(cont10["ful_g"]), ro(cont10["ful_c"])
    o10 = ro(np.lexsort((-fc, ff))); fo10, go10, co10 = ro(ff[o10]), ro(fg[o10]), ro(fc[o10])
    f10 = ro(np.r_[0, np.flatnonzero(fo10[1:] != fo10[:-1]) + 1])
    maj10 = np.zeros(n10, dtype=np.uint32); maj10[fo10[f10]] = go10[f10]; maj10 = ro(maj10)
    top10 = np.zeros(n10, dtype=np.int64); top10[fo10[f10]] = co10[f10]; top10 = ro(top10)
    tot10 = ro(np.bincount(ff, weights=fc, minlength=n10))
    in10_vox = np.zeros(n10, dtype=np.int64)
    for lz in range(ws10_gt.shape[0]):
        in10_vox += np.bincount(np.asarray(ws10_gt[lz]).ravel(), minlength=n10)
    in10_full = ro(in10_vox == area10)

    u10, v10_v = ro(uv10[:, 0]), ro(uv10[:, 1])
    y10 = ro((maj10[u10] != maj10[v10_v]).astype(np.uint8))
    su10, sv10 = ro(sl10[u10]), ro(sl10[v10_v])
    ef0 = ro((su10 >= 32) & (su10 < 198) & (sv10 >= 32) & (sv10 < 198))
    ef1 = ro((su10 >= 198) & (su10 < 364) & (sv10 >= 198) & (sv10 < 364))
    z10_idx, xy10_idx = ro(np.flatnonzero(iz10)), ro(np.flatnonzero(~iz10))

    # Also test whether relaxing train filter from fg>=0.50 to fg>=0.20 (so low-fg neurite fragments ARE included in training!) helps!
    pur10 = ro(top10 / np.maximum(tot10, 1))
    fgf10 = ro(tot10 / np.maximum(area10, 1))
    ev_fg50 = ro((in10_full & (maj10 > 0) & (pur10 >= 0.80) & (fgf10 >= 0.50))[u10] & (in10_full & (maj10 > 0) & (pur10 >= 0.80) & (fgf10 >= 0.50))[v10_v])
    ev_fg20 = ro((in10_full & (maj10 > 0) & (pur10 >= 0.80) & (fgf10 >= 0.20))[u10] & (in10_full & (maj10 > 0) & (pur10 >= 0.80) & (fgf10 >= 0.20))[v10_v])

    v11_blocks = {}
    for bname, (z0, z1), (y0, y1), (x0, x1) in VOL11_BLOCKS:
        gt_c = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint32)
        with tifffile.TiffFile(VOL11_GT_DIR / f"vol11_{bname}_1120.tif") as tf:
            for i, gz in enumerate(range(z0, z1)):
                gt_c[i] = tf.pages[gz].asarray()[y0:y1, x0:x1]
        v11_blocks[bname] = build_contingency(ws11[z0:z1, y0:y1, x0:x1], gt_c)

    g11 = bic.graph.UndirectedGraph.from_edges(n11, uv11)
    cnt11 = ro(rest11[:, 11].astype(np.float64))
    phys11 = ro(np.where(iz11, cnt11, cnt11 * 5.0))
    w_map11 = {"phys_area": phys11, "contact": cnt11}
    z11_idx, xy11_idx = ro(np.flatnonzero(iz11)), ro(np.flatnonzero(~iz11))

    variants = [
        ("D0_Restricted12_fg50", "D0_Restricted12", ev_fg50),
        ("D1_PureAff12_fg50", "D1_PureAff12", ev_fg50),
        ("D2_DualAff25_fg50", "D2_DualAff25", ev_fg50),
        ("D3_DualAffBound32_fg50", "D3_DualAff_PlusBound32", ev_fg50),
        ("D2_DualAff25_fg20", "D2_DualAff25", ev_fg20),
        ("D3_DualAffBound32_fg20", "D3_DualAff_PlusBound32", ev_fg20),
    ]

    results = {}
    v11_probs_save = {}
    v10_oof_save = {}
    for vname, fkey, ev_mask in variants:
        X10 = fsets10[fkey]
        X11 = fsets11[fkey]
        oof = np.zeros(ne10, dtype=np.float64)
        p11 = np.zeros(len(uv11), dtype=np.float64)
        for etype, i10, i11 in [("Z", z10_idx, z11_idx), ("XY", xy10_idx, xy11_idx)]:
            ev = ro(ev_mask[i10]); f0 = ro(ef0[i10]); f1 = ro(ef1[i10]); yt = ro(y10[i10])
            X_s = ro(X10[i10])
            c0 = make_hgb().fit(X_s[ro(ev & f0)], yt[ro(ev & f0)]); p0 = c0.predict_proba(X_s)[:, 1]
            c1 = make_hgb().fit(X_s[ro(ev & f1)], yt[ro(ev & f1)]); p1 = c1.predict_proba(X_s)[:, 1]
            po = 0.5 * (p0 + p1); po[f1] = p0[f1]; po[f0] = p1[f0]
            oof[i10] = po
            cf = make_hgb().fit(X_s[ev], yt[ev])
            p11[i11] = cf.predict_proba(X11[i11])[:, 1]
        oof = ro(oof); p11 = ro(p11)
        v10_oof_save[vname] = oof
        v11_probs_save[vname] = p11

        # Select MC (RAMA+qKL) & WZ strictly on vol10 OOF
        best_mc = None
        for wm, wa in w_map10.items():
            for exp in [1.0, 0.5]:
                for beta in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
                    nl, _ = rama_qkl(uv10, prob_to_cost(oof, beta, wa, exp))
                    ev_b = eval_blocks(v10_blocks, nl)
                    if best_mc is None or ev_b["mean_vi"] < best_mc["v10_vi"]:
                        best_mc = {"weight": wm, "exp": exp, "beta": beta, "v10_vi": ev_b["mean_vi"]}
        best_wz = None
        for wm, wa in w_map10.items():
            for thr in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
                nl, _ = waterz_mean(g10, oof, thr, wa)
                ev_b = eval_blocks(v10_blocks, nl)
                if best_wz is None or ev_b["mean_vi"] < best_wz["v10_vi"]:
                    best_wz = {"weight": wm, "thr": thr, "v10_vi": ev_b["mean_vi"]}

        # Evaluate frozen on vol11!
        nl11_mc, rt_mc = rama_qkl(uv11, prob_to_cost(p11, best_mc["beta"], w_map11[best_mc["weight"]], best_mc["exp"]))
        ev11_mc = eval_blocks(v11_blocks, nl11_mc)
        nl11_wz, rt_wz = waterz_mean(g11, p11, best_wz["thr"], w_map11[best_wz["weight"]])
        ev11_wz = eval_blocks(v11_blocks, nl11_wz)

        results[vname] = {
            "mc_cfg": best_mc,
            "wz_cfg": best_wz,
            "vol11_rama": ev11_mc,
            "vol11_wz": ev11_wz,
        }
        print(
            f"  [{vname:24s}] vol10 OOF: RAMA={best_mc['v10_vi']:.4f} WZ={best_wz['v10_vi']:.4f} | "
            f"vol11 FROZEN: RAMA={ev11_mc['mean_vi']:.4f} (S={ev11_mc['mean_split']:.3f}/M={ev11_mc['mean_merge']:.3f}, ARE={ev11_mc['mean_arand']:.4f}) | "
            f"WZ={ev11_wz['mean_vi']:.4f} (S={ev11_wz['mean_split']:.3f}/M={ev11_wz['mean_merge']:.3f}, ARE={ev11_wz['mean_arand']:.4f})",
            flush=True,
        )

    np.savez(OUT_DIR / "step1_vol10_oof_probs.npz", **v10_oof_save)
    np.savez(OUT_DIR / "step1_vol11_probs.npz", **v11_probs_save)

    # Paired stats vs D0_Restricted12_fg50 on vol11
    bnames = [b[0] for b in VOL11_BLOCKS]
    ref_mc = np.array([results["D0_Restricted12_fg50"]["vol11_rama"]["blocks"][b]["vi_total"] for b in bnames])
    ref_wz = np.array([results["D0_Restricted12_fg50"]["vol11_wz"]["blocks"][b]["vi_total"] for b in bnames])
    print("\n[3/4] Paired vol11 B1-B8 delta vs D0_Restricted12_fg50:", flush=True)
    paired = {}
    for vname in results:
        v_mc = np.array([results[vname]["vol11_rama"]["blocks"][b]["vi_total"] for b in bnames])
        v_wz = np.array([results[vname]["vol11_wz"]["blocks"][b]["vi_total"] for b in bnames])
        ps_mc = paired_stats(v_mc, ref_mc)
        ps_wz = paired_stats(v_wz, ref_wz)
        paired[vname] = {"rama": ps_mc, "wz": ps_wz}
        print(
            f"  {vname:24s} | RAMA ΔVI={ps_mc['mean_delta']:+.4f} ({ps_mc['blocks_improved']}/8, p={ps_mc['exact_perm_p']:.4f}) | "
            f"WZ ΔVI={ps_wz['mean_delta']:+.4f} ({ps_wz['blocks_improved']}/8, p={ps_wz['exact_perm_p']:.4f})",
            flush=True,
        )

    (OUT_DIR / "step1_decouple_results.json").write_text(json.dumps({"results": results, "paired_vs_D0": paired, "wall_s": round(time.time() - t0, 2)}, indent=2), encoding="utf-8")
    print(f"\n[4/4] Step 1 done in {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
