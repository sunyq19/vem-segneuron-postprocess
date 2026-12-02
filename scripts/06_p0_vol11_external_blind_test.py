#!/usr/bin/env python3
"""P0 Step 2: STRICT EXTERNAL BLIND TEST ON vol11 (B1-B8).
- Zero training or hyperparameter tuning on vol11.
- Loads frozen vol10 P0 classifiers (p0_models_frozen.pkl) and frozen hyperparameters (frozen_config.json).
- Evaluates all 8 pre-registered methods (M0..M7) on vol11 shared RAG with:
    * Exact skimage verification on vol11_B1
    * Paired blockwise stats across B1-B8 (mean +/- SD, paired delta vs M0, 10,000-sample bootstrap 95% CI, exact permutation p-value)
    * 5x RAMA repeat stability check (mean +/- std)
    * 3x median wall-clock timing for every solver
    * Edge-level cross-volume generalization audit (ROC-AUC, PR-AUC, Brier on vol11 Z & XY edges)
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
from skimage.metrics import adapted_rand_error, variation_of_information

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
import p0_features as pf  # noqa: E402
import rama_py  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
P0_DIR = ROOT / "p0_vol10"
VOL11_H5 = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol11_B1-B8_official_segneuron_pad32_128_128/vol11_roi_official_segneuron_predictions.h5")
VOL11_RAW = Path("/mnt/sda/yaqi/40_gt/wk_dataset/raw/vol11.tif")
VOL11_GT_DIR = ROOT / "vol11_gt"
OUT_DIR = ROOT / "p0_vol11_blind_test"

# Exact vol11 ROI & B1-B8 block bboxes (half-open global ZYX)
ROI_BBOX = ((0, 316), (0, 1192), (0, 1192))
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
        "evaluated_voxels": int(round(N)),
        "gt_instances": int(n_g),
        "pred_instances": int(n_p),
        "vi_split": vi_split,
        "vi_merge": vi_merge,
        "vi_total": vi_total,
        "arand": are,
        "cremi": float(np.sqrt(max(0.0, are) * max(0.0, vi_total))),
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


def paired_stats(vals_a: np.ndarray, vals_ref: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    """Paired delta (method - ref), 10k bootstrap 95% CI, and exact two-sided sign-flip permutation p-value (2^8=256)."""
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_ref, dtype=np.float64)
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # Exact sign-flip permutation test over all 2^n sign combinations (for n=8, 256 exact configs)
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    timings = {}

    print("[1/5] Building vol11 shared 2D watershed + 3D RAG + P0 features...", flush=True)
    t0 = time.time()
    with h5py.File(VOL11_H5, "r") as f:
        affs_u8 = f["affs"][:]
        bound_u8 = f["bound"][:]
    Z, Y, X = bound_u8.shape
    timings["load_h5_s"] = round(time.time() - t0, 3)

    t_ws = time.time()
    restricted_u8 = np.minimum(affs_u8, bound_u8[None])
    inv_aff = (255 - restricted_u8).astype(np.float32) / 255.0
    del restricted_u8, affs_u8, bound_u8
    boundary_xy = np.maximum(inv_aff[1], inv_aff[2])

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
    timings["watershed_2d_16t_s"] = round(time.time() - t_ws, 3)

    t_rag = time.time()
    rag = feats.compute_rag(watershed, n_threads=16)
    uv_ids = ro(np.asarray(rag.uv_ids(), dtype=np.uint64))
    offsets = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]
    aff_feats = ro(np.asarray(feats.compute_affinity_features(rag, watershed, inv_aff, offsets, n_threads=16), dtype=np.float32))
    is_z_edge = ro(slice_of_node[uv_ids[:, 0]] != slice_of_node[uv_ids[:, 1]])
    del inv_aff, boundary_xy, rag
    timings["rag_and_aff_feats_16t_s"] = round(time.time() - t_rag, 3)

    t_f1 = time.time()
    _f1_tmp = np.empty((len(uv_ids), 12), dtype=np.float32)
    _f1_tmp[:, :11] = aff_feats[:, :11]
    _f1_tmp[:, 11] = np.log1p(aff_feats[:, 11])
    del _f1_tmp
    timings["p0_f1_only_feature_extract_s"] = round(time.time() - t_f1, 4)

    t_p0f = time.time()
    node_stats = pf.compute_extended_node_stats(watershed, VOL11_RAW, VOL11_H5, ROI_BBOX, n_nodes)
    feat_pack = pf.build_edge_feature_matrices(uv_ids, aff_feats, is_z_edge, slice_of_node, node_stats)
    timings["p0_full36_feature_extract_s"] = round(time.time() - t_p0f, 3)

    z_idx, xy_idx = feat_pack["z_idx"], feat_pack["xy_idx"]
    X_z, X_xy = feat_pack["X_z"], feat_pack["X_xy"]
    bprob_raw = ro(aff_feats[:, 0].astype(np.float64))
    contact = ro(aff_feats[:, 11].astype(np.float64))
    phys_area = ro(np.where(is_z_edge, contact * 1.0, contact * 5.0))
    graph = bic.graph.UndirectedGraph.from_edges(n_nodes, uv_ids)
    print(
        f"  vol11 RAG: nodes={n_nodes:,} edges={len(uv_ids):,} (z={len(z_idx):,} max={contact[z_idx].max():.0f} med={np.median(contact[z_idx]):.0f}, "
        f"xy={len(xy_idx):,} max={contact[xy_idx].max():.0f} med={np.median(contact[xy_idx]):.0f}) | "
        f"WS={timings['watershed_2d_16t_s']}s RAG={timings['rag_and_aff_feats_16t_s']}s P0f1={timings['p0_f1_only_feature_extract_s']}s P0full={timings['p0_full36_feature_extract_s']}s",
        flush=True,
    )

    print("[2/5] Loading vol11 B1-B8 GT masks, computing contingencies & Superpixel Oracle...", flush=True)
    block_conts = {}
    block_oracle = {}
    b1_gt_crop = None
    # Also accumulate pure-fragment GT labels per block for cross-volume edge AUC check
    edge_auc_z_y, edge_auc_z_raw, edge_auc_z_p0 = [], [], []
    edge_auc_xy_y, edge_auc_xy_raw, edge_auc_xy_p0 = [], [], []

    # Load frozen vol10 P0 models and predict ONCE on vol11!
    with (P0_DIR / "p0_models_frozen.pkl").open("rb") as f:
        p0_bundle = pickle.load(f)
    frozen_cfg = json.loads((P0_DIR / "frozen_config.json").read_text())
    f_start, f_stop = p0_bundle["feature_slice"]
    fslice = slice(f_start, f_stop)

    t_pred = time.time()
    p0_prob = np.zeros(len(uv_ids), dtype=np.float64)
    p0_prob[z_idx] = p0_bundle["clf_z"].predict_proba(X_z[:, fslice])[:, 1]
    p0_prob[xy_idx] = p0_bundle["clf_xy"].predict_proba(X_xy[:, fslice])[:, 1]
    p0_prob = ro(p0_prob)
    timings["p0_predict_s"] = round(time.time() - t_pred, 3)
    print(f"  predicted vol11 P0 ({p0_bundle['selected_feature_set']}, cols [{f_start}:{f_stop}]) edge probs in {timings['p0_predict_s']}s", flush=True)

    u_all, v_all = uv_ids[:, 0], uv_ids[:, 1]
    for bname, (z0, z1), (y0, y1), (x0, x1) in VOL11_BLOCKS:
        tif_p = VOL11_GT_DIR / f"vol11_{bname}_1120.tif"
        gt_crop = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint32)
        with tifffile.TiffFile(tif_p) as tf:
            for i, gz in enumerate(range(z0, z1)):
                gt_crop[i] = tf.pages[gz].asarray()[y0:y1, x0:x1]
        ws_crop = watershed[z0:z1, y0:y1, x0:x1]
        if bname == "B1":
            b1_gt_crop = gt_crop.copy()
        bc = build_contingency(ws_crop, gt_crop)
        block_conts[bname] = bc
        # Oracle for this block
        ff, fg, fc = bc
        neg_fc = -fc
        ord_o = np.lexsort((neg_fc, ff))
        fo, go, co = ro(ff[ord_o]), ro(fg[ord_o]), ro(fc[ord_o])
        first = np.r_[0, np.flatnonzero(fo[1:] != fo[:-1]) + 1]
        o_lbl = np.arange(1_000_000, 1_000_000 + n_nodes, dtype=np.uint64)
        o_lbl[fo[first]] = go[first]
        block_oracle[bname] = eval_cont(*bc, ro(o_lbl))

        # Pure fragment edge AUC sample on this block
        maj = np.zeros(n_nodes, dtype=np.uint32)
        maj[fo[first]] = go[first]
        maj = ro(maj)
        top_c = np.zeros(n_nodes, dtype=np.int64)
        top_c[fo[first]] = co[first]
        top_c = ro(top_c)
        tot_c = ro(np.bincount(ff, weights=fc, minlength=n_nodes))
        valid_n = ro((maj > 0) & ((top_c / np.maximum(tot_c, 1)) >= 0.80) & ((tot_c / np.maximum(node_stats["node_area"], 1)) >= 0.50))
        valid_e = ro(valid_n[u_all] & valid_n[v_all])
        ez = ro(valid_e & is_z_edge)
        exy = ro(valid_e & (~is_z_edge))
        edge_auc_z_y.append((maj[u_all[ez]] != maj[v_all[ez]]).astype(np.uint8))
        edge_auc_z_raw.append(bprob_raw[ez])
        edge_auc_z_p0.append(p0_prob[ez])
        edge_auc_xy_y.append((maj[u_all[exy]] != maj[v_all[exy]]).astype(np.uint8))
        edge_auc_xy_raw.append(bprob_raw[exy])
        edge_auc_xy_p0.append(p0_prob[exy])

    oracle_mean_vi = float(np.mean([m["vi_total"] for m in block_oracle.values()]))
    print(f"  vol11 B1-B8 Superpixel Oracle mean VI = {oracle_mean_vi:.4f}", flush=True)

    # Cross-volume edge-level transfer metrics (vol10-trained P0 -> vol11)
    zy = ro(np.concatenate(edge_auc_z_y))
    zr = ro(np.concatenate(edge_auc_z_raw))
    zp = ro(np.concatenate(edge_auc_z_p0))
    xyy = ro(np.concatenate(edge_auc_xy_y))
    xyr = ro(np.concatenate(edge_auc_xy_raw))
    xyp = ro(np.concatenate(edge_auc_xy_p0))
    mz_raw = pf.binary_edge_metrics(zy, zr)
    mz_p0 = pf.binary_edge_metrics(zy, zp)
    mxy_raw = pf.binary_edge_metrics(xyy, xyr)
    mxy_p0 = pf.binary_edge_metrics(xyy, xyp)
    edge_transfer = {
        "Z": {
            "n_edges": int(len(zy)),
            "raw_auc": round(mz_raw["auc"], 5),
            "p0_auc": round(mz_p0["auc"], 5),
            "raw_ap": round(mz_raw["ap"], 5),
            "p0_ap": round(mz_p0["ap"], 5),
            "raw_brier": round(mz_raw["brier"], 5),
            "p0_brier": round(mz_p0["brier"], 5),
            "raw_logloss": round(mz_raw["logloss"], 5),
            "p0_logloss": round(mz_p0["logloss"], 5),
        },
        "XY": {
            "n_edges": int(len(xyy)),
            "raw_auc": round(mxy_raw["auc"], 5),
            "p0_auc": round(mxy_p0["auc"], 5),
            "raw_ap": round(mxy_raw["ap"], 5),
            "p0_ap": round(mxy_p0["ap"], 5),
            "raw_brier": round(mxy_raw["brier"], 5),
            "p0_brier": round(mxy_p0["brier"], 5),
            "raw_logloss": round(mxy_raw["logloss"], 5),
            "p0_logloss": round(mxy_p0["logloss"], 5),
        },
    }
    print("  CROSS-VOLUME EDGE TRANSFER (vol10->vol11):", json.dumps(edge_transfer, indent=2), flush=True)

    def eval_vol11(nl: np.ndarray) -> dict:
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

    def get_weight_arr(wname: str):
        if wname == "phys_area":
            return phys_area
        if wname == "contact":
            return contact
        return None

    print("\n[3/5] Running ALL 8 pre-registered FROZEN methods on vol11 (3x median timing, 5x RAMA stability)...", flush=True)
    method_results = {}
    saved_labels = {}

    def run_method(mkey: str, run_fn, n_repeats: int = 3):
        rep_times = []
        rep_vis = []
        first_ev = None
        first_lbl = None
        for r in range(n_repeats):
            nl, rt = run_fn()
            ev = eval_vol11(nl)
            rep_times.append(rt)
            rep_vis.append(ev["mean_vi"])
            if r == 0:
                first_ev = ev
                first_lbl = nl
        saved_labels[mkey] = first_lbl
        med_t = float(np.median(rep_times))
        rec = {
            "config": frozen_cfg[mkey],
            "n_repeats": n_repeats,
            "repeat_times_s": [round(t, 3) for t in rep_times],
            "median_solve_s": round(med_t, 3),
            "repeat_mean_vis": [round(v, 6) for v in rep_vis],
            "repeat_vi_std": float(np.std(rep_vis, ddof=1)) if n_repeats > 1 else 0.0,
            "eval": first_ev,
        }
        method_results[mkey] = rec
        e = first_ev
        print(
            f"  [{mkey:26s}] B1-B8 VI={e['mean_vi']:.4f}±{e['std_vi']:.4f} "
            f"(S={e['mean_split']:.3f}/M={e['mean_merge']:.3f}) "
            f"ARE={e['mean_arand']:.4f} CREMI={e['mean_cremi']:.4f} | "
            f"med_t={med_t:.2f}s | rep_std={rec['repeat_vi_std']:.2e}",
            flush=True,
        )

    # M0: FRMC default (GAEC+KL, 3x timing)
    c_m0 = prob_to_cost(bprob_raw, beta=0.25, weights=contact, exp=1.0)
    run_method("M0_FRMC_default", lambda: (
        (lambda t1: (ro(np.asarray(mc.multicut_kernighan_lin(graph, c_m0), dtype=np.uint64)), time.time() - t1))(time.time())
    ), n_repeats=3)

    # Exact skimage check on vol11_B1 for M0 (+1 ensures predicted cluster ID 0 is not treated as background!)
    pred_b1 = (saved_labels["M0_FRMC_default"][watershed[32:160, 64:576, 64:576]] + np.uint64(1)).astype(np.uint32)
    sk_s, sk_m = variation_of_information(b1_gt_crop, pred_b1, ignore_labels=(0,))
    sk_a, _, _ = adapted_rand_error(b1_gt_crop, pred_b1, ignore_labels=(0,))
    b1_ref = method_results["M0_FRMC_default"]["eval"]["blocks"]["B1"]
    print(f"  [verify] vol11_B1 skimage diff: s={abs(sk_s-b1_ref['vi_split']):.2e}, m={abs(sk_m-b1_ref['vi_merge']):.2e}, are={abs(sk_a-b1_ref['arand']):.2e}", flush=True)
    assert max(abs(sk_s - b1_ref["vi_split"]), abs(sk_m - b1_ref["vi_merge"])) < 1e-10
    assert abs(sk_a - b1_ref["arand"]) < 1e-5
    del pred_b1, b1_gt_crop

    # M1: FRMC cost + RAMA PD++qKL (5x repeats)
    run_method("M1_FRMC_RAMA_qKL", lambda: rama_qkl(uv_ids, c_m0), n_repeats=5)

    # M2: Waterz-Mean (frozen thr from vol10, 3x repeats)
    m2_thr = frozen_cfg["M2_Waterz_Mean"]["thr_bprob"]
    run_method("M2_Waterz_Mean", lambda: (
        lambda res: (ro(np.asarray(res[0], dtype=np.uint64)), res[1])
    )(gasp.run_GASP(graph, m2_thr - bprob_raw, linkage_criteria="mean", edge_sizes=contact)), n_repeats=3)

    # M3 & M4: Analytic Physical Surface Area Multicut (GAEC+KL 3x, RAMA+qKL 5x)
    c_m34 = prob_to_cost(bprob_raw, beta=frozen_cfg["M3_MC_physArea_GAEC_KL"]["beta"],
                         weights=phys_area, exp=frozen_cfg["M3_MC_physArea_GAEC_KL"]["exp"])
    run_method("M3_MC_physArea_GAEC_KL", lambda: (
        (lambda t1: (ro(np.asarray(mc.multicut_kernighan_lin(graph, c_m34), dtype=np.uint64)), time.time() - t1))(time.time())
    ), n_repeats=3)
    run_method("M4_MC_physArea_RAMA_qKL", lambda: rama_qkl(uv_ids, c_m34), n_repeats=5)

    # M5 & M6: Frozen vol10 P0 Learned Edge Classifier + Multicut (GAEC+KL 3x, RAMA+qKL 5x)
    cfg5 = frozen_cfg["M5_P0_Learned_GAEC_KL"]
    c_m56 = prob_to_cost(p0_prob, beta=cfg5["beta"], weights=get_weight_arr(cfg5["weight"]), exp=cfg5["exp"])
    run_method("M5_P0_Learned_GAEC_KL", lambda: (
        (lambda t1: (ro(np.asarray(mc.multicut_kernighan_lin(graph, c_m56), dtype=np.uint64)), time.time() - t1))(time.time())
    ), n_repeats=3)
    run_method("M6_P0_Learned_RAMA_qKL", lambda: rama_qkl(uv_ids, c_m56), n_repeats=5)

    # M7: Frozen vol10 P0 Learned Edge Classifier + Waterz-Mean (3x)
    m7_thr = frozen_cfg["M7_P0_Learned_WaterzMean"]["thr_bprob"]
    run_method("M7_P0_Learned_WaterzMean", lambda: (
        lambda res: (ro(np.asarray(res[0], dtype=np.uint64)), res[1])
    )(gasp.run_GASP(graph, m7_thr - p0_prob, linkage_criteria="mean", edge_sizes=phys_area)), n_repeats=3)

    print("\n[4/5] Paired blockwise statistics across vol11 B1-B8 (vs M0_FRMC_default)...", flush=True)
    bnames = [b[0] for b in VOL11_BLOCKS]
    ref_vi = np.array([method_results["M0_FRMC_default"]["eval"]["blocks"][b]["vi_total"] for b in bnames])
    ref_are = np.array([method_results["M0_FRMC_default"]["eval"]["blocks"][b]["arand"] for b in bnames])
    for mkey, rec in method_results.items():
        m_vi = np.array([rec["eval"]["blocks"][b]["vi_total"] for b in bnames])
        m_are = np.array([rec["eval"]["blocks"][b]["arand"] for b in bnames])
        rec["paired_vs_M0_vi"] = paired_stats(m_vi, ref_vi)
        rec["paired_vs_M0_arand"] = paired_stats(m_are, ref_are)
        ps = rec["paired_vs_M0_vi"]
        print(
            f"  {mkey:26s} vs M0: ΔVI={ps['mean_delta']:+.4f} "
            f"95%CI=[{ps['ci95_lo']:+.4f}, {ps['ci95_hi']:+.4f}] | "
            f"improved {ps['blocks_improved']}/8 blocks | exact_p={ps['exact_perm_p']:.4f}",
            flush=True,
        )

    # Also paired stats of P0_Learned (M5/M6) vs Waterz (M2) and vs Analytic physArea (M3/M4)
    p0_vs_others = {}
    m6_vi = np.array([method_results["M6_P0_Learned_RAMA_qKL"]["eval"]["blocks"][b]["vi_total"] for b in bnames])
    m5_vi = np.array([method_results["M5_P0_Learned_GAEC_KL"]["eval"]["blocks"][b]["vi_total"] for b in bnames])
    for comp_name, arr_a, arr_b in [
        ("M5_P0_GAECKL_vs_M0_FRMC", m5_vi, ref_vi),
        ("M5_P0_GAECKL_vs_M3_physArea_GAECKL", m5_vi, np.array([method_results["M3_MC_physArea_GAEC_KL"]["eval"]["blocks"][b]["vi_total"] for b in bnames])),
        ("M6_P0_RAMA_vs_M4_physArea_RAMA", m6_vi, np.array([method_results["M4_MC_physArea_RAMA_qKL"]["eval"]["blocks"][b]["vi_total"] for b in bnames])),
        ("M6_P0_RAMA_vs_M5_P0_GAECKL", m6_vi, m5_vi),
        ("M6_P0_RAMA_vs_M2_WaterzMean", m6_vi, np.array([method_results["M2_Waterz_Mean"]["eval"]["blocks"][b]["vi_total"] for b in bnames])),
        ("M6_P0_RAMA_vs_M7_P0_WaterzMean", m6_vi, np.array([method_results["M7_P0_Learned_WaterzMean"]["eval"]["blocks"][b]["vi_total"] for b in bnames])),
    ]:
        p0_vs_others[comp_name] = paired_stats(arr_a, arr_b)
        ps = p0_vs_others[comp_name]
        print(f"  [HEAD-TO-HEAD] {comp_name:36s}: ΔVI={ps['mean_delta']:+.4f} CI=[{ps['ci95_lo']:+.4f}, {ps['ci95_hi']:+.4f}] ({ps['blocks_improved']}/8, p={ps['exact_perm_p']:.4f})", flush=True)

    print("\n[5/5] Saving vol11 blind-test results and comparison slices...", flush=True)
    # Save 2 mid-Z comparison slices (z=96 inside B1-B4, z=220 inside B5-B8)
    sl_pack = {}
    for bname, gz, (y0, y1), (x0, x1) in [("B2", 96, (64, 576), (552, 1064)), ("B6", 220, (64, 576), (552, 1064))]:
        with tifffile.TiffFile(VOL11_GT_DIR / f"vol11_{bname}_1120.tif") as tf:
            sl_pack[f"gt_{bname}_z{gz}"] = tf.pages[gz].asarray()[y0:y1, x0:x1]
        with tifffile.TiffFile(VOL11_RAW) as tf:
            sl_pack[f"raw_{bname}_z{gz}"] = tf.pages[gz].asarray()[y0:y1, x0:x1]
        ws_sl = watershed[gz, y0:y1, x0:x1]
        for mk in ["M0_FRMC_default", "M2_Waterz_Mean", "M4_MC_physArea_RAMA_qKL", "M6_P0_Learned_RAMA_qKL", "M7_P0_Learned_WaterzMean"]:
            sl_pack[f"{mk}_{bname}_z{gz}"] = saved_labels[mk][ws_sl].astype(np.uint32)
    np.savez_compressed(OUT_DIR / "vol11_comparison_slices.npz", **sl_pack)

    timings["total_wall_s"] = round(time.time() - t_all, 2)
    payload = {
        "dataset": "vol11_B1-B8 (strict external blind test — zero training/tuning on vol11)",
        "vol11_h5": str(VOL11_H5),
        "n_nodes": n_nodes,
        "n_edges": len(uv_ids),
        "n_z_edges": len(z_idx),
        "n_xy_edges": len(xy_idx),
        "timings": timings,
        "oracle_blocks": block_oracle,
        "oracle_mean_vi": oracle_mean_vi,
        "edge_transfer_vol10_to_vol11": edge_transfer,
        "frozen_config_used": frozen_cfg,
        "methods": method_results,
        "head_to_head_paired_tests": p0_vs_others,
    }
    (OUT_DIR / "vol11_blind_test_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[done] vol11 external blind test completed in {timings['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
