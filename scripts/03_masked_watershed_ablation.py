#!/usr/bin/env python3
"""Step 3 of vol10 B1-B8 postprocessing benchmark:
Bound-masked 2D watershed ablation (bound >= 0.5, matching sample4-2 production watershed)
vs unmasked FRMC watershed: computes Oracle, FRMC default, Calibrated Multicut, and Waterz-Mean (GASP-AvgW).
"""

from __future__ import annotations

import concurrent.futures as futures
import json
import time
from pathlib import Path

import bioimage_cpp as bic
import elf.segmentation.features as feats
import elf.segmentation.gasp as gasp
import elf.segmentation.multicut as mc
import elf.segmentation.watershed as ws
import h5py
import numpy as np

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
H5_PATH = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_official_segneuron_pad32_128_128/vol10_roi_official_segneuron_predictions.h5")
RAG_DIR = ROOT / "shared_rag"
OUT_DIR = ROOT / "results_masked_ws"

REL_Z0, REL_Z1 = 32, 364
REL_Y0, REL_Y1 = 128, 1634
REL_X0, REL_X1 = 128, 1594
SPLIT_LOCAL = 166


def ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def build_contingency(frag_arr: np.ndarray, gt_arr: np.ndarray):
    pair_chunks, cnt_chunks = [], []
    for z in range(gt_arr.shape[0]):
        g = gt_arr[z].ravel()
        m = g != 0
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
    order = np.argsort(all_keys, kind="mergesort")
    all_keys, all_cnts = ro(all_keys[order]), ro(all_cnts[order])
    starts = np.r_[0, np.flatnonzero(all_keys[1:] != all_keys[:-1]) + 1]
    uk = ro(all_keys[starts])
    uc = ro(np.add.reduceat(all_cnts, starts))
    return ro((uk >> np.uint64(32)).astype(np.uint32)), ro((uk & np.uint64(0xFFFFFFFF)).astype(np.uint32)), uc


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
        "cremi": float(np.sqrt(max(0.0, are) * max(0.0, vi_total))),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with h5py.File(H5_PATH, "r") as f:
        affs_u8 = f["affs"][:]
        bound_u8 = f["bound"][:]
    Z, Y, X = bound_u8.shape
    restricted_u8 = np.minimum(affs_u8, bound_u8[None])
    inv_aff = (255 - restricted_u8).astype(np.float32) / 255.0
    del restricted_u8, affs_u8
    boundary_xy = np.maximum(inv_aff[1], inv_aff[2])

    print("[1/4] Running bound>=0.5 masked 2D watershed...", flush=True)
    t_ws = time.time()

    def ws_slice(z: int):
        mask = bound_u8[z] >= 128
        wsz, _ = ws.distance_transform_watershed(boundary_xy[z], threshold=0.25, sigma_seeds=2.0, mask=mask)
        wsz = np.asarray(wsz, dtype=np.uint32)
        nz = wsz != 0
        if np.any(nz):
            u, inv = np.unique(wsz[nz], return_inverse=True)
            out = np.zeros_like(wsz)
            out[nz] = inv.astype(np.uint32) + np.uint32(1)
            return z, out, len(u)
        return z, np.zeros_like(wsz), 0

    watershed = np.empty((Z, Y, X), dtype=np.uint32)
    res_ws = [None] * Z
    with futures.ThreadPoolExecutor(max_workers=16) as pool:
        for z, wsz, cnt in pool.map(ws_slice, range(Z)):
            res_ws[z] = (wsz, cnt)

    # Fragment 0 is reserved background/masked membrane! Active fragments are 1..offset
    offset = 0
    slice_chunks = [np.array([65535], dtype=np.uint16)]
    for z in range(Z):
        wsz, cnt = res_ws[z]
        if cnt > 0 and offset > 0:
            wsz[wsz != 0] += np.uint32(offset)
        watershed[z] = wsz
        slice_chunks.append(np.full(cnt, z, dtype=np.uint16))
        offset += cnt
        res_ws[z] = None
    n_nodes = offset + 1
    slice_of_node = np.concatenate(slice_chunks)
    del bound_u8
    print(f"  masked WS done in {time.time()-t_ws:.2f}s | active_frags={offset:,} (node 0=masked)", flush=True)

    print("[2/4] Building 3D RAG excluding all edges incident to fragment 0...", flush=True)
    rag_full = feats.compute_rag(watershed, n_threads=16)
    uv_all = np.asarray(rag_full.uv_ids(), dtype=np.uint64)
    offsets = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]
    aff_feats_all = np.asarray(feats.compute_affinity_features(rag_full, watershed, inv_aff, offsets, n_threads=16), dtype=np.float32)
    del inv_aff, boundary_xy, rag_full

    keep = ro((uv_all[:, 0] != 0) & (uv_all[:, 1] != 0))
    uv_ids = ro(uv_all[keep])
    aff_feats = ro(aff_feats_all[keep])
    is_z_edge = ro(slice_of_node[uv_ids[:, 0]] != slice_of_node[uv_ids[:, 1]])
    z_idx = ro(np.flatnonzero(is_z_edge))
    xy_idx = ro(np.flatnonzero(~is_z_edge))
    bprob_mean = ro(aff_feats[:, 0].astype(np.float64))
    aff_size = ro(aff_feats[:, 11].astype(np.float64))
    graph = bic.graph.UndirectedGraph.from_edges(n_nodes, uv_ids)
    print(f"  kept edges={len(uv_ids):,} / {len(uv_all):,} (dropped {len(uv_all)-len(uv_ids):,} bg0 edges)", flush=True)

    print("[3/4] Computing GT contingencies & Oracle (bg0 kept as label 0 per VI_PROTOCOL)...", flush=True)
    gt_roi = np.load(RAG_DIR / "gt_roi.npy")
    giant_ids = list(int(x) for x in np.load(RAG_DIR / "contingencies.npz")["giant_gt_ids"])
    ws_gt = watershed[REL_Z0:REL_Z1, REL_Y0:REL_Y1, REL_X0:REL_X1]
    val_c = build_contingency(ws_gt[:SPLIT_LOCAL], gt_roi[:SPLIT_LOCAL])
    tst_c = build_contingency(ws_gt[SPLIT_LOCAL:], gt_roi[SPLIT_LOCAL:])
    ful_c = build_contingency(ws_gt, gt_roi)
    m_neu = ~np.isin(ful_c[1], giant_ids)
    neu_c = (ful_c[0][m_neu], ful_c[1][m_neu], ful_c[2][m_neu])

    masked_inside_gt = int(ful_c[2][ful_c[0] == 0].sum())
    total_gt = int(ful_c[2].sum())
    print(f"  GT voxels masked out (bound<0.5): {masked_inside_gt:,} / {total_gt:,} ({100*masked_inside_gt/total_gt:.3f}%)", flush=True)

    def eval_all(nl):
        # Guarantee node 0 (masked membrane) stays label 0, never merged with any cell
        nl = np.asarray(nl, dtype=np.uint64).copy()
        nl[0] = 0
        return {
            "val": eval_from_contingency(*val_c, nl),
            "test": eval_from_contingency(*tst_c, nl),
            "full": eval_from_contingency(*ful_c, nl),
            "neurite_full": eval_from_contingency(*neu_c, nl),
        }

    # Oracle (node 0 stays 0)
    def oracle_lbl(f_ids, g_ids, cnts):
        neg_c = -cnts
        order = np.lexsort((neg_c, f_ids))
        fo, go = ro(f_ids[order]), ro(g_ids[order])
        first = np.r_[0, np.flatnonzero(fo[1:] != fo[:-1]) + 1]
        lbl = np.arange(1_000_000, 1_000_000 + n_nodes, dtype=np.uint64)
        lbl[fo[first]] = go[first]
        lbl[0] = 0
        return ro(lbl)

    oracle = {
        "val": eval_from_contingency(*val_c, oracle_lbl(*val_c)),
        "test": eval_from_contingency(*tst_c, oracle_lbl(*tst_c)),
        "full": eval_from_contingency(*ful_c, oracle_lbl(*ful_c)),
    }
    print("  MASKED WS ORACLE:", json.dumps(oracle, indent=2), flush=True)

    print("[4/4] Running Masked-WS baselines (FRMC default, Calibrated MC, Waterz-Mean)...", flush=True)
    runs = []

    def add_run(fam, name, params, nl, rt):
        m = eval_all(nl)
        runs.append({"family": fam, "name": name, "params": params, "runtime_s": round(rt, 3), "metrics": m})
        v, t, n_ = m["val"], m["test"], m["neurite_full"]
        print(f"  [{fam}] {name:30s} | VAL VI={v['vi_total']:.4f} (S={v['vi_split']:.3f}/M={v['vi_merge']:.3f}) | TST VI={t['vi_total']:.4f} (S={t['vi_split']:.3f}/M={t['vi_merge']:.3f}) | NEU VI={n_['vi_total']:.4f} | {rt:.2f}s", flush=True)

    # FRMC default on masked WS (exact sample4-2 recipe)
    for beta in [0.25, 0.35, 0.45, 0.50, 0.55]:
        t1 = time.time()
        c = mc.transform_probabilities_to_costs(bprob_mean, beta=beta, edge_sizes=aff_size)
        nl = mc.multicut_kernighan_lin(graph, c)
        add_run("M1_MaskedWS_MC_linear", f"MaskedWS_MC_lin_b{beta:.2f}", {"beta": beta}, nl, time.time() - t1)

    for beta in [0.25, 0.35, 0.45, 0.50, 0.55]:
        t1 = time.time()
        c = mc.transform_probabilities_to_costs(bprob_mean, beta=beta, edge_sizes=aff_size,
                                                edge_populations=[z_idx, xy_idx], weighting_exponent=0.5)
        nl = mc.multicut_kernighan_lin(graph, c)
        add_run("M2_MaskedWS_MC_zxy_sqrt", f"MaskedWS_MC_zxy_sqrt_b{beta:.2f}", {"beta": beta}, nl, time.time() - t1)

    for thr in [0.25, 0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        nl, rt = gasp.run_GASP(graph, thr - bprob_mean, linkage_criteria="mean", edge_sizes=aff_size)
        add_run("M3_MaskedWS_WaterzMean", f"MaskedWS_WaterzMean_t{thr:.2f}", {"thr_bprob": thr}, nl, rt)

    out = {
        "masked_inside_gt_voxels": masked_inside_gt,
        "masked_inside_gt_fraction": masked_inside_gt / total_gt,
        "active_fragments": offset,
        "kept_edges": len(uv_ids),
        "oracle_metrics": oracle,
        "runs": runs,
        "wall_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "masked_ws_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[done] Masked WS ablation done in {out['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
