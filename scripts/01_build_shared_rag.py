#!/usr/bin/env python3
"""Step 1 of vol10 B1-B8 postprocessing benchmark:
Build shared 2D distance-transform watershed (FRMC default), 3D RAG, edge features,
node stats, exact sparse GT contingency tables (val / test / full), and superpixel oracle.
"""

from __future__ import annotations

import concurrent.futures as futures
import json
import time
from pathlib import Path

import elf.segmentation.features as feats
import elf.segmentation.watershed as ws
import h5py
import numpy as np
import tifffile

H5_PATH = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_official_segneuron_pad32_128_128/vol10_roi_official_segneuron_predictions.h5")
GT_TIF = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201/gt/vol10_B1-B8_1130_holefill64_new_full.tif")
OUT_DIR = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201/shared_rag")

# ROI & GT coordinates (half-open ZYX)
RZ0, RZ1 = 32, 428
RY0, RY1 = 0, 1762
RX0, RX1 = 0, 1722
GZ0, GZ1 = 64, 396
GY0, GY1 = 128, 1634
GX0, GX1 = 128, 1594
# Relative GT coords inside ROI
REL_Z0, REL_Z1 = GZ0 - RZ0, GZ1 - RZ0       # 32, 364 (332 slices)
REL_Y0, REL_Y1 = GY0 - RY0, GY1 - RY0       # 128, 1634
REL_X0, REL_X1 = GX0 - RX0, GX1 - RX0       # 128, 1594
# Strict disjoint Val (lower half: B1-B4 core) / Test (upper half: B5-B8 core) split at Z_global=230 (Z_rel=198)
SPLIT_Z_REL = 230 - RZ0                     # 198 (166 val slices, 166 test slices)


def build_contingency(frag_arr: np.ndarray, gt_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact (frag_ids, gt_ids, counts) over all voxels where gt > 0."""
    # Process slice-by-slice to keep peak RAM tiny
    pair_chunks = []
    cnt_chunks = []
    for z in range(gt_arr.shape[0]):
        g = gt_arr[z].ravel()
        m = g != 0
        if not np.any(m):
            continue
        f = frag_arr[z].ravel()[m].astype(np.uint64, copy=False)
        gv = g[m].astype(np.uint64, copy=False)
        keys = (f << np.uint64(32)) | gv
        uk, uc = np.unique(keys, return_counts=True)
        pair_chunks.append(uk)
        cnt_chunks.append(uc.astype(np.int64, copy=False))
    all_keys = np.concatenate(pair_chunks)
    all_cnts = np.concatenate(cnt_chunks)
    order = np.argsort(all_keys, kind="mergesort")
    all_keys = all_keys[order]
    all_cnts = all_cnts[order]
    starts = np.r_[0, np.flatnonzero(all_keys[1:] != all_keys[:-1]) + 1]
    uk = all_keys[starts]
    uc = np.add.reduceat(all_cnts, starts)
    frag_ids = (uk >> np.uint64(32)).astype(np.uint32)
    gt_ids = (uk & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    return frag_ids, gt_ids, uc


def eval_from_contingency(frag_ids: np.ndarray, gt_ids: np.ndarray, counts: np.ndarray, node_labels: np.ndarray) -> dict:
    """Exact bit-identical VOI (bits) and Adapted Rand Error matching skimage(gt, pred, ignore_labels=(0,))."""
    pred_ids = node_labels[frag_ids].astype(np.uint64, copy=False)
    # Aggregate (pred_id, gt_id) -> count
    # Map pred_ids & gt_ids to dense 0..P-1, 0..G-1
    u_pred, inv_p = np.unique(pred_ids, return_inverse=True)
    u_gt, inv_g = np.unique(gt_ids, return_inverse=True)
    n_p = len(u_pred)
    n_g = len(u_gt)
    keys = inv_p.astype(np.uint64) * np.uint64(n_g) + inv_g.astype(np.uint64)
    order = np.argsort(keys)
    keys = keys[order]
    c_sorted = counts[order]
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    uk = keys[starts]
    p_ij = np.add.reduceat(c_sorted, starts).astype(np.float64)
    row_p = (uk // np.uint64(n_g)).astype(np.int64)
    col_g = (uk % np.uint64(n_g)).astype(np.int64)

    N = float(p_ij.sum())
    a_g = np.bincount(col_g, weights=p_ij, minlength=n_g)
    b_p = np.bincount(row_p, weights=p_ij, minlength=n_p)

    # VOI in bits (log2):
    # H(pred | gt) = sum_{i,j} (p_ij/N) * log2(a_g[j] / p_ij) -> vi_split
    # H(gt | pred) = sum_{i,j} (p_ij/N) * log2(b_p[i] / p_ij) -> vi_merge
    vi_split = float(np.sum((p_ij / N) * np.log2(a_g[col_g] / p_ij)))
    vi_merge = float(np.sum((p_ij / N) * np.log2(b_p[row_p] / p_ij)))
    vi_total = vi_split + vi_merge

    # Adapted Rand Error (matching skimage.metrics.adapted_rand_error):
    sum_pij2 = float(np.sum(p_ij * p_ij))
    sum_ag2 = float(np.sum(a_g * a_g))
    sum_bp2 = float(np.sum(b_p * b_p))
    precision = sum_pij2 / sum_bp2
    recall = sum_pij2 / sum_ag2
    fscore = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    are = 1.0 - fscore
    cremi_score = float(np.sqrt(max(0.0, are) * max(0.0, vi_total)))

    return {
        "evaluated_voxels": int(round(N)),
        "gt_instances": int(n_g),
        "pred_instances": int(n_p),
        "vi_split": vi_split,
        "vi_merge": vi_merge,
        "vi_total": vi_total,
        "arand": are,
        "rand_precision": precision,
        "rand_recall": recall,
        "cremi_score": cremi_score,
    }


def oracle_node_labels(n_nodes: int, frag_ids: np.ndarray, gt_ids: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Assign each fragment to its maximum-overlap GT ID (fragments outside GT get unique IDs)."""
    # For each frag_id, pick gt_id with max count
    order = np.lexsort((-counts, frag_ids))
    f_ord = frag_ids[order]
    g_ord = gt_ids[order]
    first = np.r_[0, np.flatnonzero(f_ord[1:] != f_ord[:-1]) + 1]
    labels = np.arange(1_000_000, 1_000_000 + n_nodes, dtype=np.uint32)
    labels[f_ord[first]] = g_ord[first]
    return labels


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading frozen official SegNeuron H5...", flush=True)
    with h5py.File(H5_PATH, "r") as f:
        affs_u8 = f["affs"][:]     # (3, 396, 1762, 1722) uint8
        bound_u8 = f["bound"][:]   # (396, 1762, 1722) uint8
    Z, Y, X = bound_u8.shape
    print(f"  loaded affs={affs_u8.shape} bound={bound_u8.shape} in {time.time()-t0:.2f}s", flush=True)

    # Continuous min(aff, bound) per FRMC_post.py & VI_PROTOCOL.md
    restricted_u8 = np.minimum(affs_u8, bound_u8[None])
    inv_aff = (255 - restricted_u8).astype(np.float32) / 255.0
    del restricted_u8, affs_u8
    boundary_xy = np.maximum(inv_aff[1], inv_aff[2])

    print("[2/6] Running 2D distance-transform watershed (threshold=0.25, sigma_seeds=2.0)...", flush=True)
    t_ws = time.time()

    def ws_slice(z: int) -> tuple[int, np.ndarray, int]:
        wsz, _ = ws.distance_transform_watershed(boundary_xy[z], threshold=0.25, sigma_seeds=2.0)
        wsz = np.asarray(wsz, dtype=np.uint32)
        # Densify strictly to 0..K-1 (no background 0 hole, every pixel belongs to a fragment)
        u, inv = np.unique(wsz, return_inverse=True)
        return z, inv.reshape(wsz.shape).astype(np.uint32), len(u)

    watershed = np.empty((Z, Y, X), dtype=np.uint32)
    slice_counts = np.zeros(Z, dtype=np.int64)
    results_ws: list[tuple[np.ndarray, int] | None] = [None] * Z
    with futures.ThreadPoolExecutor(max_workers=16) as pool:
        for z, wsz, cnt in pool.map(ws_slice, range(Z)):
            results_ws[z] = (wsz, cnt)

    offset = 0
    slice_of_node_chunks = []
    for z in range(Z):
        wsz, cnt = results_ws[z]
        watershed[z] = wsz + np.uint32(offset)
        slice_counts[z] = cnt
        slice_of_node_chunks.append(np.full(cnt, z, dtype=np.uint16))
        offset += cnt
        results_ws[z] = None
    n_nodes = int(offset)
    slice_of_node = np.concatenate(slice_of_node_chunks)
    print(f"  watershed done in {time.time()-t_ws:.2f}s | n_nodes={n_nodes:,} (avg {n_nodes/Z:.1f}/slice)", flush=True)

    print("[3/6] Building 3D RAG and computing affinity + boundary features...", flush=True)
    t_rag = time.time()
    rag = feats.compute_rag(watershed, n_threads=16)
    uv_ids = np.asarray(rag.uv_ids(), dtype=np.uint64)
    n_edges = len(uv_ids)
    offsets = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]
    aff_feats = np.asarray(feats.compute_affinity_features(rag, watershed, inv_aff, offsets, n_threads=16), dtype=np.float32)
    bnd_feats = np.asarray(feats.compute_boundary_mean_and_length(rag, watershed, boundary_xy, n_threads=16), dtype=np.float32)
    is_z_edge = (slice_of_node[uv_ids[:, 0]] != slice_of_node[uv_ids[:, 1]])
    n_z_edges = int(np.count_nonzero(is_z_edge))
    n_xy_edges = n_edges - n_z_edges
    print(
        f"  RAG done in {time.time()-t_rag:.2f}s | edges={n_edges:,} "
        f"(z={n_z_edges:,}, xy={n_xy_edges:,}) | "
        f"aff_size max={aff_feats[:, 11].max():.0f} (z_max={aff_feats[is_z_edge, 11].max():.0f}, "
        f"xy_max={aff_feats[~is_z_edge, 11].max():.0f}) | "
        f"bnd_size max={bnd_feats[:, 1].max():.0f} | "
        f"size_exact_match={np.allclose(aff_feats[:, 11], bnd_feats[:, 1])}",
        flush=True,
    )
    del inv_aff, boundary_xy, rag

    print("[4/6] Computing per-fragment stats (voxels, bound mean, low-bound fraction)...", flush=True)
    t_ns = time.time()
    node_voxels = np.zeros(n_nodes, dtype=np.int64)
    node_bound_sum = np.zeros(n_nodes, dtype=np.float64)
    node_low_bound = np.zeros(n_nodes, dtype=np.int64)
    for z in range(Z):
        w = watershed[z].ravel()
        b = bound_u8[z].ravel()
        node_voxels += np.bincount(w, minlength=n_nodes)
        node_bound_sum += np.bincount(w, weights=b.astype(np.float64) / 255.0, minlength=n_nodes)
        node_low_bound += np.bincount(w[b < 128], minlength=n_nodes)
    node_mean_bound = (node_bound_sum / np.maximum(node_voxels, 1)).astype(np.float32)
    node_frac_low_bound = (node_low_bound / np.maximum(node_voxels, 1)).astype(np.float32)
    del bound_u8
    print(
        f"  node stats done in {time.time()-t_ns:.2f}s | "
        f"frags with mean_bound<0.5: {int(np.count_nonzero(node_mean_bound < 0.5)):,} "
        f"({100*np.mean(node_mean_bound < 0.5):.2f}%)",
        flush=True,
    )

    print("[5/6] Loading GT ROI and building exact Val / Test / Full contingency tables...", flush=True)
    t_gt = time.time()
    gt_roi = np.empty((GZ1 - GZ0, GY1 - GY0, GX1 - GX0), dtype=np.uint32)
    with tifffile.TiffFile(GT_TIF) as tf:
        for i, gz in enumerate(range(GZ0, GZ1)):
            gt_roi[i] = tf.pages[gz].asarray()[GY0:GY1, GX0:GX1]

    ws_gt = watershed[REL_Z0:REL_Z1, REL_Y0:REL_Y1, REL_X0:REL_X1]
    split_local = SPLIT_Z_REL - REL_Z0  # 166
    val_f, val_g, val_c = build_contingency(ws_gt[:split_local], gt_roi[:split_local])
    tst_f, tst_g, tst_c = build_contingency(ws_gt[split_local:], gt_roi[split_local:])
    ful_f, ful_g, ful_c = build_contingency(ws_gt, gt_roi)

    # Also build neurite-only (excluding giant soma(s) >= 20M voxels in GT) contingency for fine-structure sensitivity!
    gt_u, gt_inv = np.unique(ful_g, return_inverse=True)
    gt_sizes = np.bincount(gt_inv, weights=ful_c)
    top5_idx = np.argsort(gt_sizes)[-5:][::-1]
    top5_gt = [(int(gt_u[i]), int(gt_sizes[i])) for i in top5_idx]
    giant_ids = set(int(gt_u[i]) for i in range(len(gt_u)) if gt_sizes[i] >= 20_000_000)
    print(f"  GT loaded in {time.time()-t_gt:.2f}s | top5 GT instances (id, vox): {top5_gt} | giant(>=20M)={giant_ids}", flush=True)

    # Oracle evaluation
    oracle_full_lbl = oracle_node_labels(n_nodes, ful_f, ful_g, ful_c)
    oracle_val_lbl = oracle_node_labels(n_nodes, val_f, val_g, val_c)
    oracle_tst_lbl = oracle_node_labels(n_nodes, tst_f, tst_g, tst_c)
    oracle_metrics = {
        "val": eval_from_contingency(val_f, val_g, val_c, oracle_val_lbl),
        "test": eval_from_contingency(tst_f, tst_g, tst_c, oracle_tst_lbl),
        "full": eval_from_contingency(ful_f, ful_g, ful_c, oracle_full_lbl),
    }
    print("  SUPERPIXEL ORACLE:", json.dumps(oracle_metrics, indent=2), flush=True)

    print("[6/6] Saving cached watershed, RAG, features, and contingencies...", flush=True)
    np.save(OUT_DIR / "watershed.npy", watershed)
    np.save(OUT_DIR / "uv_ids.npy", uv_ids)
    np.save(OUT_DIR / "aff_feats.npy", aff_feats)
    np.save(OUT_DIR / "bnd_feats.npy", bnd_feats)
    np.save(OUT_DIR / "is_z_edge.npy", is_z_edge)
    np.save(OUT_DIR / "slice_of_node.npy", slice_of_node)
    np.savez(
        OUT_DIR / "node_stats.npz",
        node_voxels=node_voxels,
        node_mean_bound=node_mean_bound,
        node_frac_low_bound=node_frac_low_bound,
    )
    np.save(OUT_DIR / "gt_roi.npy", gt_roi)
    np.savez(
        OUT_DIR / "contingencies.npz",
        val_f=val_f, val_g=val_g, val_c=val_c,
        tst_f=tst_f, tst_g=tst_g, tst_c=tst_c,
        ful_f=ful_f, ful_g=ful_g, ful_c=ful_c,
        giant_gt_ids=np.array(sorted(giant_ids), dtype=np.uint32),
    )

    summary = {
        "h5_path": str(H5_PATH),
        "gt_path": str(GT_TIF),
        "roi_shape_zyx": [Z, Y, X],
        "gt_rel_bbox_zyx": [[REL_Z0, REL_Z1], [REL_Y0, REL_Y1], [REL_X0, REL_X1]],
        "val_global_z": [64, 230],
        "test_global_z": [230, 396],
        "watershed_params": {"mode": "2d_dt_ws", "threshold": 0.25, "sigma_seeds": 2.0, "hard_mask": False},
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "n_z_edges": n_z_edges,
        "n_xy_edges": n_xy_edges,
        "aff_size_stats": {
            "all_median": float(np.median(aff_feats[:, 11])),
            "all_p95": float(np.percentile(aff_feats[:, 11], 95)),
            "all_max": float(aff_feats[:, 11].max()),
            "z_median": float(np.median(aff_feats[is_z_edge, 11])),
            "z_p95": float(np.percentile(aff_feats[is_z_edge, 11], 95)),
            "z_max": float(aff_feats[is_z_edge, 11].max()),
            "xy_median": float(np.median(aff_feats[~is_z_edge, 11])),
            "xy_p95": float(np.percentile(aff_feats[~is_z_edge, 11], 95)),
            "xy_max": float(aff_feats[~is_z_edge, 11].max()),
        },
        "top5_gt_instances": top5_gt,
        "giant_gt_ids_ge_20m": sorted(giant_ids),
        "oracle_metrics": oracle_metrics,
        "wall_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] total wall={summary['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
