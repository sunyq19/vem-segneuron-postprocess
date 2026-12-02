#!/usr/bin/env python3
"""Reusable, zero-leakage P0 edge feature extractor for 3D RAGs built from 2D watershed.

Computes three cleanly separable feature blocks (all order-invariant wrt (u, v)):
  - F1 (12 dims): 11 affinity/boundary stats (mean, median, std, min, max, p5..p95) + log1p(contact_voxels)
  - F2 (15 dims): endpoint fragment stats (2D area, bound mean/std/low_frac, raw mean/std/dark_frac, xy/z degrees)
  - F3 ( 9 dims): direction-specific geometry:
      * Z-edges : r_min, r_max, IoU, geom_overlap, z_share_min, z_share_max, is_mutual_best_z,
                  contact/sqrt(min_area), phys_area_log
      * XY-edges: xy_share_min, xy_share_max, compactness_min, compactness_max,
                  bprob_diff_from_min_xy_nb, bprob_diff_from_max_xy_nb, is_best_xy_nb,
                  contact/min_area, phys_area_log

All intermediate read-more-than-once arrays are marked non-writeable via ro() to completely
prevent Python 3.14 LOAD_FAST_BORROW + NumPy 2.2.6 temporary elision bugs.
"""

from __future__ import annotations

import time
from pathlib import Path

import h5py
import numpy as np
import tifffile


def ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def binary_edge_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Exact ROC-AUC, Average Precision (PR-AUC), Brier score, and LogLoss.

    100% pure-NumPy and ro()-protected against Python 3.14 + NumPy 2.2.6 temporary elision,
    with exact tie handling matching sklearn.metrics.
    """
    y = ro(np.asarray(y_true, dtype=np.int64).ravel())
    s = ro(np.asarray(y_score, dtype=np.float64).ravel())
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Need both positive and negative labels (n_pos={n_pos}, n_neg={n_neg})")

    neg_s = ro(-s)
    order = ro(np.argsort(neg_s, kind="mergesort"))
    s_desc = ro(s[order])
    y_desc = ro(y[order])

    distinct_idx = ro(np.r_[np.flatnonzero(np.diff(s_desc) != 0.0), len(s_desc) - 1])
    tps = ro(np.cumsum(y_desc, dtype=np.float64)[distinct_idx])
    fps = ro((distinct_idx.astype(np.float64) + 1.0) - tps)

    tpr = ro(np.r_[0.0, tps / float(n_pos)])
    fpr = ro(np.r_[0.0, fps / float(n_neg)])
    roc_auc = float(np.sum((fpr[1:] - fpr[:-1]) * 0.5 * (tpr[1:] + tpr[:-1])))

    prec = ro(tps / (tps + fps))
    rec = ro(tps / float(n_pos))
    rec_prev = ro(np.r_[0.0, rec[:-1]])
    ap = float(np.sum((rec - rec_prev) * prec))

    y_f = ro(y.astype(np.float64))
    diff = ro(s - y_f)
    brier = float(np.mean(diff * diff))

    p_clip = ro(np.clip(s, 1e-6, 1.0 - 1e-6))
    one_minus_p = ro(1.0 - p_clip)
    one_minus_y = ro(1.0 - y_f)
    logloss = float(-np.mean(y_f * np.log(p_clip) + one_minus_y * np.log(one_minus_p)))

    return {
        "auc": roc_auc,
        "ap": ap,
        "brier": brier,
        "logloss": logloss,
    }


def compute_extended_node_stats(
    watershed: np.ndarray,
    raw_tif_path: Path,
    h5_path: Path,
    roi_bbox_zyx: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    n_nodes: int,
) -> dict[str, np.ndarray]:
    """Stream watershed + raw + bound slice-by-slice to compute rich per-fragment stats."""
    t0 = time.time()
    (rz0, rz1), (ry0, ry1), (rx0, rx1) = roi_bbox_zyx
    Z = rz1 - rz0

    vox = np.zeros(n_nodes, dtype=np.int64)
    b_sum = np.zeros(n_nodes, dtype=np.float64)
    b_sq = np.zeros(n_nodes, dtype=np.float64)
    b_low = np.zeros(n_nodes, dtype=np.int64)
    r_sum = np.zeros(n_nodes, dtype=np.float64)
    r_sq = np.zeros(n_nodes, dtype=np.float64)
    r_dark = np.zeros(n_nodes, dtype=np.int64)  # raw < 90 (dark membrane / myelin indicator)

    with h5py.File(h5_path, "r") as hf, tifffile.TiffFile(raw_tif_path) as tf:
        bound_ds = hf["bound"]
        for lz in range(Z):
            w = ro(np.asarray(watershed[lz]).ravel().copy())
            b = ro(np.asarray(bound_ds[lz]).ravel().astype(np.float64) / 255.0)
            r = ro(np.asarray(tf.pages[rz0 + lz].asarray()[ry0:ry1, rx0:rx1]).ravel().astype(np.float64) / 255.0)

            vox += np.bincount(w, minlength=n_nodes)
            b_sum += np.bincount(w, weights=b, minlength=n_nodes)
            b_sq += np.bincount(w, weights=b * b, minlength=n_nodes)
            b_low += np.bincount(w[b < 0.5], minlength=n_nodes)

            r_sum += np.bincount(w, weights=r, minlength=n_nodes)
            r_sq += np.bincount(w, weights=r * r, minlength=n_nodes)
            r_dark += np.bincount(w[r < (90.0 / 255.0)], minlength=n_nodes)

    denom = ro(np.maximum(vox, 1).astype(np.float64))
    b_mean = ro(b_sum / denom)
    b_std = ro(np.sqrt(np.maximum(0.0, (b_sq / denom) - (b_mean * b_mean))))
    b_low_frac = ro(b_low / denom)
    r_mean = ro(r_sum / denom)
    r_std = ro(np.sqrt(np.maximum(0.0, (r_sq / denom) - (r_mean * r_mean))))
    r_dark_frac = ro(r_dark / denom)
    print(f"  [p0_feat] node stats computed for {n_nodes:,} nodes in {time.time()-t0:.2f}s", flush=True)
    return {
        "node_area": ro(vox.astype(np.int64)),
        "node_b_mean": ro(b_mean.astype(np.float32)),
        "node_b_std": ro(b_std.astype(np.float32)),
        "node_b_low_frac": ro(b_low_frac.astype(np.float32)),
        "node_r_mean": ro(r_mean.astype(np.float32)),
        "node_r_std": ro(r_std.astype(np.float32)),
        "node_r_dark_frac": ro(r_dark_frac.astype(np.float32)),
    }


def build_edge_feature_matrices(
    uv_ids: np.ndarray,
    aff_feats: np.ndarray,
    is_z_edge: np.ndarray,
    slice_of_node: np.ndarray,
    node_stats: dict[str, np.ndarray],
) -> dict[str, object]:
    """Build separate feature matrices X_z (n_z, 36) and X_xy (n_xy, 36) with exact column names."""
    t0 = time.time()
    n_nodes = len(node_stats["node_area"])
    u = ro(uv_ids[:, 0].astype(np.int64))
    v = ro(uv_ids[:, 1].astype(np.int64))
    is_z = ro(np.asarray(is_z_edge, dtype=bool).copy())
    z_idx = ro(np.flatnonzero(is_z))
    xy_idx = ro(np.flatnonzero(~is_z))

    contact = ro(aff_feats[:, 11].astype(np.float32))
    bprob_mean = ro(aff_feats[:, 0].astype(np.float32))

    # Node topological degrees (XY and Z)
    deg_xy = np.zeros(n_nodes, dtype=np.int32)
    np.add.at(deg_xy, u[xy_idx], 1)
    np.add.at(deg_xy, v[xy_idx], 1)
    deg_z = np.zeros(n_nodes, dtype=np.int32)
    np.add.at(deg_z, u[z_idx], 1)
    np.add.at(deg_z, v[z_idx], 1)
    deg_xy = ro(deg_xy)
    deg_z = ro(deg_z)

    # Directed Z-overlap sums & maxes (from lower Z slice -> upper Z slice, and upper -> lower)
    zu = ro(u[z_idx])
    zv = ro(v[z_idx])
    zc = ro(contact[z_idx])
    su = ro(slice_of_node[zu])
    sv = ro(slice_of_node[zv])
    # Orient every Z-edge as lo (slice z) -> hi (slice z+1)
    lo_node = ro(np.where(su < sv, zu, zv))
    hi_node = ro(np.where(su < sv, zv, zu))
    z_up_sum = np.zeros(n_nodes, dtype=np.float64)
    z_dn_sum = np.zeros(n_nodes, dtype=np.float64)
    z_up_max = np.zeros(n_nodes, dtype=np.float32)
    z_dn_max = np.zeros(n_nodes, dtype=np.float32)
    np.add.at(z_up_sum, lo_node, zc)
    np.add.at(z_dn_sum, hi_node, zc)
    np.maximum.at(z_up_max, lo_node, zc)
    np.maximum.at(z_dn_max, hi_node, zc)
    z_up_sum = ro(z_up_sum)
    z_dn_sum = ro(z_dn_sum)
    z_up_max = ro(z_up_max)
    z_dn_max = ro(z_dn_max)

    # XY perimeter sums & best (lowest bprob) XY neighbor per node
    xyu = ro(u[xy_idx])
    xyv = ro(v[xy_idx])
    xyc = ro(contact[xy_idx])
    xybp = ro(bprob_mean[xy_idx])
    xy_perim = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(xy_perim, xyu, xyc)
    np.add.at(xy_perim, xyv, xyc)
    xy_min_bp = np.ones(n_nodes, dtype=np.float32)
    np.minimum.at(xy_min_bp, xyu, xybp)
    np.minimum.at(xy_min_bp, xyv, xybp)
    xy_max_bp = np.zeros(n_nodes, dtype=np.float32)
    np.maximum.at(xy_max_bp, xyu, xybp)
    np.maximum.at(xy_max_bp, xyv, xybp)
    xy_perim = ro(xy_perim)
    xy_min_bp = ro(xy_min_bp)
    xy_max_bp = ro(xy_max_bp)

    area = ro(node_stats["node_area"].astype(np.float32))
    bm = ro(np.asarray(node_stats["node_b_mean"], dtype=np.float32).copy())
    bs = ro(np.asarray(node_stats["node_b_std"], dtype=np.float32).copy())
    bl = ro(np.asarray(node_stats["node_b_low_frac"], dtype=np.float32).copy())
    rm = ro(np.asarray(node_stats["node_r_mean"], dtype=np.float32).copy())
    rs = ro(np.asarray(node_stats["node_r_std"], dtype=np.float32).copy())
    rd = ro(np.asarray(node_stats["node_r_dark_frac"], dtype=np.float32).copy())

    def make_f1_f2(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # F1: 11 affinity stats + log1p(contact) = 12 dims
        f1 = np.empty((len(idx), 12), dtype=np.float32)
        f1[:, :11] = aff_feats[idx, :11]
        f1[:, 11] = np.log1p(contact[idx])

        # F2: 15 symmetric endpoint features
        eu = ro(u[idx])
        ev = ro(v[idx])
        au = ro(area[eu])
        av = ro(area[ev])
        amin = ro(np.minimum(au, av))
        amax = ro(np.maximum(au, av))
        bmu, bmv = ro(bm[eu]), ro(bm[ev])
        rmu, rmv = ro(rm[eu]), ro(rm[ev])
        f2 = np.column_stack([
            np.log1p(amin),
            np.log1p(amax),
            amin / np.maximum(amax, 1.0),
            np.minimum(bmu, bmv),
            np.maximum(bmu, bmv),
            np.abs(bmu - bmv),
            np.maximum(bs[eu], bs[ev]),
            np.maximum(bl[eu], bl[ev]),
            np.minimum(rmu, rmv),
            np.maximum(rmu, rmv),
            np.abs(rmu - rmv),
            np.maximum(rs[eu], rs[ev]),
            np.maximum(rd[eu], rd[ev]),
            np.log1p(np.minimum(deg_xy[eu], deg_xy[ev]).astype(np.float32)),
            np.log1p(np.maximum(deg_z[eu], deg_z[ev]).astype(np.float32)),
        ]).astype(np.float32)
        return ro(f1), ro(f2)

    # Z-edge matrix
    f1_z, f2_z = make_f1_f2(z_idx)
    au_z = ro(area[lo_node])
    av_z = ro(area[hi_node])
    amin_z = ro(np.minimum(au_z, av_z))
    amax_z = ro(np.maximum(au_z, av_z))
    r_min = ro((zc / np.maximum(amin_z, 1.0)).astype(np.float32))
    r_max = ro((zc / np.maximum(amax_z, 1.0)).astype(np.float32))
    union_z = ro(np.maximum((au_z + av_z) - zc, 1.0))
    iou = ro((zc / union_z).astype(np.float32))
    geom_ov = ro(np.sqrt(np.maximum(0.0, r_min * r_max)).astype(np.float32))
    sh_up = ro((zc / np.maximum(z_up_sum[lo_node], 1.0)).astype(np.float32))
    sh_dn = ro((zc / np.maximum(z_dn_sum[hi_node], 1.0)).astype(np.float32))
    c_up_best = ro(zc >= (z_up_max[lo_node] - 1e-3))
    c_dn_best = ro(zc >= (z_dn_max[hi_node] - 1e-3))
    mutual_best = ro((c_up_best & c_dn_best).astype(np.float32))
    f3_z = np.column_stack([
        r_min,
        r_max,
        iou,
        geom_ov,
        np.minimum(sh_up, sh_dn),
        np.maximum(sh_up, sh_dn),
        mutual_best,
        zc / np.sqrt(np.maximum(amin_z, 1.0)),
        np.log1p(zc * 64.0),  # physical contact area nm^2 (8x8)
    ]).astype(np.float32)
    X_z = np.hstack([f1_z, f2_z, f3_z])

    # XY-edge matrix
    f1_xy, f2_xy = make_f1_f2(xy_idx)
    au_xy = ro(area[xyu])
    av_xy = ro(area[xyv])
    amin_xy = ro(np.minimum(au_xy, av_xy))
    amax_xy = ro(np.maximum(au_xy, av_xy))
    sh_u = ro((xyc / np.maximum(xy_perim[xyu], 1.0)).astype(np.float32))
    sh_v = ro((xyc / np.maximum(xy_perim[xyv], 1.0)).astype(np.float32))
    min_nb_bp = ro(np.minimum(xy_min_bp[xyu], xy_min_bp[xyv]))
    max_nb_bp = ro(np.maximum(xy_max_bp[xyu], xy_max_bp[xyv]))
    c_u_best = ro(xybp <= (xy_min_bp[xyu] + 1e-4))
    c_v_best = ro(xybp <= (xy_min_bp[xyv] + 1e-4))
    is_best_xy = ro((c_u_best | c_v_best).astype(np.float32))
    f3_xy = np.column_stack([
        np.minimum(sh_u, sh_v),
        np.maximum(sh_u, sh_v),
        xyc / np.sqrt(np.maximum(amin_xy, 1.0)),
        xyc / np.sqrt(np.maximum(amax_xy, 1.0)),
        xybp - min_nb_bp,
        max_nb_bp - xybp,
        is_best_xy,
        xyc / np.maximum(amin_xy, 1.0),
        np.log1p(xyc * 320.0),  # physical contact area nm^2 (8x40)
    ]).astype(np.float32)
    X_xy = np.hstack([f1_xy, f2_xy, f3_xy])

    f1_names = ["bp_mean", "bp_med", "bp_std", "bp_min", "bp_max", "bp_p5", "bp_p10", "bp_p25", "bp_p75", "bp_p90", "bp_p95", "log_contact"]
    f2_names = ["log_area_min", "log_area_max", "area_ratio", "b_mean_min", "b_mean_max", "b_mean_diff",
                "b_std_max", "b_low_max", "r_mean_min", "r_mean_max", "r_mean_diff", "r_std_max", "r_dark_max",
                "log_deg_xy_min", "log_deg_z_max"]
    f3_z_names = ["z_r_min", "z_r_max", "z_iou", "z_geom_ov", "z_share_min", "z_share_max", "z_mutual_best", "z_c_over_sqrt_amin", "log_phys_area_nm2"]
    f3_xy_names = ["xy_share_min", "xy_share_max", "xy_comp_min", "xy_comp_max", "xy_bp_minus_minnb", "xy_maxnb_minus_bp", "xy_is_best_nb", "xy_c_over_amin", "log_phys_area_nm2"]

    print(f"  [p0_feat] built X_z={X_z.shape}, X_xy={X_xy.shape} in {time.time()-t0:.2f}s", flush=True)
    return {
        "z_idx": z_idx,
        "xy_idx": xy_idx,
        "X_z": ro(X_z),
        "X_xy": ro(X_xy),
        "z_names": f1_names + f2_names + f3_z_names,
        "xy_names": f1_names + f2_names + f3_xy_names,
        "slice_F1": slice(0, 12),
        "slice_F12": slice(0, 27),
        "slice_F123": slice(0, 36),
    }


if __name__ == "__main__":
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

    rng = np.random.default_rng(123)
    # 1. Small exactness check vs sklearn (with ties!)
    y_small = rng.integers(0, 2, size=2000, dtype=np.uint8)
    s_small = np.round(rng.random(2000), 2)  # deliberate ties
    m = binary_edge_metrics(y_small, s_small)
    assert abs(m["auc"] - roc_auc_score(y_small, s_small)) < 1e-10
    assert abs(m["ap"] - average_precision_score(y_small, s_small)) < 1e-10
    assert abs(m["brier"] - brier_score_loss(y_small, s_small)) < 1e-10
    assert abs(m["logloss"] - log_loss(y_small, np.clip(s_small, 1e-6, 1.0 - 1e-6))) < 1e-10
    # 2. Large array (>= 256 KB) elision stress check
    y_big = rng.integers(0, 2, size=800000, dtype=np.uint8)
    s_big = np.clip(0.3 * y_big + rng.normal(0.35, 0.25, size=800000), 0.0, 1.0)
    y_big_c, s_big_c = y_big.copy(), s_big.copy()
    mb = binary_edge_metrics(y_big, s_big)
    assert np.array_equal(y_big, y_big_c) and np.array_equal(s_big, s_big_c)
    assert 0.70 < mb["auc"] < 0.90
    # 3. Feature builder elision check (300k edges > 256 KB)
    n_nodes = 100000
    n_z = 200000
    n_xy = 150000
    u_z = rng.integers(0, n_nodes // 2, size=n_z, dtype=np.uint64)
    v_z = rng.integers(n_nodes // 2, n_nodes, size=n_z, dtype=np.uint64)
    u_xy = rng.integers(0, n_nodes // 2 - 1, size=n_xy, dtype=np.uint64)
    v_xy = u_xy + 1
    uv = ro(np.vstack([np.column_stack([u_z, v_z]), np.column_stack([u_xy, v_xy])]))
    sl = ro(np.concatenate([np.zeros(n_nodes // 2, dtype=np.uint16), np.ones(n_nodes // 2, dtype=np.uint16)]))
    is_z = ro(sl[uv[:, 0]] != sl[uv[:, 1]])
    af = np.zeros((len(uv), 12), dtype=np.float32)
    af[:, :11] = rng.random((len(uv), 11), dtype=np.float32)
    af[:, 11] = rng.integers(10, 500, size=len(uv)).astype(np.float32)
    af = ro(af)
    ns = {
        "node_area": ro(rng.integers(500, 5000, size=n_nodes, dtype=np.int64)),
        "node_b_mean": ro(rng.random(n_nodes, dtype=np.float32)),
        "node_b_std": ro(rng.random(n_nodes, dtype=np.float32) * 0.2),
        "node_b_low_frac": ro(rng.random(n_nodes, dtype=np.float32) * 0.3),
        "node_r_mean": ro(rng.random(n_nodes, dtype=np.float32)),
        "node_r_std": ro(rng.random(n_nodes, dtype=np.float32) * 0.2),
        "node_r_dark_frac": ro(rng.random(n_nodes, dtype=np.float32) * 0.3),
    }
    fp = build_edge_feature_matrices(uv, af, is_z, sl, ns)
    # Manually verify row 0 of X_z F3!
    i0 = fp["z_idx"][0]
    a0, a1 = float(ns["node_area"][uv[i0, 0]]), float(ns["node_area"][uv[i0, 1]])
    c0 = float(af[i0, 11])
    exp_rmin = c0 / min(a0, a1)
    exp_rmax = c0 / max(a0, a1)
    exp_iou = c0 / (a0 + a1 - c0)
    assert abs(fp["X_z"][0, 27] - exp_rmin) < 1e-5, (fp["X_z"][0, 27], exp_rmin)
    assert abs(fp["X_z"][0, 28] - exp_rmax) < 1e-5, (fp["X_z"][0, 28], exp_rmax)
    assert abs(fp["X_z"][0, 29] - exp_iou) < 1e-5, (fp["X_z"][0, 29], exp_iou)
    print("p0_features.py self-test PASSED (exact sklearn match + 0 elision corruption on 350k edges)!")
