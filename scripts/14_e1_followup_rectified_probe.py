#!/usr/bin/env python3
"""30-second decisive physics test on vol10 ONLY (zero touch on vol11):
1. Checks WHY unaligned `stride_z = 2` (`aff_z2`) had median bprob=0.70 on broken Z-interfaces:
   Stratifies `1 - aff_z2` by lateral XY displacement (`shift_px <= 4`, `4..10`, `> 10 px`)!
2. Tests **Test-Time Trajectory-Rectified Multi-Stride Inference** with 100% FROZEN `SegNeuronModel.ckpt`:
   On 2,000 sampled valid `vol10` cross-slice candidate pairs `(S_a at za, S_b at zb)`:
     - Shears a `(20, 128, 128)` raw EM patch along the candidate tangent `(vy, vx)` so the candidate
       neurite axis stands vertically centered at `(y=64, x=64)` across all 20 slices!
     - Queries FROZEN `SegNeuronModel.ckpt` at BOTH `stride_z = 1` (rectified 40nm) AND `stride_z = 2` (rectified 80nm skip-slice)!
     - Compares candidate merge/cut ROC-AUC & PR-AUC on the EXACT same `vol10` pairs across:
         (a) Unaligned 1-hop / unaligned skip-Z (`aff_z2` static)
         (b) Rectified `stride_z = 1` (`SegNeuron` seeing oblique shaft straightened!)
         (c) Rectified `stride_z = 2` (`SegNeuron` seeing oblique shaft straightened AND skipping corrupted slice!)
         (d) Handcrafted 48-dim `TLQM-v2` OOF score vs Rectified `SegNeuron` + minimal geometry!
"""
from __future__ import annotations

from collections import OrderedDict
import json
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import h5py
import numpy as np
from scipy import ndimage as ndi
import tifffile
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

REPO_ROOT = Path("/mnt/sda/yaqi/SegNeuron")
sys.path.insert(0, str(REPO_ROOT / "Train_and_Inference"))
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
from model.Mnet import MNet  # noqa: E402
import p0_features as pf  # noqa: E402
import rama_py  # noqa: E402
import tlqm_pipeline as tlqm  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
CKPT_PATH = REPO_ROOT / "weights" / "SegNeuronModel.ckpt"
V10_H5 = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_official_segneuron_pad32_128_128/vol10_roi_official_segneuron_predictions.h5")
V10_STRIDED_H5 = ROOT / "strided_skipz_cache" / "vol10_strided_skipz_z2_z3.h5"
V10_RAG = ROOT / "shared_rag"
P1_DIR = ROOT / "diag_part1_fair_baselines"
OUT_DIR = ROOT / "diag_e1_e5"


def ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def dense_relabel(lbl: np.ndarray) -> np.ndarray:
    _, inv = np.unique(lbl, return_inverse=True)
    return ro(inv.astype(np.int32))


def prob_to_cost(probs: np.ndarray, beta: float, weights: np.ndarray | None, exp: float) -> np.ndarray:
    p = ro(0.998 * np.clip(probs.astype(np.float64), 0.0, 1.0) + 0.001)
    c = ro(np.log((1.0 - p) / p) + np.log((1.0 - beta) / beta))
    if weights is not None and exp != 0.0:
        w = ro(weights.astype(np.float64) / float(weights.max()))
        if exp != 1.0:
            w = ro(w ** exp)
        c = ro(c * w)
    return c


def rama_qkl(uv: np.ndarray, costs_f64: np.ndarray) -> np.ndarray:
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
    return ro(lbl)


def load_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    model = MNet(1, kn=(32, 64, 96, 128, 256), FMU="sub")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model_weights"] if isinstance(checkpoint, dict) and "model_weights" in checkpoint else checkpoint
    clean_state = OrderedDict((k.replace("module.", "") if "module." in k else k, v) for k, v in state_dict.items())
    model.load_state_dict(clean_state)
    model.to(device)
    model.eval()
    return model


def extract_sheared_patch(
    raw_slab: np.ndarray,
    z_slab_offset: int,
    y_slab_offset: int,
    x_slab_offset: int,
    gz_center: float,
    gy_center: float,
    gx_center: float,
    vy_per_gz: float,
    vx_per_gz: float,
    z_step: int,
    crop_z: int = 20,
    crop_yx: int = 128,
) -> tuple[np.ndarray, int]:
    """Extract a (crop_z, crop_yx, crop_yx) uint8 patch with uniform step `z_step` in global Z,
    where slice index `k_mid = crop_z // 2` lands just above `gz_center` and `k_mid - 1` lands just below `gz_center`,
    and every slice `k` is bilinearly shifted so `(gy_center + dz * vy, gx_center + dz * vx)` maps to `(crop_yx//2, crop_yx//2)`!
    """
    half = crop_yx // 2
    k_mid = crop_z // 2  # interface of interest is between k_mid - 1 and k_mid!
    # Choose integer global Z anchor for k_mid - 1 and k_mid:
    # For z_step=1: gz_lo = floor(gz_center), gz_hi = gz_lo + 1
    # For z_step=2: gz_lo = floor(gz_center) if (za -> za+2) else za, gz_hi = gz_lo + 2!
    gz_lo = int(np.floor(gz_center - 0.5 * (z_step - 1)))
    patch = np.empty((crop_z, crop_yx, crop_yx), dtype=np.float32)
    Z_max, Y_max, X_max = raw_slab.shape

    for k in range(crop_z):
        gz = gz_lo + (k - (k_mid - 1)) * z_step
        sz_i = int(np.clip(gz - z_slab_offset, 0, Z_max - 1))
        dz_from_c = float(gz) - gz_center
        cy_k = (gy_center + dz_from_c * vy_per_gz) - y_slab_offset
        cx_k = (gx_center + dz_from_c * vx_per_gz) - x_slab_offset

        # Fast integer + bilinear subpixel shift on local 132x132 window!
        iy0 = int(np.floor(cy_k)) - half
        ix0 = int(np.floor(cx_k)) - half
        fy = float(cy_k - np.floor(cy_k))
        fx = float(cx_k - np.floor(cx_k))

        ys = np.clip(np.arange(iy0, iy0 + crop_yx + 1), 0, Y_max - 1)
        xs = np.clip(np.arange(ix0, ix0 + crop_yx + 1), 0, X_max - 1)
        win = raw_slab[sz_i][np.ix_(ys, xs)].astype(np.float32)
        patch[k] = (
            (1.0 - fy) * (1.0 - fx) * win[:-1, :-1]
            + (1.0 - fy) * fx * win[:-1, 1:]
            + fy * (1.0 - fx) * win[1:, :-1]
            + fy * fx * win[1:, 1:]
        )
    return patch, k_mid


def main() -> None:
    t0 = time.time()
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

    cnt10 = ro(rest10[:, 11].astype(np.float64))
    p10_rf = ro(np.load(P1_DIR / "vol10_oof_probs.npz")["rf"])
    nl10_rf = rama_qkl(uv10, prob_to_cost(p10_rf, 0.65, cnt10, 0.5))
    dense_seg = dense_relabel(nl10_rf)
    n_seg = int(dense_seg.max()) + 1

    traj = tlqm.build_segment_trajectory_state(dense_seg, sl10, ns10, geom10, ws10.shape[0])
    q1hop = tlqm.build_quotient_1hop_stats(
        uv10, iz10, dense_seg, p10_rf, rest10, pure10,
        traj["seg_zbits"], traj["seg_zspan"], traj["seg_b_mean"], n_seg,
    )
    cands = tlqm.extract_tlqm_candidates_and_features(ws10, dense_seg, ns10, traj, q1hop)

    # Exact Stage-1 segment GT labels on vol10
    ws10_gt = ws10[32:364, 128:1634, 128:1594]
    in10_vox = np.zeros(len(sl10), dtype=np.int64)
    for lz in range(ws10_gt.shape[0]):
        in10_vox += np.bincount(np.asarray(ws10_gt[lz]).ravel(), minlength=len(sl10))
    in10_vox = ro(in10_vox)
    cont10 = np.load(V10_RAG / "contingencies.npz")
    ff, fg, fc = ro(cont10["ful_f"]), ro(cont10["ful_g"]), ro(cont10["ful_c"])
    sf = ro(dense_seg[ff].astype(np.int64))
    u_gt, inv_g = np.unique(fg, return_inverse=True)
    ng = len(u_gt)
    keys = ro(sf * np.int64(ng) + ro(inv_g).astype(np.int64))
    ord_k = ro(np.argsort(keys, kind="mergesort"))
    ks, cs = ro(keys[ord_k]), ro(fc[ord_k])
    st_k = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
    uk = ro(ks[st_k]); uc = ro(np.add.reduceat(cs, st_k))
    s_id = ro((uk // np.int64(ng)).astype(np.int32))
    g_id = ro(u_gt[(uk % np.int64(ng)).astype(np.int64)])
    o2 = ro(np.lexsort((-uc, s_id)))
    so2, go2, co2 = ro(s_id[o2]), ro(g_id[o2]), ro(uc[o2])
    f2 = ro(np.r_[0, np.flatnonzero(so2[1:] != so2[:-1]) + 1])
    smaj = np.zeros(n_seg, dtype=np.uint32); smaj[so2[f2]] = go2[f2]; smaj = ro(smaj)
    stop = np.zeros(n_seg, dtype=np.int64); stop[so2[f2]] = co2[f2]; stop = ro(stop)
    stot = ro(np.bincount(s_id, weights=uc, minlength=n_seg))
    sin_gt = ro(np.bincount(dense_seg, weights=in10_vox, minlength=n_seg))
    spur = ro(stop / np.maximum(stot, 1))
    sfg = ro(stot / np.maximum(sin_gt, 1))
    valid_seg = ro((sin_gt >= 0.5 * traj["seg_vox"]) & (smaj > 0) & (spur >= 0.80) & (sfg >= 0.20))

    u_lo, u_hi = cands["u_lo"], cands["u_hi"]
    valid_pair = ro(valid_seg[u_lo] & valid_seg[u_hi])
    y_merge = ro((smaj[u_lo] == smaj[u_hi]).astype(np.uint8))

    # Sample 2,400 valid pairs (ALL positives + stratified negatives!)
    pos_idx = np.flatnonzero(valid_pair & (y_merge == 1))
    neg_idx = np.flatnonzero(valid_pair & (y_merge == 0))
    rng = np.random.default_rng(42)
    neg_sub = np.sort(rng.choice(neg_idx, size=min(len(neg_idx), len(pos_idx) * 2), replace=False))
    probe_idx = ro(np.sort(np.concatenate([pos_idx, neg_sub])))
    print(f"[probe] testing ALL {len(pos_idx):,} true-merge cands + {len(neg_sub):,} true-cut cands = {len(probe_idx):,} pairs on vol10!", flush=True)

    # Load raw vol10 slab + unaligned aff_z1 & aff_z2
    with h5py.File(V10_H5, "r") as hf:
        meta = json.loads(hf.attrs["metadata_json"])
        raw_path = Path(meta["raw_path"])
        (rz0, rz1), (ry0, ry1), (rx0, rx1) = meta["roi_bbox_zyx_half_open"]
        aff1_z = hf["affs"][0][:]  # uint8 (396, 1762, 1722)
    with h5py.File(V10_STRIDED_H5, "r") as hf2:
        aff2_z = hf2["aff_z2"][:]  # uint8 (396, 1762, 1722)

    with tifffile.TiffFile(raw_path) as tf:
        pages = list(tf.series[0].pages) if hasattr(tf.series[0], "pages") else list(tf.pages)
        z_lo_r, z_hi_r = 0, min(len(pages), rz1 + 40)
        raw_slab = np.empty((z_hi_r - z_lo_r, ry1 - ry0, rx1 - rx0), dtype=np.uint8)
        for gz in range(z_lo_r, z_hi_r):
            raw_slab[gz - z_lo_r] = pages[gz].asarray()[ry0:ry1, rx0:rx1]

    # Lookup endpoint centroids (za, cy_a, cx_a) and (zb, cy_b, cx_b) for every probe candidate!
    # Re-find best interface indices (ia, ib) from traj lookup
    sa_p = ro(cands["sa"][probe_idx])
    sb_p = ro(cands["sb"][probe_idx])
    za_p = ro(cands["za"][probe_idx])
    zb_p = ro(cands["zb"][probe_idx])
    dz_p = ro(cands["dz"][probe_idx])
    ia_p = traj["lookup_sz"](sa_p, za_p)
    ib_p = traj["lookup_sz"](sb_p, zb_p)
    cya, cxa = ro(traj["sz_cy"][ia_p]), ro(traj["sz_cx"][ia_p])
    cyb, cxb = ro(traj["sz_cy"][ib_p]), ro(traj["sz_cx"][ib_p])
    aa_p, ab_p = ro(traj["sz_area"][ia_p]), ro(traj["sz_area"][ib_p])
    rad_p = ro(np.clip(np.sqrt(np.minimum(aa_p, ab_p) / np.pi), 3.0, 24.0))
    shift_px = ro(np.hypot(cyb - cya, cxb - cxa))

    # Measure static unaligned aff_z1 & aff_z2 at the midpoint vs Trajectory-Rectified SegNeuron (stride=1 & stride=2)!
    n_pr = len(probe_idx)
    unaligned_z1 = np.zeros(n_pr, dtype=np.float32)
    unaligned_z2 = np.zeros(n_pr, dtype=np.float32)
    rect_z1_aff = np.zeros(n_pr, dtype=np.float32)
    rect_z2_aff = np.zeros(n_pr, dtype=np.float32)
    rect_z1_bnd = np.zeros(n_pr, dtype=np.float32)
    rect_z2_bnd = np.zeros(n_pr, dtype=np.float32)

    # Disk mask around patch center (64, 64) scaled to neurite radius
    yy_g, xx_g = np.ogrid[:128, :128]
    dist_c = ro(np.hypot(yy_g - 64.0, xx_g - 64.0))

    models = [load_model(CKPT_PATH, torch.device("cuda:0")), load_model(CKPT_PATH, torch.device("cuda:1"))]
    bs = 32
    t_inf = time.time()

    for b0 in range(0, n_pr, bs):
        b1 = min(n_pr, b0 + bs)
        m = b1 - b0
        patches_s1 = np.empty((m, 1, 20, 128, 128), dtype=np.float32)
        patches_s2 = np.empty((m, 1, 20, 128, 128), dtype=np.float32)
        rads_b = []

        for j, idx_loc in enumerate(range(b0, b1)):
            za_i, zb_i, dz_i = int(za_p[idx_loc]), int(zb_p[idx_loc]), int(dz_p[idx_loc])
            ya_i, xa_i = float(cya[idx_loc]), float(cxa[idx_loc])
            yb_i, xb_i = float(cyb[idx_loc]), float(cxb[idx_loc])
            r_i = float(rad_p[idx_loc])
            rads_b.append(r_i)

            # Unaligned static aff1 & aff2 in disk around midpoint
            ym = int(np.clip(round(0.5 * (ya_i + yb_i)), 8, aff1_z.shape[1] - 9))
            xm = int(np.clip(round(0.5 * (xa_i + xb_i)), 8, aff1_z.shape[2] - 9))
            rr = max(2, min(8, int(round(0.6 * r_i))))
            zm1 = min(aff1_z.shape[0] - 1, za_i + 1)
            zm2 = min(aff2_z.shape[0] - 1, za_i + 2)
            unaligned_z1[idx_loc] = float(aff1_z[zm1, ym - rr:ym + rr + 1, xm - rr:xm + rr + 1].mean()) / 255.0
            unaligned_z2[idx_loc] = float(aff2_z[zm2, ym - rr:ym + rr + 1, xm - rr:xm + rr + 1].mean()) / 255.0

            # Candidate linear trajectory connecting (za_i, ya_i, xa_i) -> (zb_i, yb_i, xb_i)
            gz_c = float(rz0) + 0.5 * float(za_i + zb_i)
            gy_c = float(ry0) + 0.5 * (ya_i + yb_i)
            gx_c = float(rx0) + 0.5 * (xa_i + xb_i)
            vy = (yb_i - ya_i) / max(float(dz_i), 1.0)
            vx = (xb_i - xa_i) / max(float(dz_i), 1.0)

            p1, _ = extract_sheared_patch(raw_slab, z_lo_r, ry0, rx0, gz_c, gy_c, gx_c, vy, vx, z_step=1)
            p2, _ = extract_sheared_patch(raw_slab, z_lo_r, ry0, rx0, gz_c, gy_c, gx_c, vy, vx, z_step=2)
            patches_s1[j, 0] = p1 / 255.0
            patches_s2[j, 0] = p2 / 255.0

        # Run s1 on cuda:0 and s2 on cuda:1 in parallel!
        out_s = [None, None]

        def run_gpu(gi: int, arr_np: np.ndarray):
            dev = torch.device(f"cuda:{gi}")
            with torch.no_grad():
                pa, pb = models[gi](torch.from_numpy(arr_np).to(dev))
            out_s[gi] = (pa[:, 0, 9:12].cpu().numpy(), pb[:, 0, 9:12].cpu().numpy())

        import threading
        t_a = threading.Thread(target=run_gpu, args=(0, patches_s1))
        t_b = threading.Thread(target=run_gpu, args=(1, patches_s2))
        t_a.start(); t_b.start(); t_a.join(); t_b.join()

        pa1, pb1 = out_s[0]
        pa2, pb2 = out_s[1]
        for j, idx_loc in enumerate(range(b0, b1)):
            mask_r = dist_c <= max(2.5, 0.65 * rads_b[j])
            # Interface is right at slice k_mid = 10 (9 -> 10); take min/mean across interface 10!
            rect_z1_aff[idx_loc] = float(pa1[j, 1][mask_r].mean())
            rect_z2_aff[idx_loc] = float(pa2[j, 1][mask_r].mean())
            rect_z1_bnd[idx_loc] = float(pb1[j, 0:2][:, mask_r].min(axis=0).mean())
            rect_z2_bnd[idx_loc] = float(pb2[j, 0:2][:, mask_r].min(axis=0).mean())

    infer_s = time.time() - t_inf
    print(f"[probe] ran {n_pr:,} dual-stride rectified patches in {infer_s:.2f}s ({n_pr/infer_s:.1f} pairs/s on 2x4090)!", flush=True)

    ym_pr = ro(y_merge[probe_idx])
    unaligned_z1 = ro(unaligned_z1)
    unaligned_z2 = ro(unaligned_z2)
    rect_z1_aff = ro(rect_z1_aff)
    rect_z2_aff = ro(rect_z2_aff)
    rect_max_aff = ro(np.maximum(rect_z1_aff, rect_z2_aff))

    print("\n=== [1. Direct Raw CNN Score Comparison on Broken/Candidate Interfaces (y_merge=1)] ===", flush=True)
    for name, sc in [
        ("Unaligned static aff_z1 (40nm)", unaligned_z1),
        ("Unaligned static aff_z2 (80nm)", unaligned_z2),
        ("Rectified aff_z1 (40nm, shear-aligned)", rect_z1_aff),
        ("Rectified aff_z2 (80nm, shear-aligned skip)", rect_z2_aff),
        ("Rectified max(aff_z1, aff_z2)", rect_max_aff),
    ]:
        m = pf.binary_edge_metrics(ym_pr, sc)
        med_pos = float(np.median(sc[ym_pr == 1]))
        med_neg = float(np.median(sc[ym_pr == 0]))
        print(f"  {name:44s} | AUC={m['auc']:.4f} AP={m['ap']:.4f} | pos_med={med_pos:.3f} neg_med={med_neg:.3f}", flush=True)

    print("\n=== [2. Stratification by Neurite Lateral Shift (Obliqueness)] ===", flush=True)
    for lo_s, hi_s, lbl_s in [(0.0, 5.0, "Vertical (shift <= 5px)"), (5.0, 12.0, "Moderate (5 < shift <= 12px)"), (12.0, 999.0, "Oblique (shift > 12px)")]:
        sub_m = (shift_px > lo_s) & (shift_px <= hi_s) if lo_s > 0 else (shift_px <= hi_s)
        if int((ym_pr[sub_m] == 1).sum()) < 10 or int((ym_pr[sub_m] == 0).sum()) < 10:
            continue
        m_u2 = pf.binary_edge_metrics(ym_pr[sub_m], unaligned_z2[sub_m])
        m_r1 = pf.binary_edge_metrics(ym_pr[sub_m], rect_z1_aff[sub_m])
        m_r2 = pf.binary_edge_metrics(ym_pr[sub_m], rect_z2_aff[sub_m])
        m_rm = pf.binary_edge_metrics(ym_pr[sub_m], rect_max_aff[sub_m])
        print(
            f"  {lbl_s:30s} (n={int(sub_m.sum()):4d}, pos={int((ym_pr[sub_m]==1).sum()):4d}) | "
            f"Unalign_z2 AUC={m_u2['auc']:.4f} (pos_med={float(np.median(unaligned_z2[sub_m & (ym_pr==1)])):.3f}) -> "
            f"Rect_z1 AUC={m_r1['auc']:.4f} | Rect_z2 AUC={m_r2['auc']:.4f} | Rect_max AUC={m_rm['auc']:.4f} (pos_med={float(np.median(rect_max_aff[sub_m & (ym_pr==1)])):.3f})",
            flush=True,
        )

    # 3. 2-fold spatial OOF comparison on probe_idx: Handcrafted 48-feat vs Minimal 6-feat + Rectified CNN!
    za_pr, zb_pr = cands["za"][probe_idx], cands["zb"][probe_idx]
    f0 = ro((za_pr < 198) & (zb_pr < 198))
    f1 = ro((za_pr >= 198) & (zb_pr >= 198))
    ev_both = ro(f0 | f1)

    X48 = ro(cands["X"][probe_idx])
    X_rect6 = ro(np.column_stack([
        rect_z1_aff, rect_z2_aff, rect_max_aff,
        rect_z1_bnd, rect_z2_bnd,
        cands["X"][probe_idx, 0],   # dz
        cands["X"][probe_idx, 21],  # rmin_shift
        cands["X"][probe_idx, 15],  # norm_emean
        cands["X"][probe_idx, 37],  # coexist_slices
    ]).astype(np.float32))
    X_comb = ro(np.hstack([X48, X_rect6[:, :5]]))

    print("\n=== [3. Strict 2-Fold Spatial OOF Classifier Comparison on vol10 Probe] ===", flush=True)
    for tag, X_f in [
        ("Geometry-only (TLQM-v2 48 handcrafted feats)", X48),
        ("Compact 9-dim (5 Rectified CNN + 4 geom)", X_rect6),
        ("Combined (48 geom + 5 Rectified CNN)", X_comb),
    ]:
        oof = np.zeros(n_pr, dtype=np.float32)
        clf0 = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.05, random_state=42).fit(X_f[f1], ym_pr[f1])
        clf1 = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.05, random_state=42).fit(X_f[f0], ym_pr[f0])
        oof[f0] = clf0.predict_proba(X_f[f0])[:, 1]
        oof[f1] = clf1.predict_proba(X_f[f1])[:, 1]
        met = pf.binary_edge_metrics(ym_pr[ev_both], ro(oof[ev_both]))
        print(f"  {tag:46s} | OOF AUC={met['auc']:.4f} | OOF AP={met['ap']:.4f}", flush=True)


if __name__ == "__main__":
    main()
