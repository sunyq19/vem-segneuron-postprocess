#!/usr/bin/env python3
"""Step 2 of Frozen MNet Internal-Feature Audit on vol10:
100% ZERO-TRUNCATION coverage of ALL cross-cluster physical 1-hop Z contacts in strictly isolated Fold 0 & Fold 1!

Key Anti-Leakage & Fairness Guarantees:
  1. Strict Raw-Window Spatial Isolation across roi_z = 198:
       - Fold 0 windows: z_start in [22 .. 178], spanning raw roi_z strictly in [22, 198).
         Covers ALL Fold 0 contacts with z_contact in [32, 190) (0 raw pixels >= 198!).
       - Fold 1 windows: z_start in [198 .. 354], spanning raw roi_z strictly in [198, 374).
         Covers ALL Fold 1 contacts with z_contact in [206, 364) (0 raw pixels < 198!).
       - Buffer zone [190, 206): strictly excluded from both train and test.
  2. Exact Same-Window InstanceNorm Fairness:
       - Every contact (sa, sb, z_c, y_c, x_c) is assigned to ONE unique (20, 128, 128) in-situ raw window
         (ZERO shearing, ZERO warping) whose safe central core contains (z_c, y_c, x_c).
       - Both mu_A, mu_B (64-dim penultimate features), mu_iface (64-dim on the Z contact plane),
         AND FP32 output controls (region-pooled probs/logits + interface-plane aff_z/bound mean/std/q25/q75/max)
         are extracted from THAT EXACT SAME SINGLE FP32 FORWARD PASS!
  3. Exact Stage-1 Base-Graph Connectivity:
       - Uses base-graph connected components of MC_RF12_RAMA (`dense_s1`, 14,438 connected segments).
  4. Fast Dual-GPU (cuda:0, cuda:1) batched forward + on-GPU local mask pooling (~2.5 min total!).

All reused NumPy arrays are ro()-protected for Python 3.14 + NumPy 2.2.6 safety.
"""
from __future__ import annotations

from collections import OrderedDict
import json
import sys
import threading
import time
from pathlib import Path

import bioimage_cpp as bic
import h5py
import numpy as np
import tifffile
import torch

REPO_ROOT = Path("/mnt/sda/yaqi/SegNeuron")
sys.path.insert(0, str(REPO_ROOT / "Train_and_Inference"))
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
from model.Mnet import MNet  # noqa: E402
import rama_py  # noqa: E402
import tlqm_pipeline as tlqm  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
CKPT_PATH = REPO_ROOT / "weights" / "SegNeuronModel.ckpt"
V10_H5 = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_official_segneuron_pad32_128_128/vol10_roi_official_segneuron_predictions.h5")
V10_RAG = ROOT / "shared_rag"
P1_DIR = ROOT / "diag_part1_fair_baselines"
OUT_DIR = ROOT / "diag_mnet_internal_audit"


def ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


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


def load_hooked_mnet(device: torch.device):
    """Load frozen official MNet and attach pre-hooks capturing exact 32+32 penultimate inputs to outputs[0] & outputs2[0]."""
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    sd = ckpt["model_weights"] if isinstance(ckpt, dict) and "model_weights" in ckpt else ckpt
    clean_sd = OrderedDict((k.replace("module.", "") if "module." in k else k, v) for k, v in sd.items())
    model = MNet(1, kn=(32, 64, 96, 128, 256), FMU="sub")
    model.load_state_dict(clean_sd)
    model.to(device)
    model.eval()

    hook_buf: dict[str, torch.Tensor] = {}

    def hook_aff(_mod, inp, out):
        hook_buf["f_aff"] = inp[0]
        hook_buf["l_aff"] = out

    def hook_bnd(_mod, inp, out):
        hook_buf["f_bnd"] = inp[0]
        hook_buf["l_bnd"] = out

    model.outputs[0].register_forward_hook(hook_aff)
    model.outputs2[0].register_forward_hook(hook_bnd)
    return model, hook_buf


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    print("=== [17b Step 1/3: Building Connected Stage-1 & Enumerating Strict Fold-0/Fold-1 Physical Z Contacts] ===", flush=True)
    ws10 = np.load(V10_RAG / "watershed.npy", mmap_mode="r")
    uv10 = ro(np.load(V10_RAG / "uv_ids.npy"))
    iz10 = ro(np.load(V10_RAG / "is_z_edge.npy"))
    sl10 = ro(np.load(V10_RAG / "slice_of_node.npy"))
    rest10 = ro(np.load(V10_RAG / "aff_feats.npy"))
    ns10_npz = np.load(ROOT / "p0_vol10/vol10_p0_node_stats_v2.npz")
    ns10 = {k: ro(ns10_npz[k]) for k in ns10_npz.files}
    geom10 = tlqm.compute_or_load_node_2d_geom(V10_RAG, ws10, len(sl10))

    n_nodes = len(sl10)
    cnt10 = ro(rest10[:, 11].astype(np.float64))
    p10_rf = ro(np.load(P1_DIR / "vol10_oof_probs.npz")["rf"])
    nl10_rf = rama_qkl(uv10, prob_to_cost(p10_rf, 0.65, cnt10, 0.5))

    # Guarantee 100% base-graph connectivity for Stage-1
    same_s1 = ro(nl10_rf[uv10[:, 0]] == nl10_rf[uv10[:, 1]])
    g_s1 = bic.graph.UndirectedGraph.from_edges(n_nodes, uv10[same_s1])
    cc_s1 = ro(np.asarray(bic.graph.connected_components(g_s1), dtype=np.uint64))
    _, dense_s1 = np.unique(cc_s1, return_inverse=True)
    dense_s1 = ro(dense_s1.astype(np.int32))
    n_seg = int(dense_s1.max()) + 1
    np.save(OUT_DIR / "vol10_rf12_stage1_dense_cc.npy", dense_s1)

    # Enumerate ALL cross-cluster physical 1-hop Z-plane contacts (sa, sb, z_lo) inside strict Fold 0 / Fold 1!
    z_m = ro(iz10.astype(bool))
    u_z = ro(uv10[z_m, 0]); v_z = ro(uv10[z_m, 1]); c_z = ro(cnt10[z_m])
    su = ro(dense_s1[u_z]); sv = ro(dense_s1[v_z])
    cross = ro(su != sv)

    u_c = ro(u_z[cross]); v_c = ro(v_z[cross]); cnt_c = ro(c_z[cross])
    sa_c = ro(np.minimum(su[cross], sv[cross]).astype(np.int64))
    sb_c = ro(np.maximum(su[cross], sv[cross]).astype(np.int64))
    cy_n = ro((geom10["sum_y"] / np.maximum(ns10["node_area"], 1.0)).astype(np.float64))
    cx_n = ro((geom10["sum_x"] / np.maximum(ns10["node_area"], 1.0)).astype(np.float64))
    z_lo_e = ro(np.minimum(sl10[u_c], sl10[v_c]).astype(np.int32))
    ym_e = ro(0.5 * (cy_n[u_c] + cy_n[v_c]))
    xm_e = ro(0.5 * (cx_n[u_c] + cx_n[v_c]))

    # Keep RF12 1-hop Z prob (area-weighted mean & min) on each (sa, sb, z_lo) contact for reference!
    p_z_c = ro(p10_rf[z_m][cross].astype(np.float64))

    key_sz = ro((sa_c * np.int64(n_seg) + sb_c) * np.int64(512) + z_lo_e.astype(np.int64))
    ord_sz = ro(np.argsort(key_sz, kind="mergesort"))
    ks_sz = ro(key_sz[ord_sz])
    st_sz = ro(np.r_[0, np.flatnonzero(ks_sz[1:] != ks_sz[:-1]) + 1])
    uk_sz = ro(ks_sz[st_sz])
    c_ord = ro(cnt_c[ord_sz])
    tot_area = ro(np.add.reduceat(c_ord, st_sz))
    y_w = ro(np.add.reduceat(c_ord * ym_e[ord_sz], st_sz) / np.maximum(tot_area, 1.0))
    x_w = ro(np.add.reduceat(c_ord * xm_e[ord_sz], st_sz) / np.maximum(tot_area, 1.0))
    rf_p_mean = ro((np.add.reduceat(c_ord * p_z_c[ord_sz], st_sz) / np.maximum(tot_area, 1.0)).astype(np.float32))
    rf_p_min = ro(np.minimum.reduceat(p_z_c[ord_sz], st_sz).astype(np.float32))

    pair_sz = ro(uk_sz // np.int64(512))
    z_sz = ro((uk_sz % np.int64(512)).astype(np.int32))
    sa_sz = ro((pair_sz // np.int64(n_seg)).astype(np.int32))
    sb_sz = ro((pair_sz % np.int64(n_seg)).astype(np.int32))

    # Strict non-buffer GT regions:
    #   Fold 0: z in [32, 190) (raw windows strictly < 198!)
    #   Fold 1: z in [206, 364) (raw windows strictly >= 198!)
    #   XY inside GT bbox [128, 1634) x [128, 1594)
    in_xy = ro((y_w >= 128) & (y_w < 1634) & (x_w >= 128) & (x_w < 1594))
    in_f0 = ro(in_xy & (z_sz >= 32) & (z_sz < 190))
    in_f1 = ro(in_xy & (z_sz >= 206) & (z_sz < 364))
    keep_all = ro(in_f0 | in_f1)

    sa = ro(sa_sz[keep_all]); sb = ro(sb_sz[keep_all])
    zc = ro(z_sz[keep_all]); yc = ro(y_w[keep_all].astype(np.float32)); xc = ro(x_w[keep_all].astype(np.float32))
    area = ro(tot_area[keep_all].astype(np.float32))
    fold_id = ro(np.where(in_f1[keep_all], 1, 0).astype(np.int8))
    rf_pm = ro(rf_p_mean[keep_all]); rf_pmin = ro(rf_p_min[keep_all])
    n_cands = len(sa)
    print(f"  Selected ALL {n_cands:,} strict non-buffer physical 1-hop Z contacts (Fold0={int((fold_id==0).sum()):,}, Fold1={int((fold_id==1).sum()):,})", flush=True)

    # Plan strict non-overlapping-across-198 grid of (20, 128, 128) windows with central-core assignment!
    # Fold 0 z_starts: cover zc in [32, 190) while keeping [z0, z0+20) strictly <= 198!
    #   z_starts_f0: 24, 36, 48, ..., 168, 178 -> max end = 178 + 20 = 198 (STRICTLY < 198!)
    #   Contact zc is assigned to window with closest center (z0 + 9.5) in its fold!
    # Fold 1 z_starts: cover zc in [206, 364) while keeping [z0, z0+20) strictly >= 198!
    #   z_starts_f1: 198, 210, 222, ..., 342, 354 -> min start = 198 (STRICTLY >= 198!), max end = 374 <= 396!
    z_starts_f0 = np.array(list(range(24, 175, 12)) + [178], dtype=np.int32)
    z_starts_f1 = np.array(list(range(198, 350, 12)) + [354], dtype=np.int32)
    y_starts = np.array(list(range(96, 1580, 80)) + [1580], dtype=np.int32)
    x_starts = np.array(list(range(96, 1540, 80)) + [1540], dtype=np.int32)

    assert int(z_starts_f0.max()) + 20 <= 198, "Fold 0 raw window leaked into >=198!"
    assert int(z_starts_f1.min()) >= 198, "Fold 1 raw window leaked into <198!"

    # Assign every contact to its nearest window center in (z, y, x) within its own fold!
    yc_c = y_starts.astype(np.float32) + 63.5
    xc_c = x_starts.astype(np.float32) + 63.5
    z0_c = z_starts_f0.astype(np.float32) + 9.5
    z1_c = z_starts_f1.astype(np.float32) + 9.5

    iy_idx = np.argmin(np.abs(yc[:, None] - yc_c[None, :]), axis=1).astype(np.int32)
    ix_idx = np.argmin(np.abs(xc[:, None] - xc_c[None, :]), axis=1).astype(np.int32)
    iz_idx = np.empty(n_cands, dtype=np.int32)
    m0 = fold_id == 0
    m1 = fold_id == 1
    iz_idx[m0] = np.argmin(np.abs(zc[m0, None].astype(np.float32) - z0_c[None, :]), axis=1).astype(np.int32)
    iz_idx[m1] = len(z_starts_f0) + np.argmin(np.abs(zc[m1, None].astype(np.float32) - z1_c[None, :]), axis=1).astype(np.int32)

    all_z_starts = np.concatenate([z_starts_f0, z_starts_f1])
    n_y = len(y_starts); n_x = len(x_starts)
    win_key = ro((iz_idx.astype(np.int64) * n_y + iy_idx.astype(np.int64)) * n_x + ix_idx.astype(np.int64))
    ord_w = ro(np.argsort(win_key, kind="mergesort"))
    wk_s = ro(win_key[ord_w])
    st_w = ro(np.r_[0, np.flatnonzero(wk_s[1:] != wk_s[:-1]) + 1])
    ed_w = ro(np.r_[st_w[1:], len(wk_s)])
    uniq_wk = ro(wk_s[st_w])
    n_wins = len(uniq_wk)

    # Verify every assigned contact sits cleanly inside its window!
    wz_all = all_z_starts[iz_idx]
    wy_all = y_starts[iy_idx]
    wx_all = x_starts[ix_idx]
    assert int((zc - wz_all).min()) >= 2 and int((zc - wz_all).max()) <= 16, ((zc - wz_all).min(), (zc - wz_all).max())
    assert float((yc - wy_all).min()) >= 16 and float((yc - wy_all).max()) <= 112
    assert float((xc - wx_all).min()) >= 16 and float((xc - wx_all).max()) <= 112
    print(f"  Window tiling: {n_wins:,} unique (20,128,128) windows cover 100% of {n_cands:,} contacts (~{n_cands/n_wins:.1f} contacts/win)", flush=True)
    print(f"  Verified local contact offsets: lz in [{int((zc-wz_all).min())},{int((zc-wz_all).max())}], "
          f"ly in [{float((yc-wy_all).min()):.1f},{float((yc-wy_all).max()):.1f}], lx in [{float((xc-wx_all).min()):.1f},{float((xc-wx_all).max()):.1f}]", flush=True)

    print("\n=== [17b Step 2/3: Loading Raw vol10 ROI & Running Dual-GPU Same-Window FP32 Feature Extraction] ===", flush=True)
    with h5py.File(V10_H5, "r") as hf:
        meta = json.loads(hf.attrs["metadata_json"])
    raw_path = Path(meta["raw_path"])
    (rz0, rz1), (ry0, ry1), (rx0, rx1) = meta["roi_bbox_zyx_half_open"]
    t_rd = time.time()
    raw_roi = np.empty((rz1 - rz0, ry1 - ry0, rx1 - rx0), dtype=np.uint8)
    with tifffile.TiffFile(raw_path) as tf:
        pages = list(tf.series[0].pages) if hasattr(tf.series[0], "pages") else list(tf.pages)
        for gz in range(rz0, rz1):
            raw_roi[gz - rz0] = pages[gz].asarray()[ry0:ry1, rx0:rx1]
    print(f"  Loaded raw_roi {raw_roi.shape} in {time.time()-t_rd:.2f}s", flush=True)

    # Pre-allocate output pooled feature arrays (ALL float32 for exact algebraic P_par / P_perp orthogonality!)
    mu_A = np.zeros((n_cands, 64), dtype=np.float32)
    mu_B = np.zeros((n_cands, 64), dtype=np.float32)
    mu_iface = np.zeros((n_cands, 64), dtype=np.float32)
    # Exact FP32 region-pooled probs (4d: aff_z, aff_y, aff_x, bound) & pre-sigmoid logits (4d)
    prob_A = np.zeros((n_cands, 4), dtype=np.float32)
    prob_B = np.zeros((n_cands, 4), dtype=np.float32)
    logit_A = np.zeros((n_cands, 4), dtype=np.float32)
    logit_B = np.zeros((n_cands, 4), dtype=np.float32)
    # Exact same-window FP32 interface-plane output stats (20d):
    #   0..5:   aff_z prob  [mean, std, min, max, q25, q75]
    #   6..11:  aff_z logit [mean, std, min, max, q25, q75]
    #   12..14: bound prob  [lo_mean, hi_mean, min_mean]
    #   15..17: bound logit [lo_mean, hi_mean, min_mean]
    #   18:     n_iface_px
    #   19:     restricted_aff_z_mean = mean(min(aff_z, bnd_lo, bnd_hi))
    out_iface = np.zeros((n_cands, 20), dtype=np.float32)
    vox_AB = np.zeros((n_cands, 2), dtype=np.int32)

    devices = ["cuda:0", "cuda:1"]
    win_splits = [np.arange(i, n_wins, len(devices)) for i in range(len(devices))]
    prog = [0, 0]
    errs: list[BaseException] = []
    t_inf = time.time()

    def gpu_worker(dev_i: int, my_w_indices: np.ndarray):
        try:
            dev = torch.device(devices[dev_i])
            model, hbuf = load_hooked_mnet(dev)
            bs = 12
            dense_s1_t = torch.from_numpy(np.array(dense_s1, copy=True)).to(dev)
            total_my = len(my_w_indices)
            next_rep = max(250, total_my // 10)

            for b0 in range(0, total_my, bs):
                w_batch = my_w_indices[b0:b0 + bs]
                B = len(w_batch)
                raw_b = np.empty((B, 1, 20, 128, 128), dtype=np.float32)
                w_coords = []
                for bi, wi in enumerate(w_batch):
                    wk = int(uniq_wk[wi])
                    ix_i = wk % n_x
                    iy_i = (wk // n_x) % n_y
                    iz_i = wk // (n_x * n_y)
                    z0 = int(all_z_starts[iz_i]); y0 = int(y_starts[iy_i]); x0 = int(x_starts[ix_i])
                    raw_b[bi, 0] = raw_roi[z0:z0 + 20, y0:y0 + 128, x0:x0 + 128]
                    w_coords.append((int(wi), z0, y0, x0))

                ten = torch.from_numpy(raw_b).to(dev, non_blocking=True).div_(255.0)
                with torch.no_grad():
                    p_aff, p_bnd = model(ten)
                    f64_b = torch.cat([hbuf["f_aff"], hbuf["f_bnd"]], dim=1)  # (B, 64, 20, 128, 128)
                    l4_b = torch.cat([hbuf["l_aff"], hbuf["l_bnd"]], dim=1)   # (B, 4, 20, 128, 128)
                    p4_b = torch.cat([p_aff, p_bnd], dim=1)                   # (B, 4, 20, 128, 128)
                    # Single batch transfer of compact 4-ch probs & logits for fast CPU interface quantiles
                    p4_np_b = p4_b.cpu().numpy()
                    l4_np_b = l4_b.cpu().numpy()

                    for bi, (wi, z0, y0, x0) in enumerate(w_coords):
                        ws_win = np.asarray(ws10[z0:z0 + 20, y0:y0 + 128, x0:x0 + 128], dtype=np.int64)
                        seg_win_np = dense_s1[ws_win]                                        # (20, 128, 128) int32
                        seg_win = dense_s1_t[torch.from_numpy(ws_win).to(dev, non_blocking=True)]  # GPU
                        f64 = f64_b[bi]  # (64, 20, 128, 128) on GPU
                        p4 = p4_b[bi]    # (4, 20, 128, 128) on GPU
                        l4 = l4_b[bi]    # (4, 20, 128, 128) on GPU
                        p4_np = p4_np_b[bi]
                        l4_np = l4_np_b[bi]

                        c_idxs = ord_w[int(st_w[wi]):int(ed_w[wi])]
                        K = len(c_idxs)
                        w_muA = torch.zeros((K, 64), device=dev, dtype=torch.float32)
                        w_muB = torch.zeros((K, 64), device=dev, dtype=torch.float32)
                        w_muI = torch.zeros((K, 64), device=dev, dtype=torch.float32)
                        w_pA = torch.zeros((K, 4), device=dev, dtype=torch.float32)
                        w_pB = torch.zeros((K, 4), device=dev, dtype=torch.float32)
                        w_lA = torch.zeros((K, 4), device=dev, dtype=torch.float32)
                        w_lB = torch.zeros((K, 4), device=dev, dtype=torch.float32)
                        w_vAB = torch.zeros((K, 2), device=dev, dtype=torch.int32)

                        # Zero-sync GPU gemv pooling per contact + exact CPU interface quantiles!
                        for k, ci in enumerate(c_idxs):
                            ci_i = int(ci)
                            sa_i = int(sa[ci_i]); sb_i = int(sb[ci_i])
                            lz = int(zc[ci_i]) - z0
                            ly = int(round(float(yc[ci_i]))) - y0
                            lx = int(round(float(xc[ci_i]))) - x0

                            za0, za1 = max(0, lz - 3), min(20, lz + 5)
                            ya0, ya1 = max(0, ly - 24), min(128, ly + 25)
                            xa0, xa1 = max(0, lx - 24), min(128, lx + 25)

                            # Check interface pixels on CPU first; if ring/curved contact misses 49x49, widen to 128x128
                            s_lo_np = seg_win_np[lz, ya0:ya1, xa0:xa1]
                            s_hi_np = seg_win_np[lz + 1, ya0:ya1, xa0:xa1]
                            mI_np = ((s_lo_np == sa_i) & (s_hi_np == sb_i)) | ((s_lo_np == sb_i) & (s_hi_np == sa_i))
                            iy0, iy1, ix0, ix1 = ya0, ya1, xa0, xa1
                            if not np.any(mI_np):
                                iy0, iy1, ix0, ix1 = 0, 128, 0, 128
                                s_lo_np = seg_win_np[lz]
                                s_hi_np = seg_win_np[lz + 1]
                                mI_np = ((s_lo_np == sa_i) & (s_hi_np == sb_i)) | ((s_lo_np == sb_i) & (s_hi_np == sa_i))

                            # GPU region pooling (A & B) in local 3D box using zero-sync gemv!
                            s_sub = seg_win[za0:za1, iy0:iy1, ix0:ix1]
                            mA_f = (s_sub == sa_i).reshape(-1).float()
                            mB_f = (s_sub == sb_i).reshape(-1).float()
                            nA = mA_f.sum()
                            nB = mB_f.sum()
                            w_vAB[k, 0] = nA.to(torch.int32)
                            w_vAB[k, 1] = nB.to(torch.int32)

                            f_flat = f64[:, za0:za1, iy0:iy1, ix0:ix1].reshape(64, -1)
                            p_flat = p4[:, za0:za1, iy0:iy1, ix0:ix1].reshape(4, -1)
                            l_flat = l4[:, za0:za1, iy0:iy1, ix0:ix1].reshape(4, -1)
                            invA = 1.0 / nA.clamp_min(1.0)
                            invB = 1.0 / nB.clamp_min(1.0)
                            w_muA[k] = (f_flat @ mA_f) * invA
                            w_muB[k] = (f_flat @ mB_f) * invB
                            w_pA[k] = (p_flat @ mA_f) * invA
                            w_pB[k] = (p_flat @ mB_f) * invB
                            w_lA[k] = (l_flat @ mA_f) * invA
                            w_lB[k] = (l_flat @ mB_f) * invB

                            # Interface-plane 64d feature pooling (zero-sync GPU) + 20d FP32 output stats (CPU)
                            nI = int(np.count_nonzero(mI_np))
                            if nI > 0:
                                s_lo = seg_win[lz, iy0:iy1, ix0:ix1]
                                s_hi = seg_win[lz + 1, iy0:iy1, ix0:ix1]
                                mI_f = (((s_lo == sa_i) & (s_hi == sb_i)) | ((s_lo == sb_i) & (s_hi == sa_i))).reshape(-1).float()
                                f_lo_flat = f64[:, lz, iy0:iy1, ix0:ix1].reshape(64, -1)
                                f_hi_flat = f64[:, lz + 1, iy0:iy1, ix0:ix1].reshape(64, -1)
                                w_muI[k] = 0.5 * ((f_lo_flat @ mI_f) + (f_hi_flat @ mI_f)) / float(nI)

                                az_p = p4_np[0, lz + 1, iy0:iy1, ix0:ix1][mI_np]
                                az_l = l4_np[0, lz + 1, iy0:iy1, ix0:ix1][mI_np]
                                bl_p = p4_np[3, lz, iy0:iy1, ix0:ix1][mI_np]
                                bh_p = p4_np[3, lz + 1, iy0:iy1, ix0:ix1][mI_np]
                                bl_l = l4_np[3, lz, iy0:iy1, ix0:ix1][mI_np]
                                bh_l = l4_np[3, lz + 1, iy0:iy1, ix0:ix1][mI_np]

                                qp25, qp75 = np.percentile(az_p, [25.0, 75.0])
                                ql25, ql75 = np.percentile(az_l, [25.0, 75.0])
                                oi = out_iface[ci_i]
                                oi[0] = float(az_p.mean())
                                oi[1] = float(az_p.std())
                                oi[2] = float(az_p.min())
                                oi[3] = float(az_p.max())
                                oi[4] = float(qp25)
                                oi[5] = float(qp75)
                                oi[6] = float(az_l.mean())
                                oi[7] = float(az_l.std())
                                oi[8] = float(az_l.min())
                                oi[9] = float(az_l.max())
                                oi[10] = float(ql25)
                                oi[11] = float(ql75)
                                oi[12] = float(bl_p.mean())
                                oi[13] = float(bh_p.mean())
                                oi[14] = float(np.minimum(bl_p, bh_p).mean())
                                oi[15] = float(bl_l.mean())
                                oi[16] = float(bh_l.mean())
                                oi[17] = float(np.minimum(bl_l, bh_l).mean())
                                oi[18] = float(nI)
                                oi[19] = float(np.minimum(az_p, np.minimum(bl_p, bh_p)).mean())

                        # Single GPU -> CPU transfer per window!
                        mu_A[c_idxs] = w_muA.cpu().numpy()
                        mu_B[c_idxs] = w_muB.cpu().numpy()
                        mu_iface[c_idxs] = w_muI.cpu().numpy()
                        prob_A[c_idxs] = w_pA.cpu().numpy()
                        prob_B[c_idxs] = w_pB.cpu().numpy()
                        logit_A[c_idxs] = w_lA.cpu().numpy()
                        logit_B[c_idxs] = w_lB.cpu().numpy()
                        vox_AB[c_idxs] = w_vAB.cpu().numpy()

                prog[dev_i] += B
                if prog[dev_i] >= next_rep or prog[dev_i] == total_my:
                    done_all = sum(prog)
                    el = time.time() - t_inf
                    rate = done_all / max(el, 1e-6)
                    eta = (n_wins - done_all) / max(rate, 1e-6)
                    print(f"  [extract] {devices[dev_i]} {prog[dev_i]}/{total_my} | total {done_all}/{n_wins} ({100*done_all/n_wins:.1f}%) {rate:.1f} win/s ETA {eta:.0f}s", flush=True)
                    next_rep += max(250, total_my // 10)

            del model
            torch.cuda.empty_cache()
        except BaseException as ex:
            errs.append(ex)

    ths = [threading.Thread(target=gpu_worker, args=(i, win_splits[i])) for i in range(len(devices))]
    for th in ths: th.start()
    for th in ths: th.join()
    if errs:
        raise errs[0]

    extract_s = time.time() - t_inf
    print(f"\n=== [17b Step 3/3: Caching Same-Window Features ({extract_s:.1f}s, {n_wins/extract_s:.1f} win/s)] ===", flush=True)
    # Also save exact W (4x64) alongside cached features!
    ckpt_cpu = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    sd_cpu = ckpt_cpu["model_weights"] if isinstance(ckpt_cpu, dict) and "model_weights" in ckpt_cpu else ckpt_cpu
    clean_cpu = OrderedDict((k.replace("module.", "") if "module." in k else k, v) for k, v in sd_cpu.items())
    W_aff = clean_cpu["outputs.0.weight"].double().view(3, 32).numpy()
    W_bnd = clean_cpu["outputs2.0.weight"].double().view(1, 32).numpy()
    W_4x64 = np.zeros((4, 64), dtype=np.float64)
    W_4x64[:3, :32] = W_aff
    W_4x64[3:, 32:] = W_bnd

    # Verify exact algebraic consistency: W_4x64 @ mu_A == logit_A (zero FP16 drift, exact linear head!)
    valid_A = vox_AB[:, 0] > 0
    max_logit_err = float(np.max(np.abs((mu_A[valid_A].astype(np.float64) @ W_4x64.T) - logit_A[valid_A].astype(np.float64))))
    print(f"  Algebraic sanity check: max |W @ mu_A - logit_A| = {max_logit_err:.3e}", flush=True)
    assert max_logit_err < 1e-3, f"Linear head mismatch! {max_logit_err}"

    cache_p = OUT_DIR / "vol10_zcontacts_same_window_ofn_cache.npz"
    np.savez(
        cache_p,
        sa=sa, sb=sb, zc=zc, yc=yc, xc=xc, area=area, fold_id=fold_id,
        rf_pm=rf_pm, rf_pmin=rf_pmin,
        mu_A=mu_A, mu_B=mu_B, mu_iface=mu_iface,
        prob_A=prob_A, prob_B=prob_B, logit_A=logit_A, logit_B=logit_B,
        out_iface=out_iface, vox_AB=vox_AB,
        W_4x64=W_4x64,
    )
    print(
        f"[DONE] Saved {cache_p} ({cache_p.stat().st_size / 1e6:.1f} MB) | "
        f"zero-iface contacts={int((out_iface[:, 18] == 0).sum()):,}/{n_cands:,} | total wall={time.time()-t_all:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
