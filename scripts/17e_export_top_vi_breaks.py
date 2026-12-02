#!/usr/bin/env python3
"""Export the exact Top-8 highest single-pair VI-impact positive Z-contact breaks on vol10
(plus Top-4 largest-impact hard negative Z contacts) with Raw EM, bound, aff_z, Stage-1 masks, and GT.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import h5py
import numpy as np
import tifffile

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
V10_RAG = ROOT / "shared_rag"
V10_H5 = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_official_segneuron_pad32_128_128/vol10_roi_official_segneuron_predictions.h5")
OUT_DIR = ROOT / "diag_mnet_internal_audit"


def ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def seg_gt_purity(n_seg, dense_s1, f, g, c):
    s = ro(dense_s1[f].astype(np.uint64))
    keys = ro((s << np.uint64(32)) | g.astype(np.uint64))
    o = ro(np.argsort(keys, kind="mergesort"))
    ks = ro(keys[o]); cs = ro(c[o])
    st = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
    uk = ro(ks[st]); uc = ro(np.add.reduceat(cs, st))
    us = ro((uk >> np.uint64(32)).astype(np.int64))
    ug = ro((uk & np.uint64(0xFFFFFFFF)).astype(np.int64))
    tot = ro(np.bincount(us, weights=uc, minlength=n_seg).astype(np.float64))
    o2 = ro(np.lexsort((-uc, us)))
    us2 = ro(us[o2]); ug2 = ro(ug[o2]); uc2 = ro(uc[o2])
    f2 = ro(np.r_[0, np.flatnonzero(us2[1:] != us2[:-1]) + 1])
    smaj = np.zeros(n_seg, dtype=np.int64); smax = np.zeros(n_seg, dtype=np.float64)
    smaj[us2[f2]] = ug2[f2]; smax[us2[f2]] = uc2[f2]
    spur = ro(smax / np.maximum(tot, 1.0))
    spure = ro((tot >= 50) & (spur >= 0.85) & (smaj > 0))
    return ro(smaj), spure, ro(tot), spur


def main() -> None:
    t0 = time.time()
    cache = np.load(OUT_DIR / "vol10_zcontacts_same_window_ofn_cache.npz")
    sa = ro(cache["sa"]); sb = ro(cache["sb"])
    zc = ro(cache["zc"]); yc = ro(cache["yc"]); xc = ro(cache["xc"])
    area = ro(cache["area"]); fold_id = ro(cache["fold_id"])
    rf_cut = ro(cache["rf_pm"]); out_iface = ro(cache["out_iface"].astype(np.float32))
    vox_AB = ro(cache["vox_AB"])

    dense_s1 = ro(np.load(OUT_DIR / "vol10_rf12_stage1_dense_cc.npy"))
    n_seg = int(dense_s1.max()) + 1
    cv = np.load(V10_RAG / "contingencies.npz")
    ful_f, ful_g, ful_c = ro(cv["ful_f"]), ro(cv["ful_g"]), ro(cv["ful_c"])
    N_tot = float(ful_c.sum())
    smaj, spure, svox, spur = seg_gt_purity(n_seg, dense_s1, ful_f, ful_g, ful_c)

    # Approximate single-pair VI reduction if pure same-GT pair (sa, sb) is merged:
    # delta_VI_split = ((vA + vB) / N_tot) * h2(vA / (vA + vB))
    valid = ro((vox_AB[:, 0] > 0) & (vox_AB[:, 1] > 0) & (out_iface[:, 18] > 0))
    is_pos = valid & spure[sa] & spure[sb] & (smaj[sa] == smaj[sb])
    is_neg = valid & spure[sa] & spure[sb] & (smaj[sa] != smaj[sb])

    vA = ro(np.maximum(svox[sa], 1.0)); vB = ro(np.maximum(svox[sb], 1.0))
    vs = ro(vA + vB)
    q = ro(np.clip(vA / vs, 1e-9, 1.0 - 1e-9))
    omq = ro(1.0 - q)
    h2 = ro(-(q * np.log2(q) + omq * np.log2(omq)))
    dvi_pair = ro((vs / N_tot) * h2)
    assert float(dvi_pair.min()) >= 0.0 and float(dvi_pair.max()) > 1e-4, (dvi_pair.min(), dvi_pair.max())

    # Pick Top-10 distinct (sa, sb) positive pairs by dvi_pair (and sum top-50 share of G_ref!)
    pos_idx = np.flatnonzero(is_pos)
    ord_p = pos_idx[np.argsort(-dvi_pair[pos_idx])]
    seen = set()
    top_pos = []
    tot_pair_dvi = 0.0
    all_pair_dvis = []
    for ci in ord_p:
        pair = (int(sa[ci]), int(sb[ci]))
        if pair in seen:
            continue
        seen.add(pair)
        all_pair_dvis.append(float(dvi_pair[ci]))
        if len(top_pos) < 12:
            top_pos.append(int(ci))
    all_pair_dvis = np.array(all_pair_dvis)
    print(f"Total unique pure positive Z pairs: {len(all_pair_dvis):,} | sum_dVI_approx={all_pair_dvis.sum():.4f}", flush=True)
    print(f"  Top-10 pairs share: {100*all_pair_dvis[:10].sum()/all_pair_dvis.sum():.1f}% ({all_pair_dvis[:10].sum():.4f} bits)", flush=True)
    print(f"  Top-50 pairs share: {100*all_pair_dvis[:50].sum()/all_pair_dvis.sum():.1f}% ({all_pair_dvis[:50].sum():.4f} bits)", flush=True)
    print(f"  Top-200 pairs share: {100*all_pair_dvis[:200].sum()/all_pair_dvis.sum():.1f}% ({all_pair_dvis[:200].sum():.4f} bits)", flush=True)
    print("\n--- EXACT TOP-12 HIGHEST VI-IMPACT TRUE Z FALSE BREAKS ON vol10 ---", flush=True)
    for rk, ci in enumerate(top_pos):
        a_i, b_i = int(sa[ci]), int(sb[ci])
        print(
            f"  #{rk+1:2d}: fold={int(fold_id[ci])} z={int(zc[ci]):3d} (y={yc[ci]:6.1f},x={xc[ci]:6.1f}) "
            f"pair=({a_i:5d},{b_i:5d}) gt={int(smaj[a_i]):4d} vox=({svox[a_i]:9.0f},{svox[b_i]:9.0f}) "
            f"dVI={dvi_pair[ci]:.5f} area={area[ci]:6.0f}px "
            f"affz_m={out_iface[ci,0]:.3f} affz_max={out_iface[ci,3]:.3f} bnd_min={out_iface[ci,14]:.3f} rf_merge={1.0-rf_cut[ci]:.3f}",
            flush=True,
        )

    # Export Top-8 positive breaks + Top-4 giant-pair hard negatives (highest 1-rf_cut among big negatives!)
    neg_idx = np.flatnonzero(is_neg & (np.minimum(vA, vB) >= 20000) & (area >= 20))
    ord_n = neg_idx[np.argsort(-(1.0 - rf_cut[neg_idx]))]
    seen_n = set(); top_neg = []
    for ci in ord_n:
        pair = (int(sa[ci]), int(sb[ci]))
        if pair in seen_n: continue
        seen_n.add(pair); top_neg.append(int(ci))
        if len(top_neg) >= 4: break

    ws10 = np.load(V10_RAG / "watershed.npy", mmap_mode="r")
    gt10 = np.load(V10_RAG / "gt_roi.npy", mmap_mode="r")
    with h5py.File(V10_H5, "r") as hf:
        meta = json.loads(hf.attrs["metadata_json"])
        affz_u8 = hf["affs"][0]
        bnd_u8 = hf["bound"][:]
    raw_path = Path(meta["raw_path"])
    (rz0, rz1), (ry0, ry1), (rx0, rx1) = meta["roi_bbox_zyx_half_open"]
    raw_roi = np.empty((rz1 - rz0, ry1 - ry0, rx1 - rx0), dtype=np.uint8)
    with tifffile.TiffFile(raw_path) as tf:
        pages = list(tf.series[0].pages) if hasattr(tf.series[0], "pages") else list(tf.pages)
        for gz in range(rz0, rz1):
            raw_roi[gz - rz0] = pages[gz].asarray()[ry0:ry1, rx0:rx1]

    specs = [("top_pos", ci) for ci in top_pos[:8]] + [("hard_big_neg", ci) for ci in top_neg]
    hz, hx = 12, 96  # Wider 25-slice x 193-px XZ and 193x193 XY so full large-axon context is crystal clear!
    def pad2d(arr, th, tw):
        out = np.zeros((th, tw), dtype=arr.dtype)
        h, w = min(th, arr.shape[0]), min(tw, arr.shape[1])
        out[:h, :w] = arr[:h, :w]
        return out

    xz_raw, xz_bnd, xz_affz, xz_seg = [], [], [], []
    xy_raw_lo, xy_raw_hi, xy_seg_lo, xy_seg_hi = [], [], [], []
    cmeta = []
    for kind, ci in specs:
        zi, yi, xi = int(zc[ci]), int(round(float(yc[ci]))), int(round(float(xc[ci])))
        z0, z1 = max(0, zi - hz), min(raw_roi.shape[0], zi + hz + 1)
        y0, y1 = max(0, yi - hx), min(raw_roi.shape[1], yi + hx + 1)
        x0, x1 = max(0, xi - hx), min(raw_roi.shape[2], xi + hx + 1)
        sa_i, sb_i = int(sa[ci]), int(sb[ci])

        xz_raw.append(pad2d(raw_roi[z0:z1, yi, x0:x1], 2 * hz + 1, 2 * hx + 1))
        xz_bnd.append(pad2d(bnd_u8[z0:z1, yi, x0:x1], 2 * hz + 1, 2 * hx + 1))
        xz_affz.append(pad2d(affz_u8[z0:z1, yi, x0:x1], 2 * hz + 1, 2 * hx + 1))
        sxz = dense_s1[np.asarray(ws10[z0:z1, yi, x0:x1], dtype=np.int64)]
        xz_seg.append(pad2d(np.where(sxz == sa_i, 1, np.where(sxz == sb_i, 2, 0)).astype(np.uint8), 2 * hz + 1, 2 * hx + 1))

        xy_raw_lo.append(pad2d(raw_roi[zi, y0:y1, x0:x1], 2 * hx + 1, 2 * hx + 1))
        xy_raw_hi.append(pad2d(raw_roi[min(zi + 1, raw_roi.shape[0] - 1), y0:y1, x0:x1], 2 * hx + 1, 2 * hx + 1))
        slo = dense_s1[np.asarray(ws10[zi, y0:y1, x0:x1], dtype=np.int64)]
        shi = dense_s1[np.asarray(ws10[min(zi + 1, raw_roi.shape[0] - 1), y0:y1, x0:x1], dtype=np.int64)]
        xy_seg_lo.append(pad2d(np.where(slo == sa_i, 1, np.where(slo == sb_i, 2, 0)).astype(np.uint8), 2 * hx + 1, 2 * hx + 1))
        xy_seg_hi.append(pad2d(np.where(shi == sa_i, 1, np.where(shi == sb_i, 2, 0)).astype(np.uint8), 2 * hx + 1, 2 * hx + 1))
        cmeta.append({
            "kind": kind, "fold": int(fold_id[ci]), "zc": zi, "yc": yi, "xc": xi,
            "sa": sa_i, "sb": sb_i, "gt_a": int(smaj[sa_i]), "gt_b": int(smaj[sb_i]),
            "vox_a": float(svox[sa_i]), "vox_b": float(svox[sb_i]),
            "dvi": float(dvi_pair[ci]), "area": float(area[ci]),
            "affz_mean": float(out_iface[ci, 0]), "affz_max": float(out_iface[ci, 3]),
            "bnd_min": float(out_iface[ci, 14]), "rf_merge": float(1.0 - rf_cut[ci]),
        })

    out_p = OUT_DIR / "vol10_top_vi_breaks_visual.npz"
    np.savez_compressed(
        out_p,
        xz_raw=np.stack(xz_raw), xz_bnd=np.stack(xz_bnd), xz_affz=np.stack(xz_affz), xz_seg=np.stack(xz_seg),
        xy_raw_lo=np.stack(xy_raw_lo), xy_raw_hi=np.stack(xy_raw_hi),
        xy_seg_lo=np.stack(xy_seg_lo), xy_seg_hi=np.stack(xy_seg_hi),
        meta_json=json.dumps(cmeta),
    )
    print(f"\n[DONE 17e in {time.time()-t0:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
