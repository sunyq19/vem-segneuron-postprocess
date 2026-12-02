#!/usr/bin/env python3
"""Quick 8-second vol10 audit:
  1. How much of vol10 BaseCC VI (0.3043) and G_ref (0.1483) comes from giant gt=3011 alone vs non-3011 neurites?
  2. Export Top-8 non-3011 neurite Z false breaks (raw EM XZ + XY z & z+1 + aff_z + Stage-1 A/B) for human visual audit!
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


def eval_cont(f, g, c, nl):
    pid = ro(nl[f].astype(np.uint64))
    up, ip = np.unique(pid, return_inverse=True)
    ug, ig = np.unique(g, return_inverse=True)
    np_, ng_ = len(up), len(ug)
    k = ro(ip.astype(np.uint64) * np.uint64(ng_) + ig.astype(np.uint64))
    o = ro(np.argsort(k, kind="mergesort"))
    ks = ro(k[o]); cs = ro(c[o])
    st = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
    uk = ro(ks[st]); pij = ro(np.add.reduceat(cs, st).astype(np.float64))
    rp = ro((uk // np.uint64(ng_)).astype(np.int64))
    cg = ro((uk % np.uint64(ng_)).astype(np.int64))
    N = float(pij.sum())
    ag = ro(np.bincount(cg, weights=pij, minlength=ng_))
    bp = ro(np.bincount(rp, weights=pij, minlength=np_))
    vs = float(np.sum((pij / N) * np.log2(ag[cg] / pij)))
    vm = float(np.sum((pij / N) * np.log2(bp[rp] / pij)))
    return {"vi_total": vs + vm, "vi_split": vs, "vi_merge": vm}


def apply_uf(n_seg, dense_s1, pa, pb):
    parent = np.arange(n_seg, dtype=np.int32)
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x
    for a, b in zip(pa, pb):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            if ra < rb: parent[rb] = ra
            else: parent[ra] = rb
    for i in range(n_seg):
        parent[i] = find(i)
    return ro(parent[dense_s1].astype(np.uint64))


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

    # Check giant GT objects on vol10
    ug, ig = np.unique(ful_g, return_inverse=True)
    gt_sizes = np.bincount(ig, weights=ful_c)
    top5 = np.argsort(-gt_sizes)[:5]
    print("Top-5 GT objects on vol10 (id, voxels, % of volume):", flush=True)
    for i in top5:
        print(f"  gt={int(ug[i]):5d}: {int(gt_sizes[i]):11,d} vox ({100*gt_sizes[i]/N_tot:.2f}%)", flush=True)

    # Quantify exact G_ref split: ONLY gt=3011 vs ONLY non-3011 neurites!
    nl_base = ro(dense_s1.astype(np.uint64))
    valid = ro((vox_AB[:, 0] > 0) & (vox_AB[:, 1] > 0) & (out_iface[:, 18] > 0))
    pos_all = ro(valid & spure[sa] & spure[sb] & (smaj[sa] == smaj[sb]))
    pos_3011 = ro(pos_all & (smaj[sa] == 3011))
    pos_non3011 = ro(pos_all & (smaj[sa] != 3011))

    r_base = eval_cont(ful_f, ful_g, ful_c, nl_base)
    r_all = eval_cont(ful_f, ful_g, ful_c, apply_uf(n_seg, dense_s1, sa[pos_all], sb[pos_all]))
    r_3011 = eval_cont(ful_f, ful_g, ful_c, apply_uf(n_seg, dense_s1, sa[pos_3011], sb[pos_3011]))
    r_non3011 = eval_cont(ful_f, ful_g, ful_c, apply_uf(n_seg, dense_s1, sa[pos_non3011], sb[pos_non3011]))
    print(f"\nPooled vol10 VI decomposition:", flush=True)
    print(f"  BaseCC:            VI={r_base['vi_total']:.4f} [S={r_base['vi_split']:.4f}, M={r_base['vi_merge']:.4f}]", flush=True)
    print(f"  All 1-hop Z pos:   VI={r_all['vi_total']:.4f} (G_ref={r_base['vi_total']-r_all['vi_total']:.4f})", flush=True)
    print(f"  ONLY gt=3011 pos:  VI={r_3011['vi_total']:.4f} (G_3011={r_base['vi_total']-r_3011['vi_total']:.4f}, {100*(r_base['vi_total']-r_3011['vi_total'])/(r_base['vi_total']-r_all['vi_total']):.1f}% of G_ref!)", flush=True)
    print(f"  ONLY non-3011 pos: VI={r_non3011['vi_total']:.4f} (G_neur={r_base['vi_total']-r_non3011['vi_total']:.4f}, {100*(r_base['vi_total']-r_non3011['vi_total'])/(r_base['vi_total']-r_all['vi_total']):.1f}% of G_ref!)", flush=True)

    # Also evaluate strictly on non-3011 voxels!
    m_n3 = ful_g != 3011
    rn_base = eval_cont(ro(ful_f[m_n3]), ro(ful_g[m_n3]), ro(ful_c[m_n3]), nl_base)
    rn_all = eval_cont(ro(ful_f[m_n3]), ro(ful_g[m_n3]), ro(ful_c[m_n3]), apply_uf(n_seg, dense_s1, sa[pos_non3011], sb[pos_non3011]))
    print(f"  Neurite-only (excl gt=3011): Base={rn_base['vi_total']:.4f}[S={rn_base['vi_split']:.4f},M={rn_base['vi_merge']:.4f}] -> Z-pos={rn_all['vi_total']:.4f} (G_ref_neur={rn_base['vi_total']-rn_all['vi_total']:.4f})", flush=True)

    # Export Top-8 non-3011 neurite Z false breaks!
    vA = ro(np.maximum(svox[sa], 1.0)); vB = ro(np.maximum(svox[sb], 1.0))
    vs = ro(vA + vB); q = ro(np.clip(vA / vs, 1e-9, 1.0 - 1e-9)); omq = ro(1.0 - q)
    dvi = ro((vs / N_tot) * (-(q * np.log2(q) + omq * np.log2(omq))))

    idx_n = np.flatnonzero(pos_non3011)
    ord_n = idx_n[np.argsort(-dvi[idx_n])]
    seen = set(); top8 = []
    for ci in ord_n:
        pair = (int(sa[ci]), int(sb[ci]))
        if pair in seen: continue
        seen.add(pair); top8.append(int(ci))
        if len(top8) >= 8: break

    print("\n--- EXACT TOP-8 NON-3011 NEURITE Z FALSE BREAKS ON vol10 ---", flush=True)
    for rk, ci in enumerate(top8):
        a_i, b_i = int(sa[ci]), int(sb[ci])
        print(
            f"  #{rk+1}: F{int(fold_id[ci])} z={int(zc[ci]):3d} (y={yc[ci]:6.1f},x={xc[ci]:6.1f}) "
            f"gt={int(smaj[a_i]):4d} vox=({svox[a_i]:8.0f},{svox[b_i]:8.0f}) dVI={dvi[ci]:.5f} "
            f"area={area[ci]:5.0f}px affz={out_iface[ci,0]:.3f} max={out_iface[ci,3]:.3f} bnd={out_iface[ci,14]:.3f} rf_m={1.0-rf_cut[ci]:.3f}",
            flush=True,
        )

    ws10 = np.load(V10_RAG / "watershed.npy", mmap_mode="r")
    with h5py.File(V10_H5, "r") as hf:
        meta = json.loads(hf.attrs["metadata_json"])
        affz_u8 = hf["affs"][0]
    raw_path = Path(meta["raw_path"])
    (rz0, rz1), (ry0, ry1), (rx0, rx1) = meta["roi_bbox_zyx_half_open"]
    raw_roi = np.empty((rz1 - rz0, ry1 - ry0, rx1 - rx0), dtype=np.uint8)
    with tifffile.TiffFile(raw_path) as tf:
        pages = list(tf.series[0].pages) if hasattr(tf.series[0], "pages") else list(tf.pages)
        for gz in range(rz0, rz1):
            raw_roi[gz - rz0] = pages[gz].asarray()[ry0:ry1, rx0:rx1]

    hz, hx = 12, 96
    def pad2d(arr, th, tw):
        out = np.zeros((th, tw), dtype=arr.dtype)
        h, w = min(th, arr.shape[0]), min(tw, arr.shape[1])
        out[:h, :w] = arr[:h, :w]
        return out

    xz_raw, xz_affz, xz_seg, xy_lo, xy_hi, xys_lo, xys_hi, cmeta = [], [], [], [], [], [], [], []
    for ci in top8:
        zi, yi, xi = int(zc[ci]), int(round(float(yc[ci]))), int(round(float(xc[ci])))
        z0, z1 = max(0, zi - hz), min(raw_roi.shape[0], zi + hz + 1)
        y0, y1 = max(0, yi - hx), min(raw_roi.shape[1], yi + hx + 1)
        x0, x1 = max(0, xi - hx), min(raw_roi.shape[2], xi + hx + 1)
        a_i, b_i = int(sa[ci]), int(sb[ci])
        xz_raw.append(pad2d(raw_roi[z0:z1, yi, x0:x1], 2 * hz + 1, 2 * hx + 1))
        xz_affz.append(pad2d(affz_u8[z0:z1, yi, x0:x1], 2 * hz + 1, 2 * hx + 1))
        sxz = dense_s1[np.asarray(ws10[z0:z1, yi, x0:x1], dtype=np.int64)]
        xz_seg.append(pad2d(np.where(sxz == a_i, 1, np.where(sxz == b_i, 2, 0)).astype(np.uint8), 2 * hz + 1, 2 * hx + 1))
        xy_lo.append(pad2d(raw_roi[zi, y0:y1, x0:x1], 2 * hx + 1, 2 * hx + 1))
        xy_hi.append(pad2d(raw_roi[min(zi + 1, raw_roi.shape[0] - 1), y0:y1, x0:x1], 2 * hx + 1, 2 * hx + 1))
        slo = dense_s1[np.asarray(ws10[zi, y0:y1, x0:x1], dtype=np.int64)]
        shi = dense_s1[np.asarray(ws10[min(zi + 1, raw_roi.shape[0] - 1), y0:y1, x0:x1], dtype=np.int64)]
        xys_lo.append(pad2d(np.where(slo == a_i, 1, np.where(slo == b_i, 2, 0)).astype(np.uint8), 2 * hx + 1, 2 * hx + 1))
        xys_hi.append(pad2d(np.where(shi == a_i, 1, np.where(shi == b_i, 2, 0)).astype(np.uint8), 2 * hx + 1, 2 * hx + 1))
        cmeta.append({
            "fold": int(fold_id[ci]), "zc": zi, "yc": yi, "xc": xi, "gt": int(smaj[a_i]),
            "vox_a": float(svox[a_i]), "vox_b": float(svox[b_i]), "dvi": float(dvi[ci]), "area": float(area[ci]),
            "affz_mean": float(out_iface[ci, 0]), "bnd_min": float(out_iface[ci, 14]), "rf_merge": float(1.0 - rf_cut[ci]),
        })

    np.savez_compressed(
        OUT_DIR / "vol10_top8_non3011_neurite_breaks.npz",
        xz_raw=np.stack(xz_raw), xz_affz=np.stack(xz_affz), xz_seg=np.stack(xz_seg),
        xy_lo=np.stack(xy_lo), xy_hi=np.stack(xy_hi), xys_lo=np.stack(xys_lo), xys_hi=np.stack(xys_hi),
        meta_json=json.dumps(cmeta),
    )
    print(f"[DONE 17f in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
