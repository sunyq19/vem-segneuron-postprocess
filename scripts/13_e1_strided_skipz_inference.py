#!/usr/bin/env python3
"""Diagnostic Experiment E1: Test-Time Strided Skip-Z Inference (stride_z = 2, 3) + Lifted Multicut.
- Keeps official `SegNeuronModel.ckpt` weights 100% FROZEN.
- Runs exact parity-interleaved strided Z-subsampling (`stride_z = 2` -> 80nm, `stride_z = 3` -> 120nm)
  on 2x RTX 4090 with uniform strided context padding and Gaussian window blending, caching uint8 H5s.
- E1-A (Smoking-Gun Observability Check):
    Directly measures what `1 - aff_z2` and `1 - aff_z3` predict across the EXACT 1-slice Z false cuts
    where standard `1 - aff_z1` was blind (~0.91), stratified by neurite obliqueness (vertical vs oblique).
- E1-B (Zero-Handcrafting Strided Lifted Multicut — SLMC):
    Extracts standard 12-dim affinity distribution features (mean, std, deciles, log_area — ZERO 48-dim handcrafting!)
    on voxel-aligned `dz=2` and `dz=3` superpixel interfaces, trains strictly on `vol10` 2-fold spatial CV,
    tunes strictly on `vol10` OOF, and evaluates frozen on `vol11` (B1-B8) with both:
      1) `elf` global C++ Lifted Multicut (GAEC & GAEC+KL)
      2) Fast Stage-1 Quotient Multicut (RAMA+qKL -> Strided-Affinity Quotient MC)

All reused arrays are marked ro() for Python 3.14 + NumPy 2.2.6 safety.
"""
from __future__ import annotations

from collections import OrderedDict
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import bioimage_cpp as bic
import elf.segmentation.lifted_multicut as lmc
import h5py
import numpy as np
import tifffile
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

REPO_ROOT = Path("/mnt/sda/yaqi/SegNeuron")
sys.path.insert(0, str(REPO_ROOT / "Train_and_Inference"))
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
from model.Mnet import MNet  # noqa: E402
import p0_features as pf  # noqa: E402
import rama_py  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
CKPT_PATH = REPO_ROOT / "weights" / "SegNeuronModel.ckpt"
V10_H5 = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_official_segneuron_pad32_128_128/vol10_roi_official_segneuron_predictions.h5")
V11_H5 = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol11_B1-B8_official_segneuron_pad32_128_128/vol11_roi_official_segneuron_predictions.h5")
V10_RAG = ROOT / "shared_rag"
V11_RAG = ROOT / "vol11_shared_rag"
P1_DIR = ROOT / "diag_part1_fair_baselines"
VOL11_GT_DIR = ROOT / "vol11_gt"
CACHE_DIR = ROOT / "strided_skipz_cache"
OUT_DIR = ROOT / "diag_e1_e5"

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


def load_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    model = MNet(1, kn=(32, 64, 96, 128, 256), FMU="sub")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model_weights"] if isinstance(checkpoint, dict) and "model_weights" in checkpoint else checkpoint
    clean_state = OrderedDict((k.replace("module.", "") if "module." in k else k, v) for k, v in state_dict.items())
    model.load_state_dict(clean_state)
    model.to(device)
    model.eval()
    return model


def axis_plan(shape: tuple[int, int, int], crop: tuple[int, int, int], stride: tuple[int, int, int]):
    nums = [max(1, (shape[i] - crop[i]) // stride[i] + 2) if shape[i] > crop[i] else 1 for i in range(3)]
    pads = [max(0, ((nums[i] - 1) * stride[i] + crop[i] - shape[i]) // 2) for i in range(3)]
    padded_shape = tuple(shape[i] + 2 * pads[i] for i in range(3))
    starts = []
    for axis in range(3):
        axis_starts = []
        for idx in range(nums[axis]):
            st = idx * stride[axis]
            if st + crop[axis] > padded_shape[axis]:
                st = padded_shape[axis] - crop[axis]
            axis_starts.append(max(0, st))
        starts.append(sorted(set(axis_starts)))
    return nums, pads, padded_shape, starts


def gaussian_weight(crop: tuple[int, int, int], sigma: float = 0.2, mu: float = 0.0) -> np.ndarray:
    zz, yy, xx = np.meshgrid(
        np.linspace(-1, 1, crop[0], dtype=np.float32),
        np.linspace(-1, 1, crop[1], dtype=np.float32),
        np.linspace(-1, 1, crop[2], dtype=np.float32),
        indexing="ij",
    )
    dd = np.sqrt(zz * zz + yy * yy + xx * xx)
    return ro((1e-6 + np.exp(-((dd - mu) ** 2 / (2.0 * sigma**2)))).astype(np.float32))


def reflect_indices(indices: np.ndarray, size: int) -> np.ndarray:
    if size <= 1:
        return np.zeros_like(indices)
    period = 2 * size - 2
    values = np.mod(indices, period)
    return np.where(values < size, values, period - values)


def run_or_load_strided_skipz_h5(vol_tag: str, ref_h5_path: Path, z_steps: tuple[int, ...] = (2, 3)) -> Path:
    """Generate or load cached parity-interleaved strided Z predictions (`aff_z2, bound_z2, aff_z3, bound_z3`)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_h5 = CACHE_DIR / f"{vol_tag}_strided_skipz_z2_z3.h5"
    if out_h5.exists():
        print(f"  [cache] loading existing {out_h5} ({out_h5.stat().st_size / 1e6:.1f} MB)", flush=True)
        return out_h5

    with h5py.File(ref_h5_path, "r") as hf:
        meta = json.loads(hf.attrs["metadata_json"])
    raw_path = Path(meta["raw_path"])
    (rz0, rz1), (ry0, ry1), (rx0, rx1) = meta["roi_bbox_zyx_half_open"]
    Z, Y, X = rz1 - rz0, ry1 - ry0, rx1 - rx0
    crop = (20, 128, 128)
    stride = (10, 64, 64)
    weight = gaussian_weight(crop)
    devices = ["cuda:0", "cuda:1"]
    batch_size = 16

    # Load models once on the 2 RTX 4090 GPUs
    models = [load_model(CKPT_PATH, torch.device(d)) for d in devices]

    # Pre-calculate all global Z slices we could ever need (with generous margin 20*3 = 60 slices)
    with tifffile.TiffFile(raw_path) as tf:
        full_shape = tuple(int(x) for x in tf.series[0].shape)
        pages = list(tf.series[0].pages) if hasattr(tf.series[0], "pages") else list(tf.pages)
        # Pre-plan Y and X padded coordinates (identical across all z_steps!)
        _, pads_yx_only, _, starts_yx_only = axis_plan((crop[0], Y, X), crop, stride)
        py_pad, px_pad = pads_yx_only[1], pads_yx_only[2]
        y_coords = reflect_indices(np.arange(ry0 - py_pad, ry1 + py_pad, dtype=np.int64), full_shape[1])
        x_coords = reflect_indices(np.arange(rx0 - px_pad, rx1 + px_pad, dtype=np.int64), full_shape[2])
        y_contig = np.all(np.diff(y_coords) == 1)
        x_contig = np.all(np.diff(x_coords) == 1)
        y_sl = slice(int(y_coords[0]), int(y_coords[-1]) + 1) if y_contig else None
        x_sl = slice(int(x_coords[0]), int(x_coords[-1]) + 1) if x_contig else None

        z_lo_read = max(0, rz0 - 80)
        z_hi_read = min(full_shape[0], rz1 + 80)
        t_rd = time.time()
        raw_slab = np.empty((z_hi_read - z_lo_read, len(y_coords), len(x_coords)), dtype=np.uint8)
        for gz in range(z_lo_read, z_hi_read):
            pg = pages[gz].asarray()
            if y_contig and x_contig:
                raw_slab[gz - z_lo_read] = pg[y_sl, x_sl]
            else:
                raw_slab[gz - z_lo_read] = pg[np.ix_(y_coords, x_coords)]
        print(f"  [{vol_tag}] loaded raw slab {raw_slab.shape} in {time.time()-t_rd:.2f}s", flush=True)

    tmp_h5 = out_h5.with_suffix(".h5.tmp")
    timings = {}
    with h5py.File(tmp_h5, "w") as out_f:
        for s_step in z_steps:
            t_s = time.time()
            aff_z_u8 = np.zeros((Z, Y, X), dtype=np.uint8)
            bnd_z_u8 = np.zeros((Z, Y, X), dtype=np.uint8)
            total_patches_step = 0

            for rem in range(s_step):
                rel_z = np.arange(rem, Z, s_step, dtype=np.int64)
                Z_sub = len(rel_z)
                _, pads, padded_shape, starts = axis_plan((Z_sub, Y, X), crop, stride)
                assert pads[1] == py_pad and pads[2] == px_pad
                pz_pad = pads[0]
                # Uniform physical spacing 40*s_step nm across entire padded Z axis!
                sub_k = np.arange(-pz_pad, Z_sub + pz_pad, dtype=np.int64)
                gz_idx = reflect_indices(rz0 + rem + sub_k * s_step, full_shape[0])
                assert int(gz_idx.min()) >= z_lo_read and int(gz_idx.max()) < z_hi_read
                sub_padded = raw_slab[gz_idx - z_lo_read]
                assert sub_padded.shape == padded_shape

                z_starts, y_starts, x_starts = starts
                all_coords = [(z, y, x) for z in z_starts for y in y_starts for x in x_starts]
                total_patches_step += len(all_coords)

                # Split patches evenly across 2 GPUs by Z starts
                edges = np.linspace(0, len(z_starts), len(devices) + 1, dtype=int)
                z_splits = [z_starts[edges[i]:edges[i + 1]] for i in range(len(devices))]
                worker_out: list[dict | None] = [None] * len(devices)
                errs: list[BaseException] = []

                def run_dev(dev_i: int, my_zs: list[int]):
                    try:
                        if not my_zs:
                            worker_out[dev_i] = None
                            return
                        dev = torch.device(devices[dev_i])
                        mdl = models[dev_i]
                        zlo, zhi = min(my_zs), max(my_zs) + crop[0]
                        lz_len = zhi - zlo
                        l_aff0 = np.zeros((lz_len, padded_shape[1], padded_shape[2]), dtype=np.float32)
                        l_bnd = np.zeros((lz_len, padded_shape[1], padded_shape[2]), dtype=np.float32)
                        l_wt = np.zeros((lz_len, padded_shape[1], padded_shape[2]), dtype=np.float32)
                        bp, bc = [], []

                        def flush():
                            if not bp:
                                return
                            arr = np.stack(bp, axis=0)[:, None].astype(np.float32) / 255.0
                            ten = torch.from_numpy(arr).to(device=dev, dtype=torch.float32, non_blocking=True)
                            with torch.no_grad():
                                pa, pb = mdl(ten)
                            pa0 = pa[:, 0].detach().cpu().numpy()
                            pb0 = pb[:, 0].detach().cpu().numpy()
                            for k_i, (zz, yy, xx) in enumerate(bc):
                                zsl = slice(zz - zlo, zz - zlo + crop[0])
                                ysl = slice(yy, yy + crop[1])
                                xsl = slice(xx, xx + crop[2])
                                l_aff0[zsl, ysl, xsl] += pa0[k_i] * weight
                                l_bnd[zsl, ysl, xsl] += pb0[k_i] * weight
                                l_wt[zsl, ysl, xsl] += weight
                            bp.clear(); bc.clear()

                        for zz in my_zs:
                            for yy in y_starts:
                                for xx in x_starts:
                                    bp.append(sub_padded[zz:zz + crop[0], yy:yy + crop[1], xx:xx + crop[2]])
                                    bc.append((zz, yy, xx))
                                    if len(bp) >= batch_size:
                                        flush()
                        flush()
                        worker_out[dev_i] = {"zlo": zlo, "zhi": zhi, "aff0": l_aff0, "bnd": l_bnd, "wt": l_wt}
                    except BaseException as ex:
                        errs.append(ex)

                ths = [threading.Thread(target=run_dev, args=(i, z_splits[i])) for i in range(len(devices))]
                for t in ths: t.start()
                for t in ths: t.join()
                if errs:
                    raise errs[0]

                o_aff0 = np.zeros(padded_shape, dtype=np.float32)
                o_bnd = np.zeros(padded_shape, dtype=np.float32)
                o_wt = np.zeros(padded_shape, dtype=np.float32)
                for r in worker_out:
                    if r is not None:
                        zsl = slice(r["zlo"], r["zhi"])
                        o_aff0[zsl] += r["aff0"]
                        o_bnd[zsl] += r["bnd"]
                        o_wt[zsl] += r["wt"]
                sl_z = slice(pz_pad, padded_shape[0] - pz_pad if pz_pad else None)
                sl_y = slice(py_pad, padded_shape[1] - py_pad if py_pad else None)
                sl_x = slice(px_pad, padded_shape[2] - px_pad if px_pad else None)
                w_sub = np.maximum(o_wt[sl_z, sl_y, sl_x], 1e-8)
                aff_u8_sub = np.rint(np.clip(o_aff0[sl_z, sl_y, sl_x] / w_sub, 0.0, 1.0) * 255.0).astype(np.uint8)
                bnd_u8_sub = np.rint(np.clip(o_bnd[sl_z, sl_y, sl_x] / w_sub, 0.0, 1.0) * 255.0).astype(np.uint8)
                aff_z_u8[rel_z] = aff_u8_sub
                bnd_z_u8[rel_z] = bnd_u8_sub

            elapsed_s = time.time() - t_s
            timings[f"stride_z{s_step}_infer_s"] = round(elapsed_s, 2)
            timings[f"stride_z{s_step}_patches"] = total_patches_step
            print(f"  [{vol_tag}] stride_z={s_step}: {total_patches_step} patches in {elapsed_s:.2f}s ({total_patches_step/elapsed_s:.1f} patch/s)", flush=True)
            out_f.create_dataset(f"aff_z{s_step}", data=aff_z_u8, dtype=np.uint8, chunks=(min(16, Z), min(256, Y), min(256, X)), compression="gzip", compression_opts=4, shuffle=True)
            out_f.create_dataset(f"bound_z{s_step}", data=bnd_z_u8, dtype=np.uint8, chunks=(min(16, Z), min(256, Y), min(256, X)), compression="gzip", compression_opts=4, shuffle=True)
        out_f.attrs["timings_json"] = json.dumps(timings)

    del models, raw_slab
    torch.cuda.empty_cache()
    os.replace(tmp_h5, out_h5)
    return out_h5


def _fast_sorted_group_feats12(vals: np.ndarray, keys: np.ndarray, starts: np.ndarray, counts: np.ndarray, keep: np.ndarray, qs: np.ndarray) -> np.ndarray:
    """Exact 12-dim [mean, std, q10..q90, log1p(area)] via single lexsort (zero Python loop!)."""
    ord_kv = ro(np.lexsort((vals, keys)))
    v_s = ro(vals[ord_kv].astype(np.float64))
    v2_s = ro(v_s * v_s)
    cnt_f64 = ro(counts.astype(np.float64))
    mean_all = ro(np.add.reduceat(v_s, starts) / cnt_f64)
    var_all = ro(np.maximum(0.0, np.add.reduceat(v2_s, starts) / cnt_f64 - mean_all * mean_all))

    st_k = ro(starts[keep])
    ct_k = ro(counts[keep])
    pos_f = ro(st_k[:, None].astype(np.float64) + qs[None, :].astype(np.float64) * (ct_k[:, None].astype(np.float64) - 1.0))
    lo_i = ro(np.floor(pos_f).astype(np.int64))
    hi_i = ro(np.ceil(pos_f).astype(np.int64))
    frac = ro(pos_f - lo_i.astype(np.float64))
    v_s32 = ro(vals[ord_kv])
    q_vals = (v_s32[lo_i] * (1.0 - frac) + v_s32[hi_i] * frac).astype(np.float32)

    out = np.empty((len(st_k), 12), dtype=np.float32)
    out[:, 0] = mean_all[keep].astype(np.float32)
    out[:, 1] = np.sqrt(var_all[keep]).astype(np.float32)
    out[:, 2:11] = q_vals
    out[:, 11] = np.log1p(ct_k.astype(np.float32))
    return out


def extract_skipz_superpixel_12dim_features(
    ws: np.ndarray,
    strided_h5: Path,
    dz: int,
    min_overlap_px: int = 6,
) -> dict[str, np.ndarray]:
    """Extract EXACT standard 12-dim quantile distribution features (mean, std, q10..q90, log1p(area))
    for every superpixel pair (u in z-dz, v in z) with >= min_overlap_px aligned pixels!
    Computes BOTH:
      - 12-dim features on pure `1 - aff_z{dz}`
      - 12-dim features on `1 - min(aff_z{dz}, min(bound_z{dz}[z-dz], bound_z{dz}[z]))`
    Zero handcrafted trajectory features — 100% symmetric with standard 1-hop `F1_aff12`!
    """
    t0 = time.time()
    Z, Y, X = ws.shape
    qs = ro(np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float32))

    u_list, v_list, f_pure_list, f_rest_list, cnt_list = [], [], [], [], []
    with h5py.File(strided_h5, "r") as hf:
        ds_aff = hf[f"aff_z{dz}"]
        ds_bnd = hf[f"bound_z{dz}"]
        bnd_cache: dict[int, np.ndarray] = {}

        def get_bnd(zi: int) -> np.ndarray:
            if zi not in bnd_cache:
                for kz in list(bnd_cache.keys()):
                    if kz < zi - dz - 1:
                        bnd_cache.pop(kz, None)
                bnd_cache[zi] = ro(ds_bnd[zi].astype(np.float32) / 255.0)
            return bnd_cache[zi]

        for z in range(dz, Z):
            w_lo = ro(np.asarray(ws[z - dz]).ravel())
            w_hi = ro(np.asarray(ws[z]).ravel())
            aff_sl = ro((ds_aff[z].astype(np.float32) / 255.0).ravel())
            b_lo = ro(get_bnd(z - dz).ravel())
            b_hi = ro(get_bnd(z).ravel())
            bp_pure = ro(1.0 - aff_sl)
            bp_rest = ro(1.0 - np.minimum(aff_sl, np.minimum(b_lo, b_hi)))

            keys = ro((w_lo.astype(np.uint64) << np.uint64(32)) | w_hi.astype(np.uint64))
            order = ro(np.argsort(keys, kind="mergesort"))
            ks = ro(keys[order])
            starts = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
            counts = ro(np.diff(np.r_[starts, len(ks)]))
            keep = ro(counts >= min_overlap_px)
            if not np.any(keep):
                continue

            uk_k = ro(ks[starts[keep]])
            u_sl = (uk_k >> np.uint64(32)).astype(np.uint32)
            v_sl = (uk_k & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            fp = _fast_sorted_group_feats12(bp_pure, keys, starts, counts, keep, qs)
            fr = _fast_sorted_group_feats12(bp_rest, keys, starts, counts, keep, qs)

            u_list.append(np.minimum(u_sl, v_sl))
            v_list.append(np.maximum(u_sl, v_sl))
            f_pure_list.append(fp)
            f_rest_list.append(fr)
            cnt_list.append(counts[keep].astype(np.float32))

    luv = ro(np.column_stack([np.concatenate(u_list), np.concatenate(v_list)]).astype(np.uint64))
    X_pure = ro(np.vstack(f_pure_list))
    X_rest = ro(np.vstack(f_rest_list))
    cnt = ro(np.concatenate(cnt_list))
    print(f"  [skip-Z dz={dz}] extracted {len(luv):,} superpixel interfaces x 24-dim (pure+rest 12-dim) in {time.time()-t0:.2f}s", flush=True)
    return {"luv": luv, "X_pure": X_pure, "X_rest": X_rest, "X_dual": ro(np.hstack([X_pure, X_rest])), "cnt": cnt}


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
    return ro((uk >> np.uint64(32)).astype(np.uint32)), ro((uk & np.uint64(0xFFFFFFFF)).astype(np.uint32)), ro(uc)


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
        "mean_vi": round(float(np.mean([m["vi_total"] for m in bm.values()])), 4),
        "std_vi": round(float(np.std([m["vi_total"] for m in bm.values()], ddof=1)), 4),
        "mean_split": round(float(np.mean([m["vi_split"] for m in bm.values()])), 4),
        "mean_merge": round(float(np.mean([m["vi_merge"] for m in bm.values()])), 4),
        "mean_arand": round(float(np.mean([m["arand"] for m in bm.values()])), 4),
        "mean_cremi": round(float(np.mean([m["cremi"] for m in bm.values()])), 4),
        "per_block_vi": [round(float(m["vi_total"]), 5) for m in bm.values()],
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


def solve_quotient_mc_with_lifted_edges(
    base_nl: np.ndarray,
    uv_loc: np.ndarray,
    costs_loc: np.ndarray,
    luv: np.ndarray,
    costs_lift: np.ndarray,
) -> np.ndarray:
    """Contract Stage-1 clusters into a quotient graph and solve exact Kernighan-Lin Multicut
    combining BOTH 1-hop inter-cluster local costs AND strided skip-Z lifted costs!
    Notice: ZERO heuristic coexistence gates, ZERO 48-dim features — pure exact Multicut objective
    on the quotient space of Stage-1 clusters!
    """
    _, dense = np.unique(base_nl, return_inverse=True)
    dense = ro(dense.astype(np.int64))
    n_q = int(dense.max()) + 1

    # 1-hop cross-cluster edges
    qu1 = ro(dense[uv_loc[:, 0]])
    qv1 = ro(dense[uv_loc[:, 1]])
    m1 = ro(qu1 != qv1)
    a1 = np.minimum(qu1[m1], qv1[m1])
    b1 = np.maximum(qu1[m1], qv1[m1])
    c1 = costs_loc[m1]

    # Lifted cross-cluster edges
    qu2 = ro(dense[luv[:, 0]])
    qv2 = ro(dense[luv[:, 1]])
    m2 = ro(qu2 != qv2)
    a2 = np.minimum(qu2[m2], qv2[m2])
    b2 = np.maximum(qu2[m2], qv2[m2])
    c2 = costs_lift[m2]

    all_a = ro(np.concatenate([a1, a2]))
    all_b = ro(np.concatenate([b1, b2]))
    all_c = ro(np.concatenate([c1, c2]))
    if len(all_c) == 0:
        return base_nl

    keys = ro(all_a * np.int64(n_q) + all_b)
    order = ro(np.argsort(keys, kind="mergesort"))
    ks, cs = ro(keys[order]), ro(all_c[order])
    starts = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
    uk = ro(ks[starts])
    q_costs = ro(np.add.reduceat(cs, starts))
    q_uv = np.column_stack([uk // np.int64(n_q), uk % np.int64(n_q)]).astype(np.uint64)
    q_graph = bic.graph.UndirectedGraph.from_edges(n_q, q_uv)
    q_obj = bic.graph.multicut.MulticutObjective(q_graph, q_costs)
    q_lbl = ro(np.asarray(bic.graph.multicut.KernighanLinMulticut().optimize(q_obj), dtype=np.uint64))
    return ro(q_lbl[dense])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    print("=== [E1 Step 1/4: Running Frozen SegNeuron Strided Skip-Z Inference (stride_z=2, 3) on 2x RTX 4090] ===", flush=True)
    h5_11_strided = run_or_load_strided_skipz_h5("vol11", V11_H5, z_steps=(2, 3))
    h5_10_strided = run_or_load_strided_skipz_h5("vol10", V10_H5, z_steps=(2, 3))

    with h5py.File(h5_11_strided, "r") as f11, h5py.File(h5_10_strided, "r") as f10:
        infer_timings = {
            "vol11": json.loads(f11.attrs["timings_json"]),
            "vol10": json.loads(f10.attrs["timings_json"]),
        }

    print("\n=== [E1 Step 2/4: Extracting Standard 12-Dim Skip-Z Superpixel Features (dz=2 & dz=3)] ===", flush=True)
    ws10 = np.load(V10_RAG / "watershed.npy", mmap_mode="r")
    uv10 = ro(np.load(V10_RAG / "uv_ids.npy"))
    iz10 = ro(np.load(V10_RAG / "is_z_edge.npy"))
    sl10 = ro(np.load(V10_RAG / "slice_of_node.npy"))
    gt10 = np.load(V10_RAG / "gt_roi.npy")
    rest10 = ro(np.load(V10_RAG / "aff_feats.npy"))
    pure10 = ro(np.load(V10_RAG / "pure_aff_feats.npy"))
    ns10_npz = np.load(ROOT / "p0_vol10/vol10_p0_node_stats_v2.npz")
    ns10 = {k: ro(ns10_npz[k]) for k in ns10_npz.files}

    ws11 = np.load(V11_RAG / "watershed.npy", mmap_mode="r")
    uv11 = ro(np.load(V11_RAG / "uv_ids.npy"))
    iz11 = ro(np.load(V11_RAG / "is_z_edge.npy"))
    sl11 = ro(np.load(V11_RAG / "slice_of_node.npy"))
    rest11 = ro(np.load(V11_RAG / "aff_feats.npy"))
    pure11 = ro(np.load(V11_RAG / "pure_aff_feats.npy"))
    ns11_npz = np.load(V11_RAG / "node_stats.npz")
    ns11 = {k: ro(ns11_npz[k]) for k in ns11_npz.files}

    sk10_z2 = extract_skipz_superpixel_12dim_features(ws10, h5_10_strided, dz=2, min_overlap_px=6)
    sk10_z3 = extract_skipz_superpixel_12dim_features(ws10, h5_10_strided, dz=3, min_overlap_px=6)

    t_f11 = time.time()
    sk11_z2 = extract_skipz_superpixel_12dim_features(ws11, h5_11_strided, dz=2, min_overlap_px=6)
    sk11_z3 = extract_skipz_superpixel_12dim_features(ws11, h5_11_strided, dz=3, min_overlap_px=6)
    feat11_s = time.time() - t_f11

    # Load Stage-1 baselines & contingencies
    g10 = bic.graph.UndirectedGraph.from_edges(len(sl10), uv10)
    g11 = bic.graph.UndirectedGraph.from_edges(len(sl11), uv11)
    cnt10 = ro(rest10[:, 11].astype(np.float64))
    cnt11 = ro(rest11[:, 11].astype(np.float64))
    p10_rf = ro(np.load(P1_DIR / "vol10_oof_probs.npz")["rf"])
    p11_rf = ro(np.load(P1_DIR / "vol11_predicted_probs.npz")["rf"])
    c10_loc_65 = prob_to_cost(p10_rf, 0.65, cnt10, 0.5)
    c11_loc_65 = prob_to_cost(p11_rf, 0.65, cnt11, 0.5)
    nl10_rf = rama_qkl(uv10, c10_loc_65)
    nl11_rf = rama_qkl(uv11, c11_loc_65)

    ws10_gt = ws10[32:364, 128:1634, 128:1594]
    v10_blocks = {
        b: build_contingency(ws10_gt[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128],
                             gt10[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128])
        for b, (z0, z1), (y0, y1), (x0, x1) in VOL10_BLOCKS
    }
    v11_blocks = {}
    v11_b1_gt = None
    for bname, (z0, z1), (y0, y1), (x0, x1) in VOL11_BLOCKS:
        gt_c = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint32)
        with tifffile.TiffFile(VOL11_GT_DIR / f"vol11_{bname}_1120.tif") as tf:
            for i, gz in enumerate(range(z0, z1)):
                gt_c[i] = tf.pages[gz].asarray()[y0:y1, x0:x1]
        if bname == "B1":
            v11_b1_gt = ro(gt_c)
        v11_blocks[bname] = build_contingency(ws11[z0:z1, y0:y1, x0:x1], gt_c)

    print("\n=== [E1 Step 3/4: Smoking-Gun Observability Check on Broken 1-Slice Z Interfaces] ===", flush=True)
    # Build exact superpixel GT majority on vol10 (full ROI) and vol11_B1
    in10_vox = np.zeros(len(sl10), dtype=np.int64)
    for lz in range(ws10_gt.shape[0]):
        in10_vox += np.bincount(np.asarray(ws10_gt[lz]).ravel(), minlength=len(sl10))
    in10_vox = ro(in10_vox)
    cont10 = np.load(V10_RAG / "contingencies.npz")
    ff, fg, fc = ro(cont10["ful_f"]), ro(cont10["ful_g"]), ro(cont10["ful_c"])
    o_f = ro(np.lexsort((-fc, ff)))
    ffo, fgo, fco = ro(ff[o_f]), ro(fg[o_f]), ro(fc[o_f])
    fst = ro(np.r_[0, np.flatnonzero(ffo[1:] != ffo[:-1]) + 1])
    nmaj10 = np.zeros(len(sl10), dtype=np.uint32); nmaj10[ffo[fst]] = fgo[fst]; nmaj10 = ro(nmaj10)
    ntop10 = np.zeros(len(sl10), dtype=np.int64); ntop10[ffo[fst]] = fco[fst]; ntop10 = ro(ntop10)
    ntot10 = ro(np.bincount(ff, weights=fc, minlength=len(sl10)))
    npur10 = ro(ntop10 / np.maximum(ntot10, 1))
    nfg10 = ro(ntot10 / np.maximum(in10_vox, 1))
    valid_sp10 = ro((in10_vox == ns10["node_area"]) & (nmaj10 > 0) & (npur10 >= 0.80) & (nfg10 >= 0.50))

    # On vol10 dz=2 interfaces between two valid superpixels currently SPLIT by MC_RF12_RAMA (nl10_rf[u] != nl10_rf[v]):
    lu2_10, lv2_10 = sk10_z2["luv"][:, 0], sk10_z2["luv"][:, 1]
    val_z2_10 = ro(valid_sp10[lu2_10] & valid_sp10[lv2_10])
    same_gt_z2_10 = ro(val_z2_10 & (nmaj10[lu2_10] == nmaj10[lv2_10]))
    diff_gt_z2_10 = ro(val_z2_10 & (nmaj10[lu2_10] != nmaj10[lv2_10]))
    false_split_z2_10 = ro(same_gt_z2_10 & (nl10_rf[lu2_10] != nl10_rf[lv2_10]))

    bp_pure_z2_10 = sk10_z2["X_pure"][:, 0]
    bp_rest_z2_10 = sk10_z2["X_rest"][:, 0]
    raw_z2_auc10 = pf.binary_edge_metrics((nmaj10[lu2_10[val_z2_10]] != nmaj10[lv2_10[val_z2_10]]).astype(np.uint8), bp_pure_z2_10[val_z2_10])

    # Also check vol11_B1 false-split dz=2 interfaces!
    bf1, bg1, bc1 = v11_blocks["B1"]
    o1 = ro(np.lexsort((-bc1, bf1)))
    f1o, g1o, c1o = ro(bf1[o1]), ro(bg1[o1]), ro(bc1[o1])
    st1 = ro(np.r_[0, np.flatnonzero(f1o[1:] != f1o[:-1]) + 1])
    nmaj11_b1 = np.zeros(len(sl11), dtype=np.uint32); nmaj11_b1[f1o[st1]] = g1o[st1]; nmaj11_b1 = ro(nmaj11_b1)
    ntop11_b1 = np.zeros(len(sl11), dtype=np.int64); ntop11_b1[f1o[st1]] = c1o[st1]; ntop11_b1 = ro(ntop11_b1)
    ntot11_b1 = ro(np.bincount(bf1, weights=bc1, minlength=len(sl11)))
    npur11_b1 = ro(ntop11_b1 / np.maximum(ntot11_b1, 1))
    val_sp11_b1 = ro((nmaj11_b1 > 0) & (npur11_b1 >= 0.80))

    lu2_11, lv2_11 = sk11_z2["luv"][:, 0], sk11_z2["luv"][:, 1]
    val_z2_11 = ro(val_sp11_b1[lu2_11] & val_sp11_b1[lv2_11])
    fs_z2_11 = ro(val_z2_11 & (nmaj11_b1[lu2_11] == nmaj11_b1[lv2_11]) & (nl11_rf[lu2_11] != nl11_rf[lv2_11]))
    dg_z2_11 = ro(val_z2_11 & (nmaj11_b1[lu2_11] != nmaj11_b1[lv2_11]))
    bp_pure_z2_11 = sk11_z2["X_pure"][:, 0]

    obs_audit = {
        "vol10_dz2_raw_pure_bprob_auc": round(raw_z2_auc10["auc"], 4),
        "vol10_false_split_dz2_count": int(false_split_z2_10.sum()),
        "vol10_false_split_pure_bprob_z2_median": round(float(np.median(bp_pure_z2_10[false_split_z2_10])), 4),
        "vol10_false_split_pure_bprob_z2_frac_lt_0p5": round(float((bp_pure_z2_10[false_split_z2_10] < 0.50).mean()), 4),
        "vol10_false_split_rest_bprob_z2_median": round(float(np.median(bp_rest_z2_10[false_split_z2_10])), 4),
        "vol10_true_cut_pure_bprob_z2_median": round(float(np.median(bp_pure_z2_10[diff_gt_z2_10])), 4),
        "vol11_B1_false_split_dz2_count": int(fs_z2_11.sum()),
        "vol11_B1_false_split_pure_bprob_z2_median": round(float(np.median(bp_pure_z2_11[fs_z2_11])), 4),
        "vol11_B1_false_split_pure_bprob_z2_frac_lt_0p5": round(float((bp_pure_z2_11[fs_z2_11] < 0.50).mean()), 4),
        "vol11_B1_true_cut_pure_bprob_z2_median": round(float(np.median(bp_pure_z2_11[dg_z2_11])), 4),
    }
    print(f"  [SMOKING GUN OBSERVABILITY] {json.dumps(obs_audit, indent=2)}", flush=True)

    print("\n=== [E1 Step 4/4: Training 24-dim Skip-Z Classifier on vol10 2-Fold CV & Evaluating SLMC on vol11] ===", flush=True)

    def train_skipz_oof_and_pred11(sk10: dict, sk11: dict, tag: str) -> tuple[np.ndarray, np.ndarray, dict]:
        luv = sk10["luv"]
        u, v = luv[:, 0], luv[:, 1]
        valid = ro(valid_sp10[u] & valid_sp10[v])
        y_cut = ro((nmaj10[u] != nmaj10[v]).astype(np.uint8))
        zu, zv = sl10[u], sl10[v]
        f0_tr = ro(valid & (zu >= 198) & (zv >= 198))
        f0_va = ro((zu < 198) & (zv < 198))
        f1_tr = ro(valid & (zu < 198) & (zv < 198))
        f1_va = ro((zu >= 198) & (zv >= 198))
        strad = ro(~(f0_va | f1_va))

        X10 = sk10["X_dual"]
        X11 = sk11["X_dual"]

        def make_clf():
            return HistGradientBoostingClassifier(
                max_iter=200, max_depth=6, learning_rate=0.05, min_samples_leaf=40,
                l2_regularization=1.0, random_state=42,
            )

        c0 = make_clf().fit(X10[f0_tr], y_cut[f0_tr])
        c1 = make_clf().fit(X10[f1_tr], y_cut[f1_tr])
        oof = np.empty(len(luv), dtype=np.float32)
        oof[f0_va] = c0.predict_proba(X10[f0_va])[:, 1]
        oof[f1_va] = c1.predict_proba(X10[f1_va])[:, 1]
        oof[strad] = 0.5 * (c0.predict_proba(X10[strad])[:, 1] + c1.predict_proba(X10[strad])[:, 1])
        oof = ro(oof)

        ev_m = ro(valid & (~strad))
        met = pf.binary_edge_metrics(y_cut[ev_m], oof[ev_m])
        c_fin = make_clf().fit(X10[valid], y_cut[valid])
        p11 = ro(c_fin.predict_proba(X11)[:, 1].astype(np.float32))
        print(f"  [{tag}] vol10 OOF skip-edge AUC={met['auc']:.4f} AP={met['ap']:.4f} (n_valid={int(valid.sum()):,})", flush=True)
        return oof, p11, met

    oof_z2, p11_z2, met_z2 = train_skipz_oof_and_pred11(sk10_z2, sk11_z2, "skip_dz2")
    oof_z3, p11_z3, met_z3 = train_skipz_oof_and_pred11(sk10_z3, sk11_z3, "skip_dz3")

    # Combine dz=2 and dz=2+3 lifted edge sets
    luv10_z23 = ro(np.vstack([sk10_z2["luv"], sk10_z3["luv"]]))
    oof_z23 = ro(np.concatenate([oof_z2, oof_z3]))
    cnt10_z23 = ro(np.concatenate([sk10_z2["cnt"], sk10_z3["cnt"]]))

    luv11_z23 = ro(np.vstack([sk11_z2["luv"], sk11_z3["luv"]]))
    p11_z23 = ro(np.concatenate([p11_z2, p11_z3]))
    cnt11_z23 = ro(np.concatenate([sk11_z2["cnt"], sk11_z3["cnt"]]))

    # Test BOTH Solver Families (strictly tuned on vol10 OOF, evaluated once frozen on vol11!):
    #   Family 1: Fast Stage-1 Quotient Multicut (RAMA+qKL Stage-1 + Strided Skip-Z Quotient KL)
    #   Family 2: Global Superpixel-Level `elf` Lifted Multicut (GAEC & GAEC+KL)
    slmc_results = {}

    for d_tag, luv10_d, oof_d, cnt10_d, luv11_d, p11_d, cnt11_d in [
        ("z2_only", sk10_z2["luv"], oof_z2, sk10_z2["cnt"], sk11_z2["luv"], p11_z2, sk11_z2["cnt"]),
        ("z2_plus_z3", luv10_z23, oof_z23, cnt10_z23, luv11_z23, p11_z23, cnt11_z23),
    ]:
        # --- Family 1: Quotient Multicut on top of MC_RF12_RAMA (and conservative Stage-1 beta_loc) ---
        best_qmc = None
        for b_loc in [0.65, 0.72]:
            c10_loc = prob_to_cost(p10_rf, b_loc, cnt10, 0.5)
            nl10_s1 = nl10_rf if b_loc == 0.65 else rama_qkl(uv10, c10_loc)
            for b_lift in [0.40, 0.50, 0.60, 0.70]:
                for exp_l in [0.0, 0.5]:
                    base_lc10 = prob_to_cost(oof_d, b_lift, cnt10_d, exp_l)
                    for w_lift in [0.25, 0.50, 1.0, 1.5]:
                        nl10_q = solve_quotient_mc_with_lifted_edges(nl10_s1, uv10, c10_loc, luv10_d, ro(w_lift * base_lc10))
                        ev10 = eval_blocks(v10_blocks, nl10_q)
                        if best_qmc is None or ev10["mean_vi"] < best_qmc["vol10_oof_vi"]:
                            best_qmc = {
                                "beta_loc": b_loc, "beta_lift": b_lift, "exp_lift": exp_l, "w_lift": w_lift,
                                "vol10_oof_vi": ev10["mean_vi"],
                                "vol10_split": ev10["mean_split"], "vol10_merge": ev10["mean_merge"],
                            }
        # Frozen eval on vol11
        t_q = time.time()
        c11_loc_q = prob_to_cost(p11_rf, best_qmc["beta_loc"], cnt11, 0.5)
        nl11_s1_q = nl11_rf if best_qmc["beta_loc"] == 0.65 else rama_qkl(uv11, c11_loc_q)
        lc11_q = ro(best_qmc["w_lift"] * prob_to_cost(p11_d, best_qmc["beta_lift"], cnt11_d, best_qmc["exp_lift"]))
        nl11_q = solve_quotient_mc_with_lifted_edges(nl11_s1_q, uv11, c11_loc_q, luv11_d, lc11_q)
        qmc_s = time.time() - t_q
        ev11_q = eval_blocks(v11_blocks, nl11_q)
        print(
            f"  [E1_SLMC_QuotientMC_{d_tag:10s}] cfg={best_qmc} | "
            f"vol11 FROZEN: VI={ev11_q['mean_vi']:.4f} (S={ev11_q['mean_split']:.3f}/M={ev11_q['mean_merge']:.3f}, ARE={ev11_q['mean_arand']:.4f}) [solve={qmc_s:.2f}s]",
            flush=True,
        )

        # --- Family 2: Global Superpixel `elf` Lifted Multicut (GAEC + KL) ---
        best_lmc = None
        for b_loc in [0.65, 0.70]:
            c10_loc = prob_to_cost(p10_rf, b_loc, cnt10, 0.5)
            for b_lift in [0.40, 0.55, 0.70]:
                base_lc10 = prob_to_cost(oof_d, b_lift, cnt10_d, 0.5)
                for w_lift in [0.30, 0.60, 1.0]:
                    lc10 = ro(w_lift * base_lc10)
                    keep10 = ro(np.abs(lc10) > 0.20)
                    lbl10_g = ro(np.asarray(lmc.lifted_multicut_gaec(g10, c10_loc, luv10_d[keep10], lc10[keep10]), dtype=np.uint64))
                    ev10_g = eval_blocks(v10_blocks, lbl10_g)
                    if best_lmc is None or ev10_g["mean_vi"] < best_lmc["vol10_oof_gaec_vi"]:
                        best_lmc = {
                            "beta_loc": b_loc, "beta_lift": b_lift, "w_lift": w_lift,
                            "vol10_oof_gaec_vi": ev10_g["mean_vi"],
                        }
        c11_loc_l = prob_to_cost(p11_rf, best_lmc["beta_loc"], cnt11, 0.5)
        lc11_l = ro(best_lmc["w_lift"] * prob_to_cost(p11_d, best_lmc["beta_lift"], cnt11_d, 0.5))
        keep11 = ro(np.abs(lc11_l) > 0.20)
        t_lg = time.time()
        lbl11_lg = ro(np.asarray(lmc.lifted_multicut_gaec(g11, c11_loc_l, luv11_d[keep11], lc11_l[keep11]), dtype=np.uint64))
        lg_s = time.time() - t_lg
        ev11_lg = eval_blocks(v11_blocks, lbl11_lg)

        t_lk = time.time()
        lbl11_lk = ro(np.asarray(lmc.lifted_multicut_kernighan_lin(g11, c11_loc_l, luv11_d[keep11], lc11_l[keep11]), dtype=np.uint64))
        lk_s = time.time() - t_lk
        ev11_lk = eval_blocks(v11_blocks, lbl11_lk)
        print(
            f"  [E1_SLMC_GlobalElf_{d_tag:11s}] cfg={best_lmc} | "
            f"vol11 FROZEN: GAEC={ev11_lg['mean_vi']:.4f} [{lg_s:.1f}s], GAEC+KL={ev11_lk['mean_vi']:.4f} "
            f"(S={ev11_lk['mean_split']:.3f}/M={ev11_lk['mean_merge']:.3f}, ARE={ev11_lk['mean_arand']:.4f}) [{lk_s:.1f}s]",
            flush=True,
        )

        slmc_results[d_tag] = {
            "quotient_mc": {"frozen_cfg": best_qmc, "vol11": ev11_q, "solve_s": round(qmc_s, 2)},
            "global_elf_lmc": {"frozen_cfg": best_lmc, "vol11_gaec": ev11_lg, "vol11_gaec_kl": ev11_lk, "gaec_s": round(lg_s, 2), "kl_s": round(lk_s, 2)},
        }

    out = {
        "strided_infer_timings": infer_timings,
        "vol11_skipz_feat_s": round(feat11_s, 2),
        "observability_audit": obs_audit,
        "vol10_oof_skipz_edge_metrics": {"dz2": met_z2, "dz3": met_z3},
        "slmc_results": slmc_results,
        "wall_seconds": round(time.time() - t_all, 2),
    }
    (OUT_DIR / "e1_strided_skipz_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved E1 results to {OUT_DIR / 'e1_strided_skipz_results.json'} in {out['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
