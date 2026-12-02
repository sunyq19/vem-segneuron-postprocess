#!/usr/bin/env python3
"""Fixed-ROI 2-GPU official SegNeuron inference for vol10 B1-B8 benchmark.

Matches Train_and_Inference/segneuron_infer.py numerically:
- Model: MNet(1, kn=(32, 64, 96, 128, 256), FMU="sub")
- Weights: official SegNeuronModel.ckpt
- Normalization: uint8 / 255.0 -> float32 in [0, 1]
- Sliding window: crop=(20, 128, 128), stride=(10, 64, 64), FP32
- Blending: Gaussian weight (sigma=0.2, mu=0.0)
- Boundary context: uses real raw pixels from the full volume wherever available,
  reflecting only at true volume boundaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np
import tifffile
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path("/mnt/sda/yaqi/SegNeuron")
sys.path.insert(0, str(REPO_ROOT / "Train_and_Inference"))
from model.Mnet import MNet  # noqa: E402


AFFINITY_DIRECTIONS = [
    {"channel": 0, "name": "aff_zminus", "offset_zyx": [-1, 0, 0]},
    {"channel": 1, "name": "aff_yminus", "offset_zyx": [0, -1, 0]},
    {"channel": 2, "name": "aff_xminus", "offset_zyx": [0, 0, -1]},
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, default=REPO_ROOT / "weights" / "SegNeuronModel.ckpt")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--gt-bbox-zyx", type=int, nargs=6, default=[64, 396, 128, 1634, 128, 1594],
                   metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    p.add_argument("--pad-zyx", type=int, nargs=3, default=[32, 128, 128], metavar=("PZ", "PY", "PX"))
    p.add_argument("--crop", type=int, nargs=3, default=[20, 128, 128], metavar=("CZ", "CY", "CX"))
    p.add_argument("--stride", type=int, nargs=3, default=[10, 64, 64], metavar=("SZ", "SY", "SX"))
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--devices", type=str, default="cuda:0,cuda:1")
    p.add_argument("--h5-chunk", type=int, nargs=3, default=[16, 256, 256], metavar=("Z", "Y", "X"))
    p.add_argument("--label-path", type=str, default="")
    p.add_argument("--label-sha256", type=str, default="")
    return p.parse_args()


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def load_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    model = MNet(1, kn=(32, 64, 96, 128, 256), FMU="sub")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model_weights"] if isinstance(checkpoint, dict) and "model_weights" in checkpoint else checkpoint
    clean_state = OrderedDict()
    for k, v in state_dict.items():
        clean_state[k.replace("module.", "") if "module." in k else k] = v
    model.load_state_dict(clean_state)
    model.to(device)
    model.eval()
    return model


def axis_plan(shape: tuple[int, int, int], crop: tuple[int, int, int], stride: tuple[int, int, int]):
    nums = [max(1, (shape[i] - crop[i]) // stride[i] + 2) for i in range(3)]
    pads = [max(0, ((nums[i] - 1) * stride[i] + crop[i] - shape[i]) // 2) for i in range(3)]
    padded_shape = tuple(shape[i] + 2 * pads[i] for i in range(3))
    starts = []
    for axis in range(3):
        axis_starts = []
        for idx in range(nums[axis]):
            start = idx * stride[axis]
            if start + crop[axis] > padded_shape[axis]:
                start = padded_shape[axis] - crop[axis]
            axis_starts.append(max(0, start))
        starts.append(axis_starts)
    return nums, pads, padded_shape, starts


def gaussian_weight(crop: tuple[int, int, int], sigma: float = 0.2, mu: float = 0.0) -> np.ndarray:
    zz, yy, xx = np.meshgrid(
        np.linspace(-1, 1, crop[0], dtype=np.float32),
        np.linspace(-1, 1, crop[1], dtype=np.float32),
        np.linspace(-1, 1, crop[2], dtype=np.float32),
        indexing="ij",
    )
    dd = np.sqrt(zz * zz + yy * yy + xx * xx)
    return (1e-6 + np.exp(-((dd - mu) ** 2 / (2.0 * sigma**2)))).astype(np.float32)


def reflect_indices(indices: np.ndarray, size: int) -> np.ndarray:
    if size <= 1:
        return np.zeros_like(indices)
    period = 2 * size - 2
    values = np.mod(indices, period)
    return np.where(values < size, values, period - values)


def load_padded_raw_from_full_tiff(
    raw_path: Path,
    roi_bbox: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    pads: list[int],
) -> tuple[np.ndarray, tuple[int, int, int], str]:
    """Build exact padded input array using real raw pixels outside ROI whenever in-bounds."""
    with tifffile.TiffFile(raw_path) as tf:
        s = tf.series[0]
        full_shape = tuple(int(x) for x in s.shape)
        full_dtype = str(s.dtype)
        pages = list(s.pages) if hasattr(s, "pages") else list(tf.pages)

        coords = []
        for axis in range(3):
            lo, hi = roi_bbox[axis]
            p = pads[axis]
            raw_idx = np.arange(lo - p, hi + p, dtype=np.int64)
            coords.append(reflect_indices(raw_idx, full_shape[axis]))

        z_coords, y_coords, x_coords = coords
        out = np.empty((len(z_coords), len(y_coords), len(x_coords)), dtype=s.dtype)

        # Check contiguous y/x slices for fast extraction
        y_contig = len(y_coords) > 0 and np.all(np.diff(y_coords) == 1)
        x_contig = len(x_coords) > 0 and np.all(np.diff(x_coords) == 1)
        y_sl = slice(int(y_coords[0]), int(y_coords[-1]) + 1) if y_contig else None
        x_sl = slice(int(x_coords[0]), int(x_coords[-1]) + 1) if x_contig else None

        page_cache: dict[int, np.ndarray] = {}
        for out_z, z in enumerate(z_coords):
            zi = int(z)
            if zi not in page_cache:
                page = pages[zi].asarray()
                if y_contig and x_contig:
                    sub = page[y_sl, x_sl]
                elif y_contig:
                    sub = page[y_sl, :][:, x_coords]
                elif x_contig:
                    sub = page[y_coords, :][:, x_sl]
                else:
                    sub = page[np.ix_(y_coords, x_coords)]
                page_cache[zi] = sub
                if len(page_cache) > 8:
                    page_cache.pop(next(iter(page_cache)))
            out[out_z] = page_cache[zi]

    return out, full_shape, full_dtype


def make_vis(
    raw_roi: np.ndarray,
    affs_u8: np.ndarray,
    bound_u8: np.ndarray,
    gt_rel_z: tuple[int, int],
    roi_origin_z: int,
    vis_dir: Path,
    thumb: int = 384,
) -> list[str]:
    vis_dir.mkdir(parents=True, exist_ok=True)
    gz0, gz1 = gt_rel_z
    z_list = sorted(set(int(round(v)) for v in np.linspace(gz0 + 8, gz1 - 9, 5)))
    font = ImageFont.load_default()
    pad = 10
    label_h = 30

    def to_thumb(arr_u8: np.ndarray) -> Image.Image:
        return Image.fromarray(arr_u8).resize((thumb, thumb), Image.Resampling.LANCZOS).convert("RGB")

    cols = 5
    width = pad * (cols + 1) + thumb * cols
    height = pad + len(z_list) * (label_h + thumb + pad)
    canvas = Image.new("RGB", (width, height), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)

    for row, z in enumerate(z_list):
        y = pad + row * (label_h + thumb + pad)
        gz = roi_origin_z + z
        imgs = [
            to_thumb(raw_roi[z]),
            to_thumb(affs_u8[0, z]),
            to_thumb(affs_u8[1, z]),
            to_thumb(affs_u8[2, z]),
            to_thumb(bound_u8[z]),
        ]
        titles = [
            f"z={gz} raw",
            f"z={gz} aff z-",
            f"z={gz} aff y-",
            f"z={gz} aff x-",
            f"z={gz} bound",
        ]
        for col, (im, title) in enumerate(zip(imgs, titles)):
            x = pad + col * (thumb + pad)
            canvas.paste(im, (x, y + label_h))
            draw.text((x, y + 8), title, fill=(245, 245, 245), font=font)

    out_path = vis_dir / "vol10_roi_official_overview.png"
    canvas.save(out_path)
    return [str(out_path)]


def main() -> None:
    args = parse_args()
    t0 = time.time()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    gz0, gz1, gy0, gy1, gx0, gx1 = args.gt_bbox_zyx
    pz, py, px = args.pad_zyx
    crop = tuple(args.crop)
    stride = tuple(args.stride)
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]

    with tifffile.TiffFile(args.raw) as tf:
        full_shape = tuple(int(x) for x in tf.series[0].shape)

    rz0, rz1 = max(0, gz0 - pz), min(full_shape[0], gz1 + pz)
    ry0, ry1 = max(0, gy0 - py), min(full_shape[1], gy1 + py)
    rx0, rx1 = max(0, gx0 - px), min(full_shape[2], gx1 + px)
    roi_bbox = ((rz0, rz1), (ry0, ry1), (rx0, rx1))
    roi_shape = (rz1 - rz0, ry1 - ry0, rx1 - rx0)

    nums, pads, padded_shape, starts = axis_plan(roi_shape, crop, stride)
    total_patches = math.prod(nums)
    print(
        f"[init] full_shape={full_shape} gt_bbox_zyx=({gz0}:{gz1},{gy0}:{gy1},{gx0}:{gx1}) "
        f"pad_zyx=({pz},{py},{px}) roi_bbox_zyx=({rz0}:{rz1},{ry0}:{ry1},{rx0}:{rx1}) "
        f"roi_shape={roi_shape} crop={crop} stride={stride} grid={nums} total_patches={total_patches} "
        f"devices={devices} batch_size={args.batch_size}",
        flush=True,
    )

    t_load = time.time()
    raw_padded, _, raw_dtype = load_padded_raw_from_full_tiff(args.raw, roi_bbox, pads)
    assert raw_padded.shape == padded_shape, (raw_padded.shape, padded_shape)
    print(f"[load] loaded padded raw slab shape={raw_padded.shape} dtype={raw_dtype} in {time.time()-t_load:.2f}s", flush=True)

    weight = gaussian_weight(crop, sigma=0.2, mu=0.0)
    z_starts = starts[0]
    y_starts = starts[1]
    x_starts = starts[2]

    # Partition z_starts evenly across devices
    n_dev = len(devices)
    z_splits = [z_starts[i::n_dev] for i in range(n_dev)]
    # Better: contiguous z splits so each worker only allocates its own Z slab
    edges = np.linspace(0, len(z_starts), n_dev + 1, dtype=int)
    z_splits = [z_starts[edges[i]:edges[i + 1]] for i in range(n_dev)]

    results: list[dict | None] = [None] * n_dev
    errors: list[BaseException] = []
    progress_counts = [0] * n_dev
    t_inf = time.time()

    def worker(idx: int, dev_str: str, my_z_starts: list[int]) -> None:
        try:
            dev = torch.device(dev_str)
            model = load_model(args.ckpt, dev)
            z_lo = min(my_z_starts)
            z_hi = max(my_z_starts) + crop[0]
            local_z = z_hi - z_lo
            local_affs = np.zeros((3, local_z, padded_shape[1], padded_shape[2]), dtype=np.float32)
            local_bound = np.zeros((local_z, padded_shape[1], padded_shape[2]), dtype=np.float32)
            local_weight = np.zeros((local_z, padded_shape[1], padded_shape[2]), dtype=np.float32)

            batch_patches = []
            batch_coords = []
            bs = max(1, args.batch_size)
            my_total = len(my_z_starts) * len(y_starts) * len(x_starts)
            next_report = max(256, my_total // 20)

            def flush() -> None:
                if not batch_patches:
                    return
                arr = np.stack(batch_patches, axis=0)[:, np.newaxis].astype(np.float32) / 255.0
                tensor = torch.from_numpy(arr).to(device=dev, dtype=torch.float32, non_blocking=True)
                with torch.no_grad():
                    pred_affs, pred_bound = model(tensor)
                affs_np = pred_affs.detach().cpu().numpy()
                bound_np = pred_bound.detach().cpu().numpy()
                for i, (z, y, x) in enumerate(batch_coords):
                    lz = z - z_lo
                    zsl = slice(lz, lz + crop[0])
                    ysl = slice(y, y + crop[1])
                    xsl = slice(x, x + crop[2])
                    local_affs[:, zsl, ysl, xsl] += affs_np[i] * weight[np.newaxis, ...]
                    local_bound[zsl, ysl, xsl] += bound_np[i, 0] * weight
                    local_weight[zsl, ysl, xsl] += weight
                batch_patches.clear()
                batch_coords.clear()

            for z in my_z_starts:
                for y in y_starts:
                    for x in x_starts:
                        patch = raw_padded[z : z + crop[0], y : y + crop[1], x : x + crop[2]]
                        batch_patches.append(patch)
                        batch_coords.append((z, y, x))
                        progress_counts[idx] += 1
                        if len(batch_patches) >= bs:
                            flush()
                        if progress_counts[idx] >= next_report or progress_counts[idx] == my_total:
                            done_all = sum(progress_counts)
                            elapsed = time.time() - t_inf
                            rate = done_all / max(elapsed, 1e-6)
                            eta = (total_patches - done_all) / max(rate, 1e-6)
                            print(
                                f"[infer] {dev_str}: {progress_counts[idx]}/{my_total} | "
                                f"total {done_all}/{total_patches} ({100*done_all/total_patches:.1f}%) "
                                f"{rate:.1f} patch/s ETA {eta:.0f}s",
                                flush=True,
                            )
                            next_report += max(256, my_total // 20)
            flush()
            results[idx] = {
                "z_lo": z_lo,
                "z_hi": z_hi,
                "affs": local_affs,
                "bound": local_bound,
                "weight": local_weight,
            }
            del model
            torch.cuda.empty_cache()
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(i, d, z_splits[i]), daemon=False)
        for i, d in enumerate(devices)
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]

    infer_seconds = time.time() - t_inf
    print(f"[infer] finished all {total_patches} patches in {infer_seconds:.2f}s ({total_patches/infer_seconds:.1f} patch/s)", flush=True)

    # Combine worker slabs into padded volume, normalize, crop to ROI, quantize to uint8
    t_merge = time.time()
    out_affs = np.zeros((3,) + padded_shape, dtype=np.float32)
    out_bound = np.zeros(padded_shape, dtype=np.float32)
    out_weight = np.zeros(padded_shape, dtype=np.float32)
    for r in results:
        assert r is not None
        zsl = slice(r["z_lo"], r["z_hi"])
        out_affs[:, zsl] += r["affs"]
        out_bound[zsl] += r["bound"]
        out_weight[zsl] += r["weight"]
    results.clear()

    pz_i, py_i, px_i = pads
    sl_z = slice(pz_i, padded_shape[0] - pz_i if pz_i else None)
    sl_y = slice(py_i, padded_shape[1] - py_i if py_i else None)
    sl_x = slice(px_i, padded_shape[2] - px_i if px_i else None)

    w_roi = np.maximum(out_weight[sl_z, sl_y, sl_x], 1e-8)
    affs_f32 = out_affs[:, sl_z, sl_y, sl_x] / w_roi[np.newaxis, ...]
    bound_f32 = out_bound[sl_z, sl_y, sl_x] / w_roi
    del out_affs, out_bound, out_weight, w_roi

    if not (np.isfinite(affs_f32).all() and np.isfinite(bound_f32).all()):
        raise RuntimeError("Non-finite values detected in predictions!")

    stats_f32 = {
        "affinity_min": float(affs_f32.min()),
        "affinity_max": float(affs_f32.max()),
        "affinity_channel_means": [float(affs_f32[c].mean()) for c in range(3)],
        "boundary_min": float(bound_f32.min()),
        "boundary_max": float(bound_f32.max()),
        "boundary_mean": float(bound_f32.mean()),
    }

    affs_u8 = np.rint(np.clip(affs_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
    bound_u8 = np.rint(np.clip(bound_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
    del affs_f32, bound_f32
    print(f"[merge] normalized & quantized in {time.time()-t_merge:.2f}s | stats={stats_f32}", flush=True)

    # Extract raw ROI for visualization before releasing raw_padded
    raw_roi = raw_padded[sl_z, sl_y, sl_x].copy()
    del raw_padded

    gt_rel_bbox_zyx = [
        [gz0 - rz0, gz1 - rz0],
        [gy0 - ry0, gy1 - ry0],
        [gx0 - rx0, gx1 - rx0],
    ]
    metadata = {
        "version": "vol10_B1-B8_official_segneuron_pad32_128_128_v1",
        "frozen": True,
        "raw_path": str(args.raw.resolve()),
        "raw_full_shape_zyx": list(full_shape),
        "raw_dtype": raw_dtype,
        "voxel_size_nm_zyx": [40.0, 8.0, 8.0],
        "label_path": args.label_path,
        "label_sha256": args.label_sha256,
        "checkpoint_path": str(args.ckpt.resolve()),
        "checkpoint_sha256": sha256_file(args.ckpt),
        "gt_bbox_zyx_half_open": [[gz0, gz1], [gy0, gy1], [gx0, gx1]],
        "pad_zyx": [pz, py, px],
        "roi_bbox_zyx_half_open": [[rz0, rz1], [ry0, ry1], [rx0, rx1]],
        "roi_origin_zyx": [rz0, ry0, rx0],
        "roi_shape_zyx": list(roi_shape),
        "gt_bbox_in_roi_zyx_half_open": gt_rel_bbox_zyx,
        "affinity_shape_czyx": list(affs_u8.shape),
        "boundary_shape_zyx": list(bound_u8.shape),
        "affinity_directions": AFFINITY_DIRECTIONS,
        "normalization": {"mode": "255", "scale": 255.0, "input_dtype": raw_dtype},
        "inference": {
            "precision": "fp32",
            "crop_zyx": list(crop),
            "stride_zyx": list(stride),
            "gaussian_sigma": 0.2,
            "gaussian_mu": 0.0,
            "internal_grid_pad_zyx": pads,
            "context_mode": "real_raw_in_bounds_reflect_at_volume_edge",
            "patch_grid_zyx": nums,
            "num_patches": total_patches,
            "devices": devices,
            "batch_size": args.batch_size,
            "infer_seconds": round(infer_seconds, 3),
        },
        "h5_encoding": {
            "dtype": "uint8",
            "scale": 255.0,
            "compression": "gzip",
            "compression_level": 4,
            "shuffle": True,
            "chunks_zyx": list(args.h5_chunk),
        },
        "prediction_stats_f32": stats_f32,
    }

    t_write = time.time()
    h5_path = out_dir / "vol10_roi_official_segneuron_predictions.h5"
    tmp_h5 = out_dir / "vol10_roi_official_segneuron_predictions.h5.tmp"
    zc, yc, xc = args.h5_chunk
    z_size, y_size, x_size = roi_shape
    with h5py.File(tmp_h5, "w") as f:
        f.attrs["format"] = "SegNeuron predictions (ROI)"
        f.attrs["frozen"] = True
        f.attrs["probability_encoding"] = "uint8 0..255 maps to 0..1"
        f.attrs["roi_origin_zyx"] = np.asarray([rz0, ry0, rx0], dtype=np.int64)
        f.attrs["roi_shape_zyx"] = np.asarray(roi_shape, dtype=np.int64)
        f.attrs["gt_bbox_zyx_half_open"] = np.asarray([[gz0, gz1], [gy0, gy1], [gx0, gx1]], dtype=np.int64)
        f.attrs["pad_zyx"] = np.asarray([pz, py, px], dtype=np.int64)
        f.attrs["metadata_json"] = json.dumps(metadata)

        aff_ds = f.create_dataset(
            "affs",
            data=affs_u8,
            dtype=np.uint8,
            chunks=(1, min(zc, z_size), min(yc, y_size), min(xc, x_size)),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )
        aff_ds.attrs["axes"] = "czyx"
        aff_ds.attrs["scale"] = 255.0
        aff_ds.attrs["roi_origin_zyx"] = np.asarray([rz0, ry0, rx0], dtype=np.int64)
        aff_ds.attrs["directions_json"] = json.dumps(AFFINITY_DIRECTIONS)

        bound_ds = f.create_dataset(
            "bound",
            data=bound_u8,
            dtype=np.uint8,
            chunks=(min(zc, z_size), min(yc, y_size), min(xc, x_size)),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )
        bound_ds.attrs["axes"] = "zyx"
        bound_ds.attrs["scale"] = 255.0
        bound_ds.attrs["roi_origin_zyx"] = np.asarray([rz0, ry0, rx0], dtype=np.int64)

    os.replace(tmp_h5, h5_path)
    write_seconds = time.time() - t_write
    print(f"[write] wrote {h5_path} ({h5_path.stat().st_size / 1e9:.3f} GB) in {write_seconds:.2f}s", flush=True)

    vis_paths = make_vis(raw_roi, affs_u8, bound_u8, (gz0 - rz0, gz1 - rz0), rz0, out_dir / "vis")

    h5_sha256 = sha256_file(h5_path)
    metadata["h5_path"] = str(h5_path)
    metadata["h5_size_bytes"] = h5_path.stat().st_size
    metadata["h5_sha256"] = h5_sha256
    metadata["visualization_outputs"] = vis_paths
    metadata["total_wall_seconds"] = round(time.time() - t0, 3)

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    sums_path = out_dir / "SHA256SUMS"
    manifest_sha = sha256_file(manifest_path)
    sums_path.write_text(
        f"{h5_sha256}  {h5_path.name}\n{manifest_sha}  {manifest_path.name}\n",
        encoding="utf-8",
    )
    print(f"[done] total_wall={metadata['total_wall_seconds']}s h5_sha256={h5_sha256}", flush=True)


if __name__ == "__main__":
    main()
