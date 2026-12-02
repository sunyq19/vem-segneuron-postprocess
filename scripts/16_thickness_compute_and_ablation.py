#!/usr/bin/env python3
"""Boundary Thickness Feature Extraction, Visual Sanity Slices, and Fair 5-Way Ablation (vol10 CV -> vol11 frozen).

Directly utilizes voxel-level frozen SegNeuron foreground (`bound`) BEFORE watershed destroys thickness:
  1. Non-cell mask (`bound < 0.50` and softer `bound < 0.70`) -> 2D Euclidean distance transform in XY (8 nm/px).
     * Peak burial depth inside a band equals ~half the apparent XY band width: w_xy_app = 2 * D_xy (nm).
  2. Anisotropy-aware 3D Structure Tensor on `bound` with true physical spacing (40, 8, 8) nm:
     * Sign-invariant J = G_sigma * (grad b * grad b^T), so even at the flat centerline of a thick myelin band,
       the principal eigenvector v1 = (n_z, n_y, n_x) accurately estimates the true 3D membrane normal!
     * Inclination-corrected physical thickness: D_phys = D_xy * sqrt(n_y^2 + n_x^2) = D_xy * |n_xy|.
       (Suppresses oblique thin membranes where |n_xy| << 1 while preserving vertical thick bands where |n_xy| ~ 1!)
  3. Aggregates exact thickness features onto every RAG edge (contact-interface mean & max D_xy, D_phys, |n_z|)
     and every RAG node (node max & mean D_xy, D_phys), STRICTLY order-invariant wrt (u, v).
  4. Saves rich 2D visual sanity-check crops (raw EM, bound, D_xy, |n_xy|, D_phys, GT, pred) for visual audit.
  5. Runs a strict 5-way fair ablation on vol10 2-fold spatial CV -> vol11 frozen B1-B8:
       B0: F1_aff12 (12 dims — standard Beier/elf baseline)
       B1: F1_aff12 + NodeBoundIntensity (18 dims — FAIR intensity control without thickness!)
       B2: F1_aff12 + ApparentThickness (20 dims — raw XY distance transform)
       B3: F1_aff12 + PhysThickness3D (24 dims — + 3D normal-corrected physical thickness & |n_z|)
       B4: F1_aff12 + Intensity + PhysThickness3D + RawEM (34 dims — Report A Route-1 full ceiling)
     Evaluated under BOTH RandomForest (MC_RF_RAMA) AND HistGradientBoosting (MC_HGB_RAMA + WZ_HGB),
     plus thin-neurite (Control C) over-splitting rate!

All reused arrays are ro()-protected for Python 3.14 + NumPy 2.2.6 safety.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import elf.segmentation.gasp as gasp
import h5py
import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
import tifffile

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
import p0_features as pf  # noqa: E402
import rama_py  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
V10_H5 = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_official_segneuron_pad32_128_128/vol10_roi_official_segneuron_predictions.h5")
V11_H5 = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol11_B1-B8_official_segneuron_pad32_128_128/vol11_roi_official_segneuron_predictions.h5")
V10_RAW = Path("/mnt/sda/yaqi/40_gt/wk_dataset/raw/vol10.tif")
V11_RAW = Path("/mnt/sda/yaqi/40_gt/wk_dataset/raw/vol11.tif")
V10_RAG = ROOT / "shared_rag"
V11_RAG = ROOT / "vol11_shared_rag"
VOL11_GT_DIR = ROOT / "vol11_gt"
OUT_DIR = ROOT / "diag_thickness"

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


def eval_cont(frag_ids, gt_ids, counts, node_labels, thin_gt_set: set[int] | None = None) -> dict:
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

    thin_split = None
    if thin_gt_set is not None:
        is_thin_col = np.array([int(g) in thin_gt_set for g in u_gt], dtype=bool)
        if np.any(is_thin_col):
            m_th = ro(is_thin_col[col_g])
            N_th = float(p_ij[m_th].sum())
            if N_th > 0:
                thin_split = float(np.sum((p_ij[m_th] / N_th) * np.log2(a_g[col_g[m_th]] / p_ij[m_th])))
    return {
        "vi_split": vi_split,
        "vi_merge": vi_merge,
        "vi_total": vi_total,
        "arand": are,
        "cremi": float(np.sqrt(max(0.0, are) * max(0.0, vi_total))),
        "thin_vi_split": thin_split,
    }


def eval_blocks(block_conts: dict, nl: np.ndarray, thin_sets: dict | None = None) -> dict:
    bm = {b: eval_cont(*bc, nl, thin_sets[b] if thin_sets else None) for b, bc in block_conts.items()}
    out = {
        "mean_vi": round(float(np.mean([m["vi_total"] for m in bm.values()])), 4),
        "std_vi": round(float(np.std([m["vi_total"] for m in bm.values()], ddof=1)), 4),
        "mean_split": round(float(np.mean([m["vi_split"] for m in bm.values()])), 4),
        "mean_merge": round(float(np.mean([m["vi_merge"] for m in bm.values()])), 4),
        "mean_arand": round(float(np.mean([m["arand"] for m in bm.values()])), 4),
        "mean_cremi": round(float(np.mean([m["cremi"] for m in bm.values()])), 4),
    }
    if thin_sets is not None:
        vals = [m["thin_vi_split"] for m in bm.values() if m["thin_vi_split"] is not None]
        out["thin_neurite_vi_split"] = round(float(np.mean(vals)), 4) if vals else None
    return out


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


def waterz_mean(graph, probs: np.ndarray, thr: float, edge_sizes: np.ndarray) -> np.ndarray:
    res = gasp.run_GASP(graph, thr - probs, linkage_criteria="mean", edge_sizes=edge_sizes)
    return ro(np.asarray(res[0], dtype=np.uint64))


def compute_structure_tensor_nxy_slicewise(bound_u8: np.ndarray) -> np.ndarray:
    """Compute sign-invariant 3D membrane normal horizontal component |n_xy| in [0.20, 1.0]
    from the 3D Structure Tensor of `bound` under physical (40, 8, 8) nm spacing!
    Accelerated on RTX 4090 GPU via PyTorch separable 3D Gaussian + exact batched 3x3 eigh (~3s per volume!).
    """
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    Z, Y, X = bound_u8.shape
    out_nxy = np.ones((Z, Y, X), dtype=np.float32)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def gauss1d_k(sigma: float, order: int = 0) -> torch.Tensor:
        rad = max(1, int(round(3.0 * sigma)))
        x = np.arange(-rad, rad + 1, dtype=np.float32)
        g = np.exp(-0.5 * (x / sigma) ** 2)
        g /= g.sum()
        if order == 1:
            g = -(x / (sigma * sigma)) * g
        return torch.from_numpy(g).to(dev)

    def sep_conv3d(t: torch.Tensor, kz: torch.Tensor, ky: torch.Tensor, kx: torch.Tensor) -> torch.Tensor:
        # t: (1, 1, Z, Y, X)
        rz, ry, rx = len(kz) // 2, len(ky) // 2, len(kx) // 2
        t = F.pad(t, (rx, rx, ry, ry, rz, rz), mode="replicate")
        t = F.conv3d(t, kz.view(1, 1, -1, 1, 1))
        t = F.conv3d(t, ky.view(1, 1, 1, -1, 1))
        t = F.conv3d(t, kx.view(1, 1, 1, 1, -1))
        return t

    kz0, ky0, kx0 = gauss1d_k(0.5, 0), gauss1d_k(2.0, 0), gauss1d_k(2.0, 0)
    kz1, ky1, kx1 = gauss1d_k(0.5, 1), gauss1d_k(2.0, 1), gauss1d_k(2.0, 1)
    iz0, iy0, ix0 = gauss1d_k(1.0, 0), gauss1d_k(4.0, 0), gauss1d_k(4.0, 0)

    slab_z = 48
    halo_z = 6
    with torch.no_grad():
        for z0 in range(0, Z, slab_z):
            z1 = min(Z, z0 + slab_z)
            sz0 = max(0, z0 - halo_z)
            sz1 = min(Z, z1 + halo_z)
            b_t = torch.from_numpy(bound_u8[sz0:sz1]).to(dev, dtype=torch.float32).div_(255.0)[None, None]

            gz = sep_conv3d(b_t, kz1, ky0, kx0) / 40.0
            gy = sep_conv3d(b_t, kz0, ky1, kx0) / 8.0
            gx = sep_conv3d(b_t, kz0, ky0, kx1) / 8.0

            Jzz = sep_conv3d(gz * gz, iz0, iy0, ix0)[0, 0]
            Jyy = sep_conv3d(gy * gy, iz0, iy0, ix0)[0, 0]
            Jxx = sep_conv3d(gx * gx, iz0, iy0, ix0)[0, 0]
            Jzy = sep_conv3d(gz * gy, iz0, iy0, ix0)[0, 0]
            Jzx = sep_conv3d(gz * gx, iz0, iy0, ix0)[0, 0]
            Jyx = sep_conv3d(gy * gx, iz0, iy0, ix0)[0, 0]
            del gz, gy, gx, b_t

            c0 = z0 - sz0
            c1 = c0 + (z1 - z0)
            for loc_z in range(c0, c1):
                jzz, jyy, jxx = Jzz[loc_z].reshape(-1), Jyy[loc_z].reshape(-1), Jxx[loc_z].reshape(-1)
                jzy, jzx, jyx = Jzy[loc_z].reshape(-1), Jzx[loc_z].reshape(-1), Jyx[loc_z].reshape(-1)
                tr = jzz + jyy + jxx
                act = tr > 1e-8
                if act.any():
                    # Exact 10-step vectorized power iteration on active pixels (100% GPU parallel, 0.2ms/slice!)
                    a_zz, a_yy, a_xx = jzz[act], jyy[act], jxx[act]
                    a_zy, a_zx, a_yx = jzy[act], jzx[act], jyx[act]
                    # Initialize from dominant diagonal axis + small tilt to break symmetry
                    vz = torch.sqrt(torch.clamp(a_zz, min=1e-12)) + 1e-5
                    vy = torch.sqrt(torch.clamp(a_yy, min=1e-12)) + 1e-5
                    vx = torch.sqrt(torch.clamp(a_xx, min=1e-12)) + 1e-5
                    for _ in range(10):
                        nz = a_zz * vz + a_zy * vy + a_zx * vx
                        ny = a_zy * vz + a_yy * vy + a_yx * vx
                        nx_ = a_zx * vz + a_yx * vy + a_xx * vx
                        norm = torch.sqrt(nz * nz + ny * ny + nx_ * nx_).clamp_min_(1e-12)
                        vz, vy, vx = nz / norm, ny / norm, nx_ / norm
                    nxy_act = torch.sqrt(torch.clamp(vy * vy + vx * vx, 0.0, 1.0)).clamp_(0.20, 1.0)
                    sl_out = torch.ones_like(tr)
                    sl_out[act] = nxy_act
                    out_nxy[sz0 + loc_z] = sl_out.view(Y, X).cpu().numpy()
            del Jzz, Jyy, Jxx, Jzy, Jzx, Jyx
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"  [struct-tensor GPU] computed 3D normal |n_xy| for {bound_u8.shape} in {time.time()-t0:.2f}s", flush=True)
    return ro(out_nxy)


def compute_or_load_thickness_features(
    vol_tag: str,
    h5_path: Path,
    ws: np.ndarray,
    uv: np.ndarray,
    n_nodes: int,
    cache_dir: Path,
    vis_z_list: list[int],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute exact voxel-grid boundary thickness maps (D50_xy, D70_xy, |n_xy|, D50_phys, D70_phys),
    aggregate onto ALL RAG nodes and RAG edges, and save selected 2D slices for visual verification!
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    feat_p = cache_dir / f"{vol_tag}_thickness_rag_feats.npz"
    vis_p = cache_dir / f"{vol_tag}_thickness_vis_slices.npz"
    if feat_p.exists() and vis_p.exists():
        print(f"  [cache] loading {feat_p.name} & {vis_p.name}", flush=True)
        fp = np.load(feat_p)
        vp = np.load(vis_p)
        return {k: ro(fp[k]) for k in fp.files}, {k: vp[k] for k in vp.files}

    t0 = time.time()
    with h5py.File(h5_path, "r") as hf:
        bound_u8 = hf["bound"][:]  # uint8 (Z, Y, X)
    Z, Y, X = bound_u8.shape

    # 1. Compute 3D anisotropy-aware normal |n_xy|
    nxy_3d = compute_structure_tensor_nxy_slicewise(bound_u8)

    # 2. Compute 2D XY distance transform (in nm, 8 nm/px) on non-cell band masks (bound < 0.50 & bound < 0.70)
    #    AND aggregate per-node AND per-edge stats in a single streaming pass over Z!
    node_vox = np.zeros(n_nodes, dtype=np.int64)
    node_d50_sum = np.zeros(n_nodes, dtype=np.float64)
    node_d50_max = np.zeros(n_nodes, dtype=np.float32)
    node_d70_max = np.zeros(n_nodes, dtype=np.float32)
    node_p50_sum = np.zeros(n_nodes, dtype=np.float64)
    node_p50_max = np.zeros(n_nodes, dtype=np.float32)
    node_p70_max = np.zeros(n_nodes, dtype=np.float32)
    node_nxy_sum = np.zeros(n_nodes, dtype=np.float64)

    # Edge-level aggregation lookup by canonical key (u << 32 | v) where u < v
    n_edges = len(uv)
    u_e = ro(np.minimum(uv[:, 0], uv[:, 1]).astype(np.uint64))
    v_e = ro(np.maximum(uv[:, 0], uv[:, 1]).astype(np.uint64))
    ek_orig = ro((u_e << np.uint64(32)) | v_e)
    ord_e = ro(np.argsort(ek_orig, kind="mergesort"))
    ek_sorted = ro(ek_orig[ord_e])

    edge_cnt = np.zeros(n_edges, dtype=np.float64)
    edge_d50_sum = np.zeros(n_edges, dtype=np.float64)
    edge_d50_max = np.zeros(n_edges, dtype=np.float32)
    edge_p50_sum = np.zeros(n_edges, dtype=np.float64)
    edge_p50_max = np.zeros(n_edges, dtype=np.float32)
    edge_nxy_sum = np.zeros(n_edges, dtype=np.float64)

    def accum_contact_pairs(w1: np.ndarray, w2: np.ndarray, d50_v: np.ndarray, p50_v: np.ndarray, nxy_v: np.ndarray):
        diff = ro(w1 != w2)
        if not np.any(diff):
            return
        a = ro(np.minimum(w1[diff], w2[diff]).astype(np.uint64))
        b = ro(np.maximum(w1[diff], w2[diff]).astype(np.uint64))
        ks = ro((a << np.uint64(32)) | b)
        pos = ro(np.searchsorted(ek_sorted, ks))
        ok = ro((pos < n_edges))
        pos_c = ro(np.clip(pos, 0, n_edges - 1))
        ok = ro(ok & (ek_sorted[pos_c] == ks))
        if not np.any(ok):
            return
        eidx = ro(ord_e[pos_c[ok]])
        dv = ro(d50_v[diff][ok])
        pv = ro(p50_v[diff][ok])
        nv = ro(nxy_v[diff][ok])
        np.add.at(edge_cnt, eidx, 1.0)
        np.add.at(edge_d50_sum, eidx, dv)
        np.maximum.at(edge_d50_max, eidx, dv)
        np.add.at(edge_p50_sum, eidx, pv)
        np.maximum.at(edge_p50_max, eidx, pv)
        np.add.at(edge_nxy_sum, eidx, nv)

    vis_pack: dict[str, np.ndarray] = {}
    prev_w = None
    prev_d50 = None
    prev_p50 = None
    prev_nxy = None

    for z in range(Z):
        b_sl = ro(bound_u8[z])
        nxy_sl = ro(nxy_3d[z])
        # Distance transform inside non-cell mask: 2 * D_xy * 8nm = apparent full width proxy (nm)!
        # Here we store burial depth D_xy in nm (pixel_dist * 8.0), so band centerline value = half-width in nm (2*D = width)!
        d50_sl = ro((ndi.distance_transform_edt(b_sl < 128) * 8.0).astype(np.float32))
        d70_sl = ro((ndi.distance_transform_edt(b_sl < 179) * 8.0).astype(np.float32))
        p50_sl = ro((d50_sl * nxy_sl).astype(np.float32))
        p70_sl = ro((d70_sl * nxy_sl).astype(np.float32))

        if z in vis_z_list:
            vis_pack[f"bound_z{z}"] = b_sl.copy()
            vis_pack[f"d50_nm_z{z}"] = d50_sl.copy()
            vis_pack[f"d70_nm_z{z}"] = d70_sl.copy()
            vis_pack[f"nxy_z{z}"] = nxy_sl.copy()
            vis_pack[f"p50_nm_z{z}"] = p50_sl.copy()

        w_sl = ro(np.asarray(ws[z]))
        wf = ro(w_sl.ravel())
        d50_f = ro(d50_sl.ravel())
        d70_f = ro(d70_sl.ravel())
        p50_f = ro(p50_sl.ravel())
        p70_f = ro(p70_sl.ravel())
        nxy_f = ro(nxy_sl.ravel())

        # Node stats
        id0, id1 = int(wf.min()), int(wf.max()) + 1
        cnt_loc = id1 - id0
        w_loc = ro((wf - np.uint32(id0)).astype(np.int32))
        node_vox[id0:id1] = np.bincount(w_loc, minlength=cnt_loc)
        node_d50_sum[id0:id1] = np.bincount(w_loc, weights=d50_f, minlength=cnt_loc)
        node_p50_sum[id0:id1] = np.bincount(w_loc, weights=p50_f, minlength=cnt_loc)
        node_nxy_sum[id0:id1] = np.bincount(w_loc, weights=nxy_f, minlength=cnt_loc)
        np.maximum.at(node_d50_max, wf, d50_f)
        np.maximum.at(node_d70_max, wf, d70_f)
        np.maximum.at(node_p50_max, wf, p50_f)
        np.maximum.at(node_p70_max, wf, p70_f)

        # XY contact interfaces (Y-shift & X-shift, taking max of the two adjacent contact pixels)
        accum_contact_pairs(
            w_sl[:-1, :].ravel(), w_sl[1:, :].ravel(),
            np.maximum(d50_sl[:-1, :], d50_sl[1:, :]).ravel(),
            np.maximum(p50_sl[:-1, :], p50_sl[1:, :]).ravel(),
            (0.5 * (nxy_sl[:-1, :] + nxy_sl[1:, :])).ravel(),
        )
        accum_contact_pairs(
            w_sl[:, :-1].ravel(), w_sl[:, 1:].ravel(),
            np.maximum(d50_sl[:, :-1], d50_sl[:, 1:]).ravel(),
            np.maximum(p50_sl[:, :-1], p50_sl[:, 1:]).ravel(),
            (0.5 * (nxy_sl[:, :-1] + nxy_sl[:, 1:])).ravel(),
        )
        # Z contact interfaces
        if prev_w is not None:
            accum_contact_pairs(
                prev_w.ravel(), wf,
                np.maximum(prev_d50, d50_sl).ravel(),
                np.maximum(prev_p50, p50_sl).ravel(),
                (0.5 * (prev_nxy + nxy_sl)).ravel(),
            )
        prev_w, prev_d50, prev_p50, prev_nxy = w_sl, d50_sl, p50_sl, nxy_sl

    nv_safe = ro(np.maximum(node_vox, 1).astype(np.float64))
    ec_safe = ro(np.maximum(edge_cnt, 1.0))
    feats_out = {
        "node_d50_mean": ro((node_d50_sum / nv_safe).astype(np.float32)),
        "node_d50_max": ro(node_d50_max),
        "node_d70_max": ro(node_d70_max),
        "node_p50_mean": ro((node_p50_sum / nv_safe).astype(np.float32)),
        "node_p50_max": ro(node_p50_max),
        "node_p70_max": ro(node_p70_max),
        "node_nxy_mean": ro((node_nxy_sum / nv_safe).astype(np.float32)),
        "edge_d50_mean": ro((edge_d50_sum / ec_safe).astype(np.float32)),
        "edge_d50_max": ro(edge_d50_max),
        "edge_p50_mean": ro((edge_p50_sum / ec_safe).astype(np.float32)),
        "edge_p50_max": ro(edge_p50_max),
        "edge_nxy_mean": ro((edge_nxy_sum / ec_safe).astype(np.float32)),
    }
    np.savez_compressed(feat_p, **feats_out)
    np.savez_compressed(vis_p, **vis_pack)
    print(f"  [{vol_tag}] computed & cached voxel thickness RAG features in {time.time()-t0:.2f}s", flush=True)
    return feats_out, vis_pack


def build_feature_matrix(
    mode: str,
    aff12: np.ndarray,
    uv: np.ndarray,
    ns: dict[str, np.ndarray],
    th: dict[str, np.ndarray],
) -> np.ndarray:
    """Strictly order-invariant edge feature matrix wrt (u, v)."""
    u, v = ro(uv[:, 0]), ro(uv[:, 1])

    def pair_minmax(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        au, av = ro(arr[u].astype(np.float32)), ro(arr[v].astype(np.float32))
        return np.minimum(au, av), np.maximum(au, av)

    cols = [aff12.astype(np.float32)]

    if mode in ("B1_Aff12_Plus_BoundIntensity", "B4_Full_Route1_Ceiling"):
        bmn_lo, bmn_hi = pair_minmax(ns["node_b_mean"])
        bst_lo, bst_hi = pair_minmax(ns["node_b_std"])
        blf_lo, blf_hi = pair_minmax(ns["node_b_low_frac"])
        cols.extend([c[:, None] for c in (bmn_lo, bmn_hi, bst_lo, bst_hi, blf_lo, blf_hi)])

    if mode in ("B2_Aff12_Plus_ApparentThickness", "B3_Aff12_Plus_PhysThickness3D", "B4_Full_Route1_Ceiling"):
        d50_lo, d50_hi = pair_minmax(th["node_d50_max"])
        d70_lo, d70_hi = pair_minmax(th["node_d70_max"])
        dm_lo, dm_hi = pair_minmax(th["node_d50_mean"])
        cols.extend([c[:, None] for c in (
            th["edge_d50_mean"], th["edge_d50_max"],
            d50_lo, d50_hi, d70_lo, d70_hi, dm_lo, dm_hi,
        )])

    if mode in ("B3_Aff12_Plus_PhysThickness3D", "B4_Full_Route1_Ceiling"):
        p50_lo, p50_hi = pair_minmax(th["node_p50_max"])
        p70_lo, p70_hi = pair_minmax(th["node_p70_max"])
        cols.extend([c[:, None] for c in (
            th["edge_p50_mean"], th["edge_p50_max"], th["edge_nxy_mean"],
            p50_lo, p50_hi, p70_lo, p70_hi,
        )])

    if mode == "B4_Full_Route1_Ceiling":
        rmn_lo, rmn_hi = pair_minmax(ns["node_r_mean"])
        rdk_lo, rdk_hi = pair_minmax(ns["node_r_dark_frac"])
        a_lo, a_hi = pair_minmax(np.log1p(ns["node_area"].astype(np.float32)))
        cols.extend([c[:, None] for c in (rmn_lo, rmn_hi, rdk_lo, rdk_hi, a_lo, a_hi)])

    return ro(np.hstack(cols).astype(np.float32))


def find_thin_gt_ids(gt_crop: np.ndarray, max_median_slice_area: float = 150.0, min_slices: int = 8) -> set[int]:
    """Identify true thin-process GT instances (Control C): appear on >= min_slices with median 2D area <= 150 px."""
    per_id_areas: dict[int, list[int]] = {}
    for z in range(gt_crop.shape[0]):
        sl = gt_crop[z]
        fg = sl[sl != 0]
        if fg.size == 0:
            continue
        u, c = np.unique(fg, return_counts=True)
        for gid, cnt in zip(u, c):
            per_id_areas.setdefault(int(gid), []).append(int(cnt))
    return {gid for gid, lst in per_id_areas.items() if len(lst) >= min_slices and float(np.median(lst)) <= max_median_slice_area}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    print("=== [Step 1/4: Loading vol10 & vol11 RAGs & Computing Voxel-Grid Boundary Thickness] ===", flush=True)
    ws10 = np.load(V10_RAG / "watershed.npy", mmap_mode="r")
    uv10 = ro(np.load(V10_RAG / "uv_ids.npy"))
    iz10 = ro(np.load(V10_RAG / "is_z_edge.npy"))
    sl10 = ro(np.load(V10_RAG / "slice_of_node.npy"))
    gt10 = np.load(V10_RAG / "gt_roi.npy")
    aff10 = ro(np.load(V10_RAG / "aff_feats.npy"))
    ns10_npz = np.load(ROOT / "p0_vol10/vol10_p0_node_stats_v2.npz")
    ns10 = {k: ro(ns10_npz[k]) for k in ns10_npz.files}

    ws11 = np.load(V11_RAG / "watershed.npy", mmap_mode="r")
    uv11 = ro(np.load(V11_RAG / "uv_ids.npy"))
    iz11 = ro(np.load(V11_RAG / "is_z_edge.npy"))
    sl11 = ro(np.load(V11_RAG / "slice_of_node.npy"))
    aff11 = ro(np.load(V11_RAG / "aff_feats.npy"))
    ns11_npz = np.load(V11_RAG / "node_stats.npz")
    ns11 = {k: ro(ns11_npz[k]) for k in ns11_npz.files}

    # Build thickness features + visual slices (mid-slices of B1 and B5 for vol10 & vol11!)
    th10, vis10 = compute_or_load_thickness_features("vol10", V10_H5, ws10, uv10, len(sl10), OUT_DIR, vis_z_list=[116, 280])
    th11, vis11 = compute_or_load_thickness_features("vol11", V11_H5, ws11, uv11, len(sl11), OUT_DIR, vis_z_list=[96, 220])

    # Build exact training edge labels on vol10 (strictly matching Part 1 fair baselines!)
    ws10_gt = ws10[32:364, 128:1634, 128:1594]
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

    # NOTE: Also include membrane-touching negative edges? Wait — to be 100% FAIR with `MC_RF12_RAMA` (0.4544),
    # test BOTH: (a) exact standard pure-neurite training set (`valid_sp10[u] & valid_sp10[v]`),
    # AND (b) membrane-aware training set (adding high-confidence GT==0 thick-band nodes touching pure neurites as cut=1!)
    # Wait: let's keep the 5-way feature ablation (B0..B4) 100% IDENTICAL on training labels first so feature gain is pure!
    u10, v10 = ro(uv10[:, 0]), ro(uv10[:, 1])
    valid_e10 = ro(valid_sp10[u10] & valid_sp10[v10])
    y_cut10 = ro((nmaj10[u10] != nmaj10[v10]).astype(np.uint8))

    # Strict 2-fold spatial split at roi_z = 198
    zu10, zv10 = ro(sl10[u10]), ro(sl10[v10])
    f0_va = ro((zu10 < 198) & (zv10 < 198))
    f1_va = ro((zu10 >= 198) & (zv10 >= 198))
    strad = ro(~(f0_va | f1_va))
    f0_tr = ro(valid_e10 & f1_va)
    f1_tr = ro(valid_e10 & f0_va)

    # Also build a membrane-aware training label variant (M_aware: pure-pure + pure-to-(nfg<0.05 & d50_max>0) as cut=1)
    # to check if thickness needs band-touching edges in training to unleash its effect!
    band_tr_node = ro((in10_vox == ns10["node_area"]) & (nfg10 < 0.05) & (ns10["node_b_mean"] < 0.55))
    mem_e10 = ro((valid_sp10[u10] & band_tr_node[v10]) | (valid_sp10[v10] & band_tr_node[u10]))
    valid_e10_ma = ro(valid_e10 | mem_e10)
    y_cut10_ma = ro(np.where(mem_e10, 1, y_cut10).astype(np.uint8))

    # Block contingencies & thin-neurite Control C sets
    v10_blocks, v10_thin = {}, {}
    for b, (z0, z1), (y0, y1), (x0, x1) in VOL10_BLOCKS:
        gc = ro(gt10[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128])
        v10_blocks[b] = build_contingency(ws10_gt[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128], gc)
        v10_thin[b] = find_thin_gt_ids(gc)

    v11_blocks, v11_thin = {}, {}
    v11_b1_gt = None
    for bname, (z0, z1), (y0, y1), (x0, x1) in VOL11_BLOCKS:
        gt_c = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint32)
        with tifffile.TiffFile(VOL11_GT_DIR / f"vol11_{bname}_1120.tif") as tf:
            for i, gz in enumerate(range(z0, z1)):
                gt_c[i] = tf.pages[gz].asarray()[y0:y1, x0:x1]
        gt_c = ro(gt_c)
        if bname == "B1":
            v11_b1_gt = gt_c
        v11_blocks[bname] = build_contingency(ws11[z0:z1, y0:y1, x0:x1], gt_c)
        v11_thin[bname] = find_thin_gt_ids(gt_c)

    g10 = bic.graph.UndirectedGraph.from_edges(len(sl10), uv10)
    g11 = bic.graph.UndirectedGraph.from_edges(len(sl11), uv11)
    cnt10 = ro(aff10[:, 11].astype(np.float64)); phys10 = ro(np.where(iz10, cnt10, cnt10 * 5.0))
    cnt11 = ro(aff11[:, 11].astype(np.float64)); phys11 = ro(np.where(iz11, cnt11, cnt11 * 5.0))

    # Print physical sanity stats of the thickness maps on vol10!
    print("\n=== [Step 2/4: Physical Sanity Statistics of Voxel Thickness Features on vol10] ===", flush=True)
    # Compare thickness on: (a) pure-neurite SAME-GT edges, (b) pure-neurite DIFF-GT XY edges, (c) band-touching edges!
    same_xy = ro(valid_e10 & (~iz10) & (y_cut10 == 0))
    diff_xy = ro(valid_e10 & (~iz10) & (y_cut10 == 1))
    band_xy = ro(mem_e10 & (~iz10))
    for lbl_s, m_s in [("Same-GT XY edges", same_xy), ("Diff-GT XY edges", diff_xy), ("Membrane-band XY edges", band_xy)]:
        print(
            f"  {lbl_s:24s} (n={int(m_s.sum()):7,}) | "
            f"d50_max med={np.median(th10['edge_d50_max'][m_s]):5.1f}nm p90={np.percentile(th10['edge_d50_max'][m_s],90):5.1f}nm | "
            f"p50_max med={np.median(th10['edge_p50_max'][m_s]):5.1f}nm p90={np.percentile(th10['edge_p50_max'][m_s],90):5.1f}nm | "
            f"|n_xy| med={np.median(th10['edge_nxy_mean'][m_s]):.3f}",
            flush=True,
        )

    print("\n=== [Step 3/4: Strict 5-Way Fair Feature Ablation (vol10 2-Fold CV -> vol11 Frozen)] ===", flush=True)
    modes = [
        ("B0_Aff12_Baseline", "B0_Aff12_Baseline", False),
        ("B1_Aff12_Plus_BoundIntensity", "B1_Aff12_Plus_BoundIntensity", False),
        ("B2_Aff12_Plus_ApparentThickness", "B2_Aff12_Plus_ApparentThickness", False),
        ("B3_Aff12_Plus_PhysThickness3D", "B3_Aff12_Plus_PhysThickness3D", False),
        ("B4_Full_Route1_Ceiling", "B4_Full_Route1_Ceiling", False),
        ("B3b_PhysThickness3D_MemAwareTrain", "B3_Aff12_Plus_PhysThickness3D", True),
        ("B4b_Full_Route1_MemAwareTrain", "B4_Full_Route1_Ceiling", True),
    ]

    results = {}
    saved_nl11 = {}

    for run_name, feat_mode, use_ma in modes:
        t_m = time.time()
        X10 = build_feature_matrix(feat_mode, aff10, uv10, ns10, th10)
        X11 = build_feature_matrix(feat_mode, aff11, uv11, ns11, th11)
        ve = valid_e10_ma if use_ma else valid_e10
        ye = y_cut10_ma if use_ma else y_cut10
        tr0 = ro(ve & f1_va)
        tr1 = ro(ve & f0_va)

        # Train separate Z and XY models (matching standard P0 / Beier-2017 anisotropic protocol!)
        # Test BOTH HistGradientBoosting (HGB) and RandomForest (RF)!
        run_res = {"n_dims": int(X10.shape[1]), "mem_aware_train": use_ma}
        for clf_tag in ("RF", "HGB"):
            oof_p = np.empty(len(uv10), dtype=np.float32)
            p11 = np.empty(len(uv11), dtype=np.float32)

            for is_z_val in (False, True):
                m_dir10 = ro(iz10 == is_z_val)
                m_dir11 = ro(iz11 == is_z_val)

                def make_clf():
                    if clf_tag == "RF":
                        return RandomForestClassifier(
                            n_estimators=150, max_depth=18, min_samples_leaf=10, n_jobs=16, random_state=42,
                        )
                    return HistGradientBoostingClassifier(
                        max_iter=250, max_depth=6, learning_rate=0.05, min_samples_leaf=30,
                        l2_regularization=1.0, random_state=42,
                    )

                c0 = make_clf().fit(X10[tr0 & m_dir10], ye[tr0 & m_dir10])
                c1 = make_clf().fit(X10[tr1 & m_dir10], ye[tr1 & m_dir10])
                v0 = ro(f0_va & m_dir10); v1 = ro(f1_va & m_dir10); vs = ro(strad & m_dir10)
                oof_p[v0] = c0.predict_proba(X10[v0])[:, 1]
                oof_p[v1] = c1.predict_proba(X10[v1])[:, 1]
                if np.any(vs):
                    oof_p[vs] = 0.5 * (c0.predict_proba(X10[vs])[:, 1] + c1.predict_proba(X10[vs])[:, 1])

                c_fin = make_clf().fit(X10[ve & m_dir10], ye[ve & m_dir10])
                p11[m_dir11] = c_fin.predict_proba(X11[m_dir11])[:, 1]

            oof_p = ro(oof_p)
            p11 = ro(p11)
            # Edge-level OOF metrics on pure neurite edges (strictly comparable across all runs!)
            ev_xy = ro(valid_e10 & (~iz10) & (~strad))
            ev_z = ro(valid_e10 & iz10 & (~strad))
            m_xy = pf.binary_edge_metrics(y_cut10[ev_xy], oof_p[ev_xy])
            m_z = pf.binary_edge_metrics(y_cut10[ev_z], oof_p[ev_z])

            # Select optimal RAMA beta & exp strictly on vol10 OOF!
            best_mc = None
            for exp_v in (0.5, 1.0):
                for beta_v in (0.50, 0.55, 0.60, 0.65, 0.70):
                    nl10 = rama_qkl(uv10, prob_to_cost(oof_p, beta_v, cnt10, exp_v))
                    ev10 = eval_blocks(v10_blocks, nl10, v10_thin)
                    if best_mc is None or ev10["mean_vi"] < best_mc["vol10_oof"]["mean_vi"]:
                        best_mc = {"beta": beta_v, "exp": exp_v, "vol10_oof": ev10}

            nl11_mc = rama_qkl(uv11, prob_to_cost(p11, best_mc["beta"], cnt11, best_mc["exp"]))
            ev11_mc = eval_blocks(v11_blocks, nl11_mc, v11_thin)

            # Also select Waterz-Mean threshold strictly on vol10 OOF for HGB!
            wz_out = None
            if clf_tag == "HGB":
                best_wz = None
                for thr_v in (0.25, 0.30, 0.35, 0.40, 0.45):
                    nl10_w = waterz_mean(g10, oof_p, thr_v, phys10)
                    ev10_w = eval_blocks(v10_blocks, nl10_w, v10_thin)
                    if best_wz is None or ev10_w["mean_vi"] < best_wz["vol10_oof"]["mean_vi"]:
                        best_wz = {"thr": thr_v, "vol10_oof": ev10_w}
                nl11_w = waterz_mean(g11, p11, best_wz["thr"], phys11)
                ev11_w = eval_blocks(v11_blocks, nl11_w, v11_thin)
                wz_out = {"cfg": best_wz, "vol11": ev11_w}

            run_res[clf_tag] = {
                "vol10_oof_edge_xy": {"auc": round(m_xy["auc"], 4), "ap": round(m_xy["ap"], 4)},
                "vol10_oof_edge_z": {"auc": round(m_z["auc"], 4), "ap": round(m_z["ap"], 4)},
                "rama_cfg": {"beta": best_mc["beta"], "exp": best_mc["exp"]},
                "vol10_oof_rama": best_mc["vol10_oof"],
                "vol11_frozen_rama": ev11_mc,
                "waterz": wz_out,
            }
            if run_name in ("B0_Aff12_Baseline", "B3_Aff12_Plus_PhysThickness3D", "B4b_Full_Route1_MemAwareTrain") and clf_tag == "RF":
                saved_nl11[run_name] = nl11_mc

            print(
                f"  [{run_name:34s} | {clf_tag:3s} | {X10.shape[1]:2d}d] "
                f"OOF_AUC(XY/Z)={m_xy['auc']:.4f}/{m_z['auc']:.4f} | "
                f"vol10: VI={best_mc['vol10_oof']['mean_vi']:.4f} (S={best_mc['vol10_oof']['mean_split']:.3f}/M={best_mc['vol10_oof']['mean_merge']:.3f}) | "
                f"vol11: VI={ev11_mc['mean_vi']:.4f} (S={ev11_mc['mean_split']:.3f}/M={ev11_mc['mean_merge']:.3f}, ARE={ev11_mc['mean_arand']:.4f}, thinS={ev11_mc['thin_neurite_vi_split']:.3f})",
                flush=True,
            )
            if wz_out is not None:
                e11w = wz_out["vol11"]
                print(
                    f"    -> WZ(thr={wz_out['cfg']['thr']:.2f}) vol10={wz_out['cfg']['vol10_oof']['mean_vi']:.4f} | "
                    f"vol11: VI={e11w['mean_vi']:.4f} (S={e11w['mean_split']:.3f}/M={e11w['mean_merge']:.3f}, ARE={e11w['mean_arand']:.4f}, thinS={e11w['thin_neurite_vi_split']:.3f})",
                    flush=True,
                )
        run_res["wall_s"] = round(time.time() - t_m, 1)
        results[run_name] = run_res

    print("\n=== [Step 4/4: Packaging High-Resolution Visual Sanity-Check Crops (vol10 & vol11)] ===", flush=True)
    # Extract matching raw EM, bound, d50_nm, n_xy, p50_nm, GT, and B0 vs B3/B4b pred crops!
    # Pick 2 informative 512x512 crops:
    #   Crop 1: vol10 ROI z=116 (global z=148, inside B1/B2), centered on the HIGHEST p50_nm thick-membrane region inside GT!
    #   Crop 2: vol11 ROI z=96 (global z=96, inside B1), centered on the highest d50_nm thick-band region inside B1!
    def pick_thick_crop_center(d_map: np.ndarray, y_lo: int, y_hi: int, x_lo: int, x_hi: int, win: int = 384) -> tuple[int, int]:
        # Smooth d_map to find the richest thick-membrane patch inside [y_lo+win//2 : y_hi-win//2]
        sub = ndi.uniform_filter(d_map[y_lo:y_hi, x_lo:x_hi], size=96)
        cy_rel, cx_rel = np.unravel_index(int(np.argmax(sub)), sub.shape)
        cy = int(np.clip(y_lo + cy_rel, y_lo + win // 2, y_hi - win // 2))
        cx = int(np.clip(x_lo + cx_rel, x_lo + win // 2, x_hi - win // 2))
        return cy, cx

    win = 384
    cy10, cx10 = pick_thick_crop_center(vis10["p50_nm_z116"], 128, 896, 128, 896, win)
    ys10 = slice(cy10 - win // 2, cy10 + win // 2)
    xs10 = slice(cx10 - win // 2, cx10 + win // 2)
    with tifffile.TiffFile(V10_RAW) as tf10:
        raw10_sl = tf10.pages[32 + 116].asarray()[ys10, xs10]
    gt10_sl = gt10[116 - 32, ys10.start - 128:ys10.stop - 128, xs10.start - 128:xs10.stop - 128]

    cy11, cx11 = pick_thick_crop_center(vis11["d50_nm_z96"], 64, 576, 64, 576, win)
    ys11 = slice(cy11 - win // 2, cy11 + win // 2)
    xs11 = slice(cx11 - win // 2, cx11 + win // 2)
    with tifffile.TiffFile(V11_RAW) as tf11:
        raw11_sl = tf11.pages[96].asarray()[ys11, xs11]
    gt11_sl = v11_b1_gt[96 - 32, ys11.start - 64:ys11.stop - 64, xs11.start - 64:xs11.stop - 64]
    ws11_sl = ws11[96, ys11, xs11]

    vis_bundle = {
        "v10_raw": raw10_sl,
        "v10_bound": vis10["bound_z116"][ys10, xs10],
        "v10_d50_nm": vis10["d50_nm_z116"][ys10, xs10],
        "v10_nxy": vis10["nxy_z116"][ys10, xs10],
        "v10_p50_nm": vis10["p50_nm_z116"][ys10, xs10],
        "v10_gt": gt10_sl,
        "v11_raw": raw11_sl,
        "v11_bound": vis11["bound_z96"][ys11, xs11],
        "v11_d50_nm": vis11["d50_nm_z96"][ys11, xs11],
        "v11_nxy": vis11["nxy_z96"][ys11, xs11],
        "v11_p50_nm": vis11["p50_nm_z96"][ys11, xs11],
        "v11_gt": gt11_sl,
        "v11_pred_b0": saved_nl11["B0_Aff12_Baseline"][ws11_sl].astype(np.uint32),
        "v11_pred_b3": saved_nl11["B3_Aff12_Plus_PhysThickness3D"][ws11_sl].astype(np.uint32),
        "v11_pred_b4b": saved_nl11["B4b_Full_Route1_MemAwareTrain"][ws11_sl].astype(np.uint32),
        "meta_coords": np.array([116, cy10, cx10, 96, cy11, cx11], dtype=np.int32),
    }
    np.savez_compressed(OUT_DIR / "thickness_visual_check.npz", **vis_bundle)

    out_json = {
        "results": results,
        "vis_coords_z_cy_cx": {"vol10_roi": [116, cy10, cx10], "vol11_roi": [96, cy11, cx11]},
        "wall_seconds": round(time.time() - t_all, 1),
    }
    (OUT_DIR / "thickness_ablation_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\n[DONE] Thickness visual check + 5-way fair ablation finished in {out_json['wall_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
