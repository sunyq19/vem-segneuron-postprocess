#!/usr/bin/env python3
"""Experiment 19a: Complete 3D Host-Enclosure Audit & Classic MergeInternalObjects Baseline
on vol10 (development) + FROZEN-PROTOCOL Readout on vol11 (development diagnostic only;
vol12/13/2/5/8 remain 100% SEALED & UNTOUCHED).

Strictly Locked Definitions (Identical Across vol10 and vol11 — ZERO tuning on vol11):
  1. BaseCC: Base-graph connected components of MC_RF12_RAMA (beta=0.65, w=cnt**0.5) on official RAG.
  2. Official Block Evaluation:
       - vol10: Official VOL10_BLOCKS (B1-B8) mean AND vol10 pooled GT>0.
       - vol11: Official VOL11_BLOCKS (B1-B8) mean (per-block GT IDs; never merged across blocks!).
  3. Exact Physical Anisotropic Surface Areas (40 x 8 x 8 nm):
       - Z-contact face: 8 x 8 = 64 nm^2;  XY-contact face: 40 x 8 = 320 nm^2.
       - ROI outer boundary area A(C, dOmega): exact scan of all 6 faces of the 3D watershed volume
         (z=0, Z-1 weighted by 64 nm^2; y=0, Y-1, x=0, X-1 weighted by 320 nm^2).
  4. Two Locked Topology Graph Modes:
       - Mode A (BaseCC_FullPartition): Every BaseCC segment is a node; external node `o` connects to
         every segment touching any of the 6 ROI faces.
       - Mode B (BaseCC_WithExplicitBG0): Predicted low-foreground membrane/background fragments
         (node_mean_bound < 0.20, NO GT used!) are separated into 3D connected background-0 nodes
         in G_Q (preserving escape paths through background channels & preventing BG0 from acting
         as hosts or being absorbed into foreground hosts — exact Google MergeInternalObjects semantics!).
       - Also directly tests what happens to VI if predicted BG0 fragments are actually output as label 0!
  5. Candidate Families (Pre-Locked BEFORE Reading vol11):
       - Strict_CutVertex (exact iterative Tarjan articulation-point / biconnected-component MergeInternalObjects:
         C cannot reach `o` in G_Q - H, verified via direct BFS assertion!).
       - Strict_SingleNeighbor (deg(C) == 1 in G_Q, i.e. rho == 1.0 single-piece island).
       - Rho_ge_095, Rho_090_095, Rho_080_090, Rho_ge_080_cum (both all & non-boundary A(C, dOmega) == 0).
  6. Strict Three-Way Separation for EVERY Family:
       - G_cap     = S(P_0) - S(P_all): provable optimistic upper bound on net VI gain.
       - G_ref     = VI(P_0) - VI(P_ref): merge only reliable GT same-host pairs (purity>=0.85, vox>=50).
       - G_classic = VI(P_0) - VI(P_all): actual deployment WITHOUT GT (reports dS, dM, wrong-host merges,
         worst single false merge, cross-membrane FP rate, unknown-GT merges, Control-C thin-neurite survival,
         and Leave-One-Host-Out stability!).
  7. Cross-Volume Topology Mirror: Exact Type-I / Type-II / Type-III + Top-15 split-object breakdown on BOTH vol10 & vol11.
  8. Multi-Host 3D Visual Audit Bundle (Raw EM + Predicted (C, H) + LOCAL GT IDENTITY!) exported across multiple hosts.

All reused NumPy arrays are ro()-protected for Python 3.14 + NumPy 2.2.6 safety.
"""
from __future__ import annotations

from collections import deque
import json
import resource
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import h5py
import numpy as np
import tifffile

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
import rama_py  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
V10_RAG = ROOT / "shared_rag"
V11_RAG = ROOT / "vol11_shared_rag"
P1_DIR = ROOT / "diag_part1_fair_baselines"
V10_H5 = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_official_segneuron_pad32_128_128/vol10_roi_official_segneuron_predictions.h5")
V11_H5 = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol11_B1-B8_official_segneuron_pad32_128_128/vol11_roi_official_segneuron_predictions.h5")
V11_RAW = Path("/mnt/sda/yaqi/40_gt/wk_dataset/raw/vol11.tif")
V11_GT_DIR = ROOT / "vol11_gt"
OUT_DIR = ROOT / "diag_host_enclosure_audit"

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

AREA_Z_NM2 = 64.0    # 8 nm x 8 nm
AREA_XY_NM2 = 320.0  # 40 nm x 8 nm
BG0_BOUND_THR = 0.20


def ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def rss_gb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def prob_to_cost(probs: np.ndarray, beta: float, weights: np.ndarray, exp: float) -> np.ndarray:
    p = ro(0.998 * np.clip(probs.astype(np.float64), 0.0, 1.0) + 0.001)
    c = ro(np.log((1.0 - p) / p) + np.log((1.0 - beta) / beta))
    w = ro((weights.astype(np.float64) / float(weights.max())) ** exp)
    return ro(c * w)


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


def build_cont(seg_sub: np.ndarray, gt_sub: np.ndarray):
    p_c, c_c = [], []
    for z in range(gt_sub.shape[0]):
        g = ro(gt_sub[z].ravel().copy())
        m = ro(g != 0)
        if not np.any(m):
            continue
        f = ro(seg_sub[z].ravel()[m].astype(np.uint64, copy=True))
        gv = ro(g[m].astype(np.uint64, copy=True))
        keys = (f << np.uint64(32)) | gv
        uk, uc = np.unique(keys, return_counts=True)
        p_c.append(uk); c_c.append(uc.astype(np.int64))
    ak = ro(np.concatenate(p_c)); ac = ro(np.concatenate(c_c))
    o = ro(np.argsort(ak, kind="mergesort"))
    ks = ro(ak[o]); cs = ro(ac[o])
    st = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
    uk = ro(ks[st]); uc = ro(np.add.reduceat(cs, st))
    return ro((uk >> np.uint64(32)).astype(np.uint32)), ro((uk & np.uint64(0xFFFFFFFF)).astype(np.uint32)), ro(uc)


def eval_cont(f: np.ndarray, g: np.ndarray, c: np.ndarray, nl: np.ndarray) -> dict[str, float]:
    pid = ro(nl[f].astype(np.uint64, copy=True))
    up, ip = np.unique(pid, return_inverse=True)
    ug, ig = np.unique(g, return_inverse=True)
    ip, ig = ro(ip), ro(ig)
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


def eval_blocks(blocks: dict, nl: np.ndarray) -> dict[str, float]:
    ms = [eval_cont(*blocks[b], nl) for b in blocks]
    return {k: float(np.mean([m[k] for m in ms])) for k in ("vi_total", "vi_split", "vi_merge")}


def apply_uf(n_seg: int, dense_s1: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
    parent = np.arange(n_seg, dtype=np.int32)
    def find(x: int) -> int:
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


def seg_gt_purity_from_cont(n_seg: int, dense_s1: np.ndarray, f: np.ndarray, g: np.ndarray, c: np.ndarray, min_vox: int = 50, min_pur: float = 0.85):
    s = ro(dense_s1[f].astype(np.uint64, copy=True))
    keys = ro((s << np.uint64(32)) | g.astype(np.uint64, copy=True))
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
    spure = ro((tot >= min_vox) & (spur >= min_pur) & (smaj > 0))
    return ro(smaj), spure, ro(tot), spur


def tarjan_strict_enclosure(n_nodes_g: int, root: int, adj: list[list[int]]) -> dict[int, int]:
    """Exact O(|V|+|E|) iterative Tarjan articulation-point decomposition rooted at external node `root`.
    Returns mapping {enclosed_node: outermost_enclosing_host} for EVERY node `v` separated from `root`
    by some non-root cut-vertex `H` (i.e., `v` cannot reach `root` in G - H, and `H` is the
    highest/outermost such cut-vertex on the path from `root` to `v` — exact MergeInternalObjects!).
    """
    disc = [-1] * n_nodes_g
    low = [0] * n_nodes_g
    parent = [-1] * n_nodes_g
    children: list[list[int]] = [[] for _ in range(n_nodes_g)]
    timer = 0

    # Iterative DFS from `root`
    disc[root] = low[root] = timer
    timer += 1
    stack: list[tuple[int, int]] = [(root, 0)]
    while stack:
        u, ei = stack[-1]
        nbrs = adj[u]
        if ei < len(nbrs):
            stack[-1] = (u, ei + 1)
            v = nbrs[ei]
            if disc[v] == -1:
                parent[v] = u
                children[u].append(v)
                disc[v] = low[v] = timer
                timer += 1
                stack.append((v, 0))
            elif v != parent[u]:
                if disc[v] < low[u]:
                    low[u] = disc[v]
        else:
            stack.pop()
            p = parent[u]
            if p != -1 and low[u] < low[p]:
                low[p] = low[u]

    # Top-down pass from `root` to assign each strictly enclosed subtree to its OUTERMOST cut-vertex host!
    enclosed_host: dict[int, int] = {}
    q = deque([(root, -1)])
    while q:
        u, cur_host = q.popleft()
        for ch in children[u]:
            if cur_host != -1:
                # Already inside an enclosing host `cur_host`
                enclosed_host[ch] = cur_host
                q.append((ch, cur_host))
            else:
                if u != root and low[ch] >= disc[u]:
                    # `u` is a cut-vertex separating `ch`'s entire DFS subtree from `root`!
                    enclosed_host[ch] = u
                    q.append((ch, u))
                else:
                    q.append((ch, -1))
    return enclosed_host


def verify_enclosure_bfs(n_nodes_g: int, root: int, adj: list[list[int]], enclosed_host: dict[int, int], sample_hosts: int = 20) -> None:
    """Direct BFS verification asserting C cannot reach root in G - H for sampled enclosing hosts."""
    by_host: dict[int, list[int]] = {}
    for c, h in enclosed_host.items():
        by_host.setdefault(h, []).append(c)
    hosts_sorted = sorted(by_host.keys(), key=lambda h: -len(by_host[h]))[:sample_hosts]
    for h in hosts_sorted:
        vis = bytearray(n_nodes_g)
        vis[root] = 1
        vis[h] = 1
        dq = deque([root])
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if not vis[v]:
                    vis[v] = 1
                    dq.append(v)
        for c in by_host[h]:
            assert vis[c] == 0, f"Tarjan BUG: enclosed node {c} reached root without host {h}!"


def scan_roi_boundary_areas(ws: np.ndarray, seg_of_ws: np.ndarray, n_seg: int) -> np.ndarray:
    """Exact physical boundary area A(C, dOmega) in nm^2 across all 6 faces of the 3D volume."""
    area_bnd = np.zeros(n_seg, dtype=np.float64)
    # Z faces (z=0, z=Z-1): each pixel has XY face area = 8x8 = 64 nm^2
    for z in (0, ws.shape[0] - 1):
        s = seg_of_ws[np.asarray(ws[z], dtype=np.int64).ravel()]
        area_bnd += np.bincount(s, minlength=n_seg) * AREA_Z_NM2
    # Y faces (y=0, y=Y-1) & X faces (x=0, x=X-1): each pixel has XZ/YZ face area = 40x8 = 320 nm^2
    for z in range(ws.shape[0]):
        sl = np.asarray(ws[z], dtype=np.int64)
        for edge_arr in (sl[0, :], sl[-1, :], sl[:, 0], sl[:, -1]):
            s = seg_of_ws[edge_arr]
            area_bnd += np.bincount(s, minlength=n_seg) * AREA_XY_NM2
    return ro(area_bnd)


def run_volume_audit(vol_name: str) -> tuple[dict, list[dict], dict]:
    t_vol = time.time()
    print(f"\n{'='*86}\n=== [19a: RUNNING LOCKED HOST-ENCLOSURE & MERGE-INTERNAL AUDIT ON {vol_name.upper()}] ===\n{'='*86}", flush=True)
    timings: dict[str, float] = {}

    t0 = time.time()
    if vol_name == "vol10":
        rag_dir = V10_RAG
        blocks_spec = VOL10_BLOCKS
        p_rf = ro(np.load(P1_DIR / "vol10_oof_probs.npz")["rf"])
        ns = np.load(V10_RAG / "node_stats.npz")
        node_vox = ro(ns["node_voxels"].astype(np.float64))
        node_bmean = ro(ns["node_mean_bound"].astype(np.float32))
    else:
        rag_dir = V11_RAG
        blocks_spec = VOL11_BLOCKS
        p_rf = ro(np.load(P1_DIR / "vol11_predicted_probs.npz")["rf"])
        ns = np.load(V11_RAG / "node_stats.npz")
        node_vox = ro(ns["node_area"].astype(np.float64))
        node_bmean = ro(ns["node_b_mean"].astype(np.float32))

    ws = np.load(rag_dir / "watershed.npy", mmap_mode="r")
    uv = ro(np.load(rag_dir / "uv_ids.npy"))
    iz = ro(np.load(rag_dir / "is_z_edge.npy").astype(bool))
    sl = ro(np.load(rag_dir / "slice_of_node.npy").astype(np.int32))
    aff_f = ro(np.load(rag_dir / "aff_feats.npy"))
    cnt = ro(aff_f[:, 11].astype(np.float64))
    n_nodes = len(sl)

    # 1. Locked BaseCC Stage-1 (exact same RF12 RAMA+QKL -> base-graph connected components!)
    c_rf = prob_to_cost(p_rf, 0.65, cnt, 0.5)
    nl_raw = rama_qkl(uv, c_rf)
    same_s1 = ro(nl_raw[uv[:, 0]] == nl_raw[uv[:, 1]])
    g_s1 = bic.graph.UndirectedGraph.from_edges(n_nodes, uv[same_s1])
    cc_s1 = ro(np.asarray(bic.graph.connected_components(g_s1), dtype=np.uint64))
    _, dense_s1 = np.unique(cc_s1, return_inverse=True)
    dense_s1 = ro(dense_s1.astype(np.int32))
    n_seg = int(dense_s1.max()) + 1
    nl_base = ro(dense_s1.astype(np.uint64))
    timings["stage1_basecc_s"] = float(time.time() - t0)

    # 2. Load Official Block Contingencies & Per-Block GT Support (NO cross-block ID mixing on vol11!)
    t0 = time.time()
    blocks_cont: dict[str, tuple] = {}
    blocks_gt_crops: dict[str, np.ndarray] = {}
    if vol_name == "vol10":
        gt10 = np.load(V10_RAG / "gt_roi.npy", mmap_mode="r")
        ws10_gt = ws[32:364, 128:1634, 128:1594]
        for b, (z0, z1), (y0, y1), (x0, x1) in blocks_spec:
            gc = np.asarray(gt10[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128], dtype=np.uint32)
            blocks_cont[b] = build_cont(ws10_gt[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128], gc)
            blocks_gt_crops[b] = gc
        cv10 = np.load(V10_RAG / "contingencies.npz")
        pooled_cont = (ro(cv10["ful_f"]), ro(cv10["ful_g"]), ro(cv10["ful_c"]))
    else:
        for b, (z0, z1), (y0, y1), (x0, x1) in blocks_spec:
            gc = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint32)
            with tifffile.TiffFile(V11_GT_DIR / f"vol11_{b}_1120.tif") as tf:
                for i, gz in enumerate(range(z0, z1)):
                    gc[i] = tf.pages[gz].asarray()[y0:y1, x0:x1]
            blocks_cont[b] = build_cont(ws[z0:z1, y0:y1, x0:x1], gc)
            blocks_gt_crops[b] = gc
        pooled_cont = None
    timings["load_gt_blocks_s"] = float(time.time() - t0)

    base_b = eval_blocks(blocks_cont, nl_base)
    base_p = eval_cont(*pooled_cont, nl_base) if pooled_cont is not None else None
    print(f"  [{vol_name}] BaseCC (n_seg={n_seg:,}): B1-B8={base_b['vi_total']:.4f}[S={base_b['vi_split']:.4f}, M={base_b['vi_merge']:.4f}]"
          + (f" | Pooled={base_p['vi_total']:.4f}[S={base_p['vi_split']:.4f}, M={base_p['vi_merge']:.4f}]" if base_p else ""), flush=True)

    # 3. Direct Quantitative Answer to User's Question: What happens if predicted BG0 (mean_bound < 0.20) is output as label 0?
    is_bg0_node = ro(node_bmean < BG0_BOUND_THR)
    nl_with_zero = nl_base.copy()
    nl_with_zero[is_bg0_node] = np.uint64(n_seg + 999999)  # single pooled label "0"
    nl_with_zero = ro(nl_with_zero)
    bg0_eval = eval_blocks(blocks_cont, nl_with_zero)
    # Count what fraction of GT>0 voxels got mapped to BG0!
    gt_vox_total = sum(float(bc[2].sum()) for bc in blocks_cont.values())
    gt_vox_in_bg0 = sum(float(bc[2][is_bg0_node[bc[0]]].sum()) for bc in blocks_cont.values())
    print(f"  [{vol_name}] Explicit Output-0 Test (mean_bound<{BG0_BOUND_THR}): bg0_nodes={int(is_bg0_node.sum()):,}/{n_nodes:,} "
          f"({100*is_bg0_node.mean():.2f}%), GT>0 vox hit={100*gt_vox_in_bg0/gt_vox_total:.3f}% | "
          f"B1-B8 VI={bg0_eval['vi_total']:.4f} (dS={bg0_eval['vi_split']-base_b['vi_split']:+.4f}, dM={bg0_eval['vi_merge']-base_b['vi_merge']:+.4f})", flush=True)

    # 4. Per-Block Reliable GT Anchor Support & Control-C Thin-Neurite Identification (100% consistent across vol10 & vol11!)
    seg_b_maj: dict[str, np.ndarray] = {}
    seg_b_pure: dict[str, np.ndarray] = {}
    seg_b_vox: dict[str, np.ndarray] = {}
    seg_b_pur: dict[str, np.ndarray] = {}
    thin_blocks_cont: dict[str, tuple] = {}
    top_obj_records = []

    for b, (bf, bg, bc) in blocks_cont.items():
        sm, sp, sv, spr = seg_gt_purity_from_cont(n_seg, dense_s1, bf, bg, bc)
        seg_b_maj[b], seg_b_pure[b], seg_b_vox[b], seg_b_pur[b] = sm, sp, sv, spr

        # Compute per-GT median 2D slice area & BaseCC split contribution inside this block
        gc = blocks_gt_crops[b]
        sl_a: dict[int, list[int]] = {}
        for z in range(0, gc.shape[0], 2):
            vs_z, cs_z = np.unique(gc[z], return_counts=True)
            for v, c in zip(vs_z, cs_z):
                if v != 0:
                    sl_a.setdefault(int(v), []).append(int(c))
        thin_ids = {gid for gid, arr in sl_a.items() if len(arr) >= 5 and float(np.median(arr)) <= 150.0}
        m_thin = ro(np.array([int(g) in thin_ids for g in bg], dtype=bool))
        if np.any(m_thin):
            thin_blocks_cont[b] = (ro(bf[m_thin]), ro(bg[m_thin]), ro(bc[m_thin]))

        # Per-GT split contribution inside block `b`
        sf = ro(dense_s1[bf].astype(np.uint64, copy=True))
        ksg = ro((sf << np.uint64(32)) | bg.astype(np.uint64, copy=True))
        osg = ro(np.argsort(ksg, kind="mergesort"))
        kss, css = ro(ksg[osg]), ro(bc[osg])
        stsg = ro(np.r_[0, np.flatnonzero(kss[1:] != kss[:-1]) + 1])
        uksg = ro(kss[stsg]); pij = ro(np.add.reduceat(css, stsg).astype(np.float64))
        ugsg = ro((uksg & np.uint64(0xFFFFFFFF)).astype(np.int64))
        ugu, invg = np.unique(ugsg, return_inverse=True)
        invg = ro(invg)
        Nb = float(pij.sum())
        ag = ro(np.bincount(invg, weights=pij, minlength=len(ugu)))
        sterm = ro((pij / Nb) * np.log2(ag[invg] / pij))
        gsplit = ro(np.bincount(invg, weights=sterm, minlength=len(ugu)))
        gnf = ro(np.bincount(invg, minlength=len(ugu)))
        for gi in np.argsort(-gsplit)[:5]:
            gid = int(ugu[gi])
            top_obj_records.append({
                "block": b, "gt": gid, "vox": float(ag[gi]), "vox_frac": float(ag[gi] / Nb),
                "med_area_px": float(np.median(sl_a.get(gid, [0]))),
                "n_frags": int(gnf[gi]), "block_split_bits": float(gsplit[gi]),
                "block_split_share": float(gsplit[gi] / max(float(gsplit.sum()), 1e-9)),
            })

    top_obj_records.sort(key=lambda d: -d["block_split_bits"])
    print(f"\n  --- [{vol_name}] Top-10 Per-Block Split Contributors (Locked Anatomy Readout) ---", flush=True)
    for rk, rec in enumerate(top_obj_records[:10]):
        print(f"    #{rk+1:2d}: {rec['block']} gt={rec['gt']:5d} vox={rec['vox']/1e6:6.2f}M ({100*rec['vox_frac']:4.1f}%) "
              f"medA={rec['med_area_px']:8.0f}px frags={rec['n_frags']:4d} "
              f"split={rec['block_split_bits']:.4f} ({100*rec['block_split_share']:4.1f}% of block split)", flush=True)

    # Helper to classify pair relation R(c, h) strictly from reliable per-block GT anchors:
    #   +1: at least one block has pure support for both AND all supporting blocks agree same GT
    #    0: at least one block has pure support for both AND disagrees (different GT)
    #   -1: no block has reliable pure support for both (unknown / impure / outside GT)
    def pair_rel_array(ca: np.ndarray, hb: np.ndarray) -> np.ndarray:
        n = len(ca)
        has_same = np.zeros(n, dtype=bool)
        has_diff = np.zeros(n, dtype=bool)
        for b in blocks_cont:
            sp = seg_b_pure[b]; sm = seg_b_maj[b]
            both_p = sp[ca] & sp[hb]
            if not np.any(both_p):
                continue
            eq = (sm[ca] == sm[hb])
            has_same |= (both_p & eq)
            has_diff |= (both_p & (~eq))
        rel = np.full(n, -1, dtype=np.int8)
        rel[has_same & (~has_diff)] = 1
        rel[has_diff] = 0
        return ro(rel)

    # 5. Build Full 3D Quotient Graph + Exact Physical Surface Areas + Mirror 18a Type-I/II/III Breakdown!
    t0 = time.time()
    su = ro(dense_s1[uv[:, 0]].astype(np.int64))
    sv = ro(dense_s1[uv[:, 1]].astype(np.int64))
    cross = ro(su != sv)
    pa_e = ro(np.minimum(su[cross], sv[cross]))
    pb_e = ro(np.maximum(su[cross], sv[cross]))
    iz_e = ro(iz[cross])
    ar_e = ro(cnt[cross])
    co_e = ro(c_rf[cross])

    pk_e = ro(pa_e * np.int64(n_seg) + pb_e)
    ord_e = ro(np.argsort(pk_e, kind="mergesort"))
    ks_e = ro(pk_e[ord_e])
    st_e = ro(np.r_[0, np.flatnonzero(ks_e[1:] != ks_e[:-1]) + 1])
    uk_e = ro(ks_e[st_e])
    qa = ro((uk_e // np.int64(n_seg)).astype(np.int32))
    qb = ro((uk_e % np.int64(n_seg)).astype(np.int32))

    iz_o, ar_o, co_o = ro(iz_e[ord_e]), ro(ar_e[ord_e]), ro(co_e[ord_e])
    z_px_q = ro(np.add.reduceat(np.where(iz_o, ar_o, 0.0), st_e))
    xy_px_q = ro(np.add.reduceat(np.where(~iz_o, ar_o, 0.0), st_e))
    phys_area_q = ro(z_px_q * AREA_Z_NM2 + xy_px_q * AREA_XY_NM2)  # exact nm^2!
    c_tot_q = ro(np.add.reduceat(co_o, st_e))
    timings["build_quotient_graph_s"] = float(time.time() - t0)

    # Mirror 18a Type-I / Type-II / Type-III on BOTH vol10 & vol11!
    seg_zmin = np.full(n_seg, 9999, dtype=np.int32); seg_zmax = np.full(n_seg, -1, dtype=np.int32)
    np.minimum.at(seg_zmin, dense_s1, sl); np.maximum.at(seg_zmax, dense_s1, sl)
    seg_zmin, seg_zmax = ro(seg_zmin), ro(seg_zmax)
    seg_vox_tot = ro(np.bincount(dense_s1, weights=node_vox, minlength=n_seg))
    seg_bmean = ro(np.bincount(dense_s1, weights=node_vox * node_bmean.astype(np.float64), minlength=n_seg) / np.maximum(seg_vox_tot, 1.0))

    q_rel = pair_rel_array(qa, qb)
    q_pos = ro(q_rel == 1)
    z_ov = ro(np.maximum(0, np.minimum(seg_zmax[qa], seg_zmax[qb]) - np.maximum(seg_zmin[qa], seg_zmin[qb]) + 1))
    has_z = ro(z_px_q > 0)
    is_t1 = ro(has_z & (z_ov <= 1) & (xy_px_q <= 0.25 * z_px_q))
    is_t2 = ro(has_z & (~is_t1))
    is_t3 = ro((~has_z) & (xy_px_q > 0))

    topo_mirror = {}
    print(f"\n  --- [{vol_name}] Cross-Volume 1-Hop Topology Mirror (Exact Same Locked 18a Rules!) ---", flush=True)
    for tname, tm in [
        ("all_1hop_Z_and_XY", q_pos),
        ("all_1hop_Z", ro(q_pos & has_z)),
        ("type1_pure_Z_endpoint", ro(q_pos & is_t1)),
        ("type2_Z_with_lateral_XY", ro(q_pos & is_t2)),
        ("type3_XY_only", ro(q_pos & is_t3)),
    ]:
        nl_t = apply_uf(n_seg, dense_s1, qa[tm], qb[tm])
        rb_t = eval_blocks(blocks_cont, nl_t)
        g_t = base_b["vi_total"] - rb_t["vi_total"]
        topo_mirror[tname] = {"n_pairs": int(tm.sum()), "b1_b8_vi": rb_t["vi_total"], "b1_b8_gain": g_t}
        print(f"    [{tname:28s}] pairs={int(tm.sum()):5,d} | B1-B8 VI={rb_t['vi_total']:.4f} (G={g_t:+.4f})", flush=True)
    # Conditional gain G(I | II)
    topo_mirror["G_I_given_II"] = float(topo_mirror["all_1hop_Z"]["b1_b8_gain"] - topo_mirror["type2_Z_with_lateral_XY"]["b1_b8_gain"])
    print(f"    Conditional G(I | II) = {topo_mirror['G_I_given_II']:+.4f}", flush=True)

    # 6. Scan exact 6-face ROI boundary areas A(C, dOmega)
    t0 = time.time()
    bnd_area_seg = scan_roi_boundary_areas(ws, dense_s1, n_seg)
    timings["scan_6faces_s"] = float(time.time() - t0)

    # Build Mode A (FullPartition) AND Mode B (WithExplicitBG0) graph topologies!
    # For Mode B: build a refined topology partition where BG0 watershed nodes (mean_bound < 0.20) are separated
    # into their own 3D connected components, NEVER absorbed into foreground hosts and NEVER acting as hosts!
    def evaluate_topology_mode(mode_name: str, use_explicit_bg0: bool) -> tuple[dict, dict]:
        t_m = time.time()
        if not use_explicit_bg0:
            n_v = n_seg
            root = n_v
            adj: list[list[int]] = [[] for _ in range(n_v + 1)]
            for a_i, b_i in zip(qa, qb):
                ai, bi = int(a_i), int(b_i)
                adj[ai].append(bi); adj[bi].append(ai)
            for s_i in range(n_seg):
                if bnd_area_seg[s_i] > 0.0:
                    adj[root].append(s_i); adj[s_i].append(root)

            # Exact Tarjan Cut-Vertex (MergeInternalObjects!)
            t_tar = time.time()
            enc_map = tarjan_strict_enclosure(n_v + 1, root, adj)
            verify_enclosure_bfs(n_v + 1, root, adj, enc_map, sample_hosts=25)
            tarjan_s = float(time.time() - t_tar)

            strict_c = np.array(sorted(enc_map.keys()), dtype=np.int32)
            strict_h = np.array([enc_map[int(c)] for c in strict_c], dtype=np.int32)
            deg_g = np.array([len(adj[i]) for i in range(n_seg)], dtype=np.int32)

            # Physical contact concentration rho(C -> H*) using EXACT nm^2 areas!
            tot_phys = bnd_area_seg.copy()
            np.add.at(tot_phys, qa, phys_area_q)
            np.add.at(tot_phys, qb, phys_area_q)
            best_h = np.full(n_seg, -1, dtype=np.int32)
            best_a = np.zeros(n_seg, dtype=np.float64)
            for ai, bi, ar in zip(qa, qb, phys_area_q):
                a_i, b_i, af = int(ai), int(bi), float(ar)
                if af > best_a[a_i]: best_a[a_i] = af; best_h[a_i] = b_i
                if af > best_a[b_i]: best_a[b_i] = af; best_h[b_i] = a_i
            rho_arr = ro(best_a / np.maximum(tot_phys, 1e-9))
            touches_bnd = ro(bnd_area_seg > 0.0)
            valid_c_mask = ro(best_h >= 0)
        else:
            # Mode B: Separate predicted BG0 watershed nodes (node_bmean < 0.20) into their own 3D CC nodes in G_Q!
            # Foreground nodes keep their exact BaseCC segment IDs (0..n_seg-1), except any BG0 pixels inside them are peeled off into BG0 CCs!
            fg_m = ro(~is_bg0_node)
            # Build 3D CC of BG0 nodes only
            bg_e = ro(is_bg0_node[uv[:, 0]] & is_bg0_node[uv[:, 1]])
            g_bg = bic.graph.UndirectedGraph.from_edges(n_nodes, uv[bg_e])
            cc_bg = ro(np.asarray(bic.graph.connected_components(g_bg), dtype=np.uint64))
            bg_nodes_idx = np.flatnonzero(is_bg0_node)
            _, bg_dense = np.unique(cc_bg[bg_nodes_idx], return_inverse=True)
            n_bg_cc = int(bg_dense.max()) + 1 if len(bg_nodes_idx) > 0 else 0
            topo_id_of_ws = dense_s1.copy()
            topo_id_of_ws[bg_nodes_idx] = n_seg + bg_dense.astype(np.int32)
            topo_id_of_ws = ro(topo_id_of_ws)
            n_v = n_seg + n_bg_cc
            root = n_v

            tu = ro(topo_id_of_ws[uv[:, 0]].astype(np.int64))
            tv = ro(topo_id_of_ws[uv[:, 1]].astype(np.int64))
            tc = ro(tu != tv)
            tpa = ro(np.minimum(tu[tc], tv[tc])); tpb = ro(np.maximum(tu[tc], tv[tc]))
            tiz = ro(iz[tc]); tar = ro(cnt[tc])
            tpk = ro(tpa * np.int64(n_v) + tpb)
            tord = ro(np.argsort(tpk, kind="mergesort"))
            tks = ro(tpk[tord]); tst = ro(np.r_[0, np.flatnonzero(tks[1:] != tks[:-1]) + 1])
            tuk = ro(tks[tst])
            tqa = ro((tuk // np.int64(n_v)).astype(np.int32))
            tqb = ro((tuk % np.int64(n_v)).astype(np.int32))
            tiz_o, tar_o = ro(tiz[tord]), ro(tar[tord])
            tphys = ro(np.add.reduceat(np.where(tiz_o, tar_o * AREA_Z_NM2, tar_o * AREA_XY_NM2), tst))
            tbnd = scan_roi_boundary_areas(ws, topo_id_of_ws, n_v)

            adj = [[] for _ in range(n_v + 1)]
            for a_i, b_i in zip(tqa, tqb):
                ai, bi = int(a_i), int(b_i)
                adj[ai].append(bi); adj[bi].append(ai)
            for v_i in range(n_v):
                if tbnd[v_i] > 0.0:
                    adj[root].append(v_i); adj[v_i].append(root)

            t_tar = time.time()
            enc_map = tarjan_strict_enclosure(n_v + 1, root, adj)
            verify_enclosure_bfs(n_v + 1, root, adj, enc_map, sample_hosts=25)
            tarjan_s = float(time.time() - t_tar)

            # Keep only foreground candidates (c < n_seg) with foreground hosts (h < n_seg)!
            fg_pairs = [(c, h) for c, h in enc_map.items() if c < n_seg and h < n_seg]
            strict_c = np.array([p[0] for p in fg_pairs], dtype=np.int32)
            strict_h = np.array([p[1] for p in fg_pairs], dtype=np.int32)
            deg_g = np.array([len(adj[i]) for i in range(n_seg)], dtype=np.int32)

            # Physical rho(C -> H*) for foreground C (< n_seg) where denominator INCLUDES BG0 neighbors & boundary!
            tot_phys = tbnd[:n_seg].copy()
            best_h = np.full(n_seg, -1, dtype=np.int32)
            best_a = np.zeros(n_seg, dtype=np.float64)
            for ai, bi, ar in zip(tqa, tqb, tphys):
                a_i, b_i, af = int(ai), int(bi), float(ar)
                if a_i < n_seg:
                    tot_phys[a_i] += af
                    if b_i < n_seg and af > best_a[a_i]:
                        best_a[a_i] = af; best_h[a_i] = b_i
                if b_i < n_seg:
                    tot_phys[b_i] += af
                    if a_i < n_seg and af > best_a[b_i]:
                        best_a[b_i] = af; best_h[b_i] = a_i
            rho_arr = ro(best_a / np.maximum(tot_phys, 1e-9))
            touches_bnd = ro(tbnd[:n_seg] > 0.0)
            valid_c_mask = ro((best_h >= 0) & (seg_bmean >= BG0_BOUND_THR))

        # Pre-locked candidate families!
        all_c = np.arange(n_seg, dtype=np.int32)
        families: list[tuple[str, np.ndarray, np.ndarray]] = [
            ("Strict_CutVertex_MIO", strict_c, strict_h),
            ("Strict_SingleNeighbor", strict_c[deg_g[strict_c] == 1] if len(strict_c) else strict_c,
             strict_h[deg_g[strict_c] == 1] if len(strict_c) else strict_h),
            ("Rho_ge_095_all", all_c[valid_c_mask & (rho_arr >= 0.95)], best_h[valid_c_mask & (rho_arr >= 0.95)]),
            ("Rho_ge_095_nobnd", all_c[valid_c_mask & (~touches_bnd) & (rho_arr >= 0.95)], best_h[valid_c_mask & (~touches_bnd) & (rho_arr >= 0.95)]),
            ("Rho_090_095_all", all_c[valid_c_mask & (rho_arr >= 0.90) & (rho_arr < 0.95)], best_h[valid_c_mask & (rho_arr >= 0.90) & (rho_arr < 0.95)]),
            ("Rho_080_090_all", all_c[valid_c_mask & (rho_arr >= 0.80) & (rho_arr < 0.90)], best_h[valid_c_mask & (rho_arr >= 0.80) & (rho_arr < 0.90)]),
            ("Rho_ge_080_cum_all", all_c[valid_c_mask & (rho_arr >= 0.80)], best_h[valid_c_mask & (rho_arr >= 0.80)]),
            ("Rho_ge_080_cum_nobnd", all_c[valid_c_mask & (~touches_bnd) & (rho_arr >= 0.80)], best_h[valid_c_mask & (~touches_bnd) & (rho_arr >= 0.80)]),
            ("Union_MIO_or_Rho080", np.concatenate([strict_c, all_c[valid_c_mask & (rho_arr >= 0.80)]]),
             np.concatenate([strict_h, best_h[valid_c_mask & (rho_arr >= 0.80)]])),
        ]

        # Base Control-C thin-neurite metrics
        base_thin = eval_blocks(thin_blocks_cont, nl_base) if thin_blocks_cont else None

        print(f"\n  --- [{vol_name} | {mode_name}] Tarjan={tarjan_s:.3f}s | Strict_MIO={len(strict_c):,} cands ---", flush=True)
        print(f"    {'Family':22s} | {'Cands':>6s} {'Hosts':>5s} {'Same':>5s} {'Diff':>5s} {'Unk':>5s} | "
              f"{'G_cap':>7s} {'G_ref':>7s} {'G_cls':>7s} {'dM_cls':>7s} | {'Thin_dM':>7s} | {'WorstFP_vox':>11s}", flush=True)

        fam_out = {}
        for fname, fc, fh in families:
            # Deduplicate (c, h)
            if len(fc) > 0:
                fk = fc.astype(np.int64) * np.int64(n_seg) + fh.astype(np.int64)
                _, uidx = np.unique(fk, return_index=True)
                fc, fh = ro(fc[uidx]), ro(fh[uidx])
            rel = pair_rel_array(fc, fh) if len(fc) > 0 else np.zeros(0, dtype=np.int8)
            n_same = int(np.sum(rel == 1)); n_diff = int(np.sum(rel == 0)); n_unk = int(np.sum(rel == -1))
            n_hosts = int(len(np.unique(fh))) if len(fh) > 0 else 0

            # 1) Unconditional contraction P_all -> gives BOTH G_cap = S(P_0) - S(P_all) AND G_classic = VI(P_0) - VI(P_all)!
            nl_all = apply_uf(n_seg, dense_s1, fc, fh) if len(fc) > 0 else nl_base
            r_all_b = eval_blocks(blocks_cont, nl_all)
            g_cap_b = float(base_b["vi_split"] - r_all_b["vi_split"])
            g_cls_b = float(base_b["vi_total"] - r_all_b["vi_total"])
            dM_cls_b = float(r_all_b["vi_merge"] - base_b["vi_merge"])
            dS_cls_b = float(r_all_b["vi_split"] - base_b["vi_split"])
            assert dS_cls_b <= 1e-9 and dM_cls_b >= -1e-9

            # 2) Reference reliable same-host contraction P_ref -> G_ref!
            m_same = (rel == 1)
            nl_ref = apply_uf(n_seg, dense_s1, fc[m_same], fh[m_same]) if np.any(m_same) else nl_base
            r_ref_b = eval_blocks(blocks_cont, nl_ref)
            g_ref_b = float(base_b["vi_total"] - r_ref_b["vi_total"])
            dM_ref_b = float(r_ref_b["vi_merge"] - base_b["vi_merge"])

            # Pooled (vol10 only)
            if pooled_cont is not None:
                r_all_p = eval_cont(*pooled_cont, nl_all)
                r_ref_p = eval_cont(*pooled_cont, nl_ref)
                pooled_stats = {
                    "G_cap": float(base_p["vi_split"] - r_all_p["vi_split"]),
                    "G_ref": float(base_p["vi_total"] - r_ref_p["vi_total"]),
                    "G_classic": float(base_p["vi_total"] - r_all_p["vi_total"]),
                    "dM_classic": float(r_all_p["vi_merge"] - base_p["vi_merge"]),
                }
            else:
                pooled_stats = None

            # Control-C thin-neurite survival under classic merge
            thin_dM = float(eval_blocks(thin_blocks_cont, nl_all)["vi_merge"] - base_thin["vi_merge"]) if base_thin else 0.0
            thin_dVI = float(eval_blocks(thin_blocks_cont, nl_all)["vi_total"] - base_thin["vi_total"]) if base_thin else 0.0

            # Single worst false merge (largest min(vox_C, vox_H) among diff-host pairs) + its exact single-merge dM!
            worst_fp = {"vox_min": 0, "c": -1, "h": -1, "single_dM": 0.0, "rho": 0.0}
            if n_diff > 0:
                di = np.flatnonzero(rel == 0)
                vmin = np.minimum(seg_vox_tot[fc[di]], seg_vox_tot[fh[di]])
                wi = int(di[int(np.argmax(vmin))])
                wc, wh = int(fc[wi]), int(fh[wi])
                nl_one = apply_uf(n_seg, dense_s1, np.array([wc], dtype=np.int32), np.array([wh], dtype=np.int32))
                one_dM = float(eval_blocks(blocks_cont, nl_one)["vi_merge"] - base_b["vi_merge"])
                worst_fp = {"vox_min": int(round(float(min(seg_vox_tot[wc], seg_vox_tot[wh])))), "c": wc, "h": wh,
                            "single_dM": one_dM, "rho": float(rho_arr[wc])}

            # Leave-One-Host-Out (LOHO) on key families: drop top-1 host & top-3 hosts by absorbed candidate count/vox!
            loho = {}
            if fname in ("Strict_CutVertex_MIO", "Rho_ge_095_all", "Rho_ge_080_cum_all", "Union_MIO_or_Rho080") and len(fc) > 0:
                u_h, inv_h = np.unique(fh, return_inverse=True)
                h_vox = np.bincount(inv_h, weights=seg_vox_tot[fc])
                ord_h = u_h[np.argsort(-h_vox)]
                for k_drop in (1, 3):
                    drop_set = set(int(x) for x in ord_h[:k_drop])
                    keep_m = np.array([int(x) not in drop_set for x in fh], dtype=bool)
                    nl_l_all = apply_uf(n_seg, dense_s1, fc[keep_m], fh[keep_m]) if np.any(keep_m) else nl_base
                    nl_l_ref = apply_uf(n_seg, dense_s1, fc[keep_m & m_same], fh[keep_m & m_same]) if np.any(keep_m & m_same) else nl_base
                    rl_all = eval_blocks(blocks_cont, nl_l_all)
                    rl_ref = eval_blocks(blocks_cont, nl_l_ref)
                    loho[f"drop_top{k_drop}_hosts"] = {
                        "dropped_hosts": [int(x) for x in ord_h[:k_drop]],
                        "G_cap": float(base_b["vi_split"] - rl_all["vi_split"]),
                        "G_ref": float(base_b["vi_total"] - rl_ref["vi_total"]),
                        "G_classic": float(base_b["vi_total"] - rl_all["vi_total"]),
                        "dM_classic": float(rl_all["vi_merge"] - base_b["vi_merge"]),
                    }

            print(f"    {fname:22s} | {len(fc):6,d} {n_hosts:5,d} {n_same:5,d} {n_diff:5,d} {n_unk:5,d} | "
                  f"{g_cap_b:+7.4f} {g_ref_b:+7.4f} {g_cls_b:+7.4f} {dM_cls_b:+7.4f} | {thin_dM:+7.4f} | {worst_fp['vox_min']:11,d}", flush=True)
            fam_out[fname] = {
                "n_cands": int(len(fc)), "n_hosts": n_hosts, "n_same": n_same, "n_diff": n_diff, "n_unk": n_unk,
                "fp_rate_labeled": float(n_diff / max(n_same + n_diff, 1)),
                "b1_b8": {"G_cap": g_cap_b, "G_ref": g_ref_b, "dM_ref": dM_ref_b, "G_classic": g_cls_b,
                          "dS_classic": dS_cls_b, "dM_classic": dM_cls_b, "vi_classic": r_all_b["vi_total"], "vi_ref": r_ref_b["vi_total"]},
                "pooled": pooled_stats,
                "control_c_thin": {"dM": thin_dM, "dVI": thin_dVI},
                "worst_false_merge": worst_fp,
                "loho": loho,
            }

        aux = {"strict_c": strict_c, "strict_h": strict_h, "rho_arr": rho_arr, "best_h": best_h,
               "touches_bnd": touches_bnd, "deg_g": deg_g, "tarjan_s": tarjan_s, "mode_wall_s": float(time.time() - t_m)}
        return {"tarjan_s": tarjan_s, "families": fam_out}, aux

    modeA_res, auxA = evaluate_topology_mode("ModeA_FullPartition", use_explicit_bg0=False)
    modeB_res, auxB = evaluate_topology_mode("ModeB_ExplicitBG0", use_explicit_bg0=True)

    # Print LOHO highlights for ModeA & ModeB
    for mlabel, mres in [("ModeA_FullPartition", modeA_res), ("ModeB_ExplicitBG0", modeB_res)]:
        print(f"\n  --- [{vol_name} | {mlabel}] Leave-One-Host-Out (LOHO) Stability ---", flush=True)
        for fk in ("Strict_CutVertex_MIO", "Rho_ge_095_all", "Rho_ge_080_cum_all"):
            lh = mres["families"][fk]["loho"]
            if not lh: continue
            d1 = lh["drop_top1_hosts"]; d3 = lh["drop_top3_hosts"]
            print(f"    {fk:20s}: Full(Gcap={mres['families'][fk]['b1_b8']['G_cap']:+.4f}, Gref={mres['families'][fk]['b1_b8']['G_ref']:+.4f}, Gcls={mres['families'][fk]['b1_b8']['G_classic']:+.4f}) "
                  f"-> DropTop1(Gcap={d1['G_cap']:+.4f}, Gref={d1['G_ref']:+.4f}, Gcls={d1['G_classic']:+.4f}) "
                  f"-> DropTop3(Gcap={d3['G_cap']:+.4f}, Gref={d3['G_ref']:+.4f}, Gcls={d3['G_classic']:+.4f})", flush=True)

    # 7. Export Multi-Host 3D Visual Audit Cases WITH Local GT Identity (capped <= 3 cases per host!)
    # Use ModeA_FullPartition strict_set + rho>=0.80 open set so we inspect BOTH strict closures AND high-rho open cases + hard negatives!
    strict_set = set(int(c) for c in auxA["strict_c"])
    strict_host_map = {int(c): int(h) for c, h in zip(auxA["strict_c"], auxA["strict_h"])}
    rho_A = auxA["rho_arr"]; bh_A = auxA["best_h"]; tb_A = auxA["touches_bnd"]; deg_A = auxA["deg_g"]

    # Build candidate pool: all strict cut-vertex OR rho >= 0.80
    cand_ids = np.array(sorted(strict_set | set(int(i) for i in np.flatnonzero((bh_A >= 0) & (rho_A >= 0.80)))), dtype=np.int32)
    cand_hosts = np.array([strict_host_map[int(c)] if int(c) in strict_set else int(bh_A[int(c)]) for c in cand_ids], dtype=np.int32)
    cand_rel = pair_rel_array(cand_ids, cand_hosts)
    cand_strict = np.array([int(c) in strict_set for c in cand_ids], dtype=bool)
    cand_vox = seg_vox_tot[cand_ids]

    # Pick up to 24 diverse cases on vol10 and 24 on vol11 (6 per bucket, max 2 per host!)
    def pick_multi_host(mask: np.ndarray, k: int = 6, max_per_host: int = 2) -> list[int]:
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0: return []
        ord_i = idxs[np.argsort(-cand_vox[idxs])]
        chosen, h_cnt = [], {}
        for ii in ord_i:
            hi = int(cand_hosts[ii])
            if h_cnt.get(hi, 0) >= max_per_host:
                continue
            h_cnt[hi] = h_cnt.get(hi, 0) + 1
            chosen.append(int(ii))
            if len(chosen) >= k:
                break
        return chosen

    b_strict_same = pick_multi_host(cand_strict & (cand_rel == 1), k=6, max_per_host=2)
    b_open_same = pick_multi_host((~cand_strict) & (rho_A[cand_ids] >= 0.80) & (cand_rel == 1), k=6, max_per_host=2)
    b_diff_host = pick_multi_host((cand_strict | (rho_A[cand_ids] >= 0.80)) & (cand_rel == 0), k=6, max_per_host=2)
    b_unk = pick_multi_host((cand_strict | (rho_A[cand_ids] >= 0.80)) & (cand_rel == -1), k=4, max_per_host=2)

    sel_cases = (
        [("StrictClosed_SameHost", i) for i in b_strict_same]
        + [("HighRhoOpen_SameHost", i) for i in b_open_same]
        + [("EnclosedOrHighRho_DIFF_HOST", i) for i in b_diff_host]
        + [("UnknownOrImpure", i) for i in b_unk]
    )

    # Load raw ROI to extract exact crops WITH local GT identity!
    h5_p = V10_H5 if vol_name == "vol10" else V11_H5
    with h5py.File(h5_p, "r") as hf:
        meta_h5 = json.loads(hf.attrs["metadata_json"])
    raw_path = Path(meta_h5["raw_path"])
    (rz0, rz1), (ry0, ry1), (rx0, rx1) = meta_h5["roi_bbox_zyx_half_open"]
    raw_roi = np.empty((rz1 - rz0, ry1 - ry0, rx1 - rx0), dtype=np.uint8)
    with tifffile.TiffFile(raw_path) as tf:
        pages = list(tf.series[0].pages) if hasattr(tf.series[0], "pages") else list(tf.pages)
        for gz in range(rz0, rz1):
            raw_roi[gz - rz0] = pages[gz].asarray()[ry0:ry1, rx0:rx1]

    # Map each candidate to its 3D centroid inside `ws` by scanning its Z span [zmin, zmax]
    def pad2d(arr, th, tw):
        out = np.zeros((th, tw), dtype=arr.dtype)
        h, w = min(th, arr.shape[0]), min(tw, arr.shape[1])
        out[:h, :w] = arr[:h, :w]
        return out

    # Helper to read local GT slice at ROI coords (z, y0:y1, x0:x1)
    def get_local_gt_crop(z_lo, z_hi, y0, y1, x0, x1):
        out = np.zeros((z_hi - z_lo, y1 - y0, x1 - x0), dtype=np.uint32)
        if vol_name == "vol10":
            # gt10 covers ROI [32:364, 128:1634, 128:1594]
            gz0, gz1 = max(z_lo, 32), min(z_hi, 364)
            gy0, gy1 = max(y0, 128), min(y1, 1634)
            gx0, gx1 = max(x0, 128), min(x1, 1594)
            if gz0 < gz1 and gy0 < gy1 and gx0 < gx1:
                out[gz0 - z_lo:gz1 - z_lo, gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0] = gt10[gz0 - 32:gz1 - 32, gy0 - 128:gy1 - 128, gx0 - 128:gx1 - 128]
        else:
            # Find block covering center of crop!
            zc_m, yc_m, xc_m = (z_lo + z_hi) // 2, (y0 + y1) // 2, (x0 + x1) // 2
            chosen_b = None
            for b, (bz0, bz1), (by0, by1), (bx0, bx1) in VOL11_BLOCKS:
                if bz0 <= zc_m < bz1 and by0 <= yc_m < by1 and bx0 <= xc_m < bx1:
                    chosen_b = (b, bz0, bz1, by0, by1, bx0, bx1)
                    break
            if chosen_b is not None:
                b, bz0, bz1, by0, by1, bx0, bx1 = chosen_b
                gc = blocks_gt_crops[b]
                gz0, gz1 = max(z_lo, bz0), min(z_hi, bz1)
                gy0, gy1 = max(y0, by0), min(y1, by1)
                gx0, gx1 = max(x0, bx0), min(x1, bx1)
                if gz0 < gz1 and gy0 < gy1 and gx0 < gx1:
                    out[gz0 - z_lo:gz1 - z_lo, gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0] = gc[gz0 - bz0:gz1 - bz0, gy0 - by0:gy1 - by0, gx0 - bx0:gx1 - bx0]
        return out

    vis_pack = {"xz_raw": [], "xz_seg": [], "xz_gt": [], "xy_raw": [], "xy_seg": [], "xy_gt": []}
    vis_meta = []
    hz, hx = 14, 84
    Z_lim, Y_lim, X_lim = ws.shape

    for bucket, ii in sel_cases:
        ci = int(cand_ids[ii]); hi = int(cand_hosts[ii])
        zmin_c, zmax_c = int(seg_zmin[ci]), int(seg_zmax[ci])
        zmid = (zmin_c + zmax_c) // 2
        # Locate median (y, x) of candidate `ci` at zmid (fallback search nearby slices)
        ys, xs = np.nonzero(dense_s1[np.asarray(ws[zmid], dtype=np.int64)] == ci)
        if len(ys) == 0:
            for zz in range(zmin_c, zmax_c + 1):
                ys, xs = np.nonzero(dense_s1[np.asarray(ws[zz], dtype=np.int64)] == ci)
                if len(ys) > 0:
                    zmid = zz; break
        if len(ys) == 0:
            continue
        ym = int(round(float(np.median(ys)))); xm = int(round(float(np.median(xs))))
        z0, z1 = max(0, zmid - hz), min(Z_lim, zmid + hz + 1)
        y0, y1 = max(0, ym - hx), min(Y_lim, ym + hx + 1)
        x0, x1 = max(0, xm - hx), min(X_lim, xm + hx + 1)

        seg_box = dense_s1[np.asarray(ws[z0:z1, y0:y1, x0:x1], dtype=np.int64)]
        gt_box = get_local_gt_crop(z0, z1, y0, y1, x0, x1)
        ly = ym - y0; lz = zmid - z0

        # Code predicted masks: 1=Candidate C, 2=Host H, 0=other
        sc_xz = np.where(seg_box[:, ly, :] == ci, 1, np.where(seg_box[:, ly, :] == hi, 2, 0)).astype(np.uint8)
        sc_xy = np.where(seg_box[lz, :, :] == ci, 1, np.where(seg_box[lz, :, :] == hi, 2, 0)).astype(np.uint8)

        # Local GT coding in THIS crop: find local majority GT of C and H inside this 3D box!
        gt_c_px = gt_box[seg_box == ci]; gt_c_nz = gt_c_px[gt_c_px > 0]
        gt_h_px = gt_box[seg_box == hi]; gt_h_nz = gt_h_px[gt_h_px > 0]
        loc_gt_c = int(np.bincount(gt_c_nz).argmax()) if len(gt_c_nz) > 0 else 0
        loc_gt_h = int(np.bincount(gt_h_nz).argmax()) if len(gt_h_nz) > 0 else 0
        loc_cov_c = float(len(gt_c_nz) / max(len(gt_c_px), 1))
        loc_pur_c = float(np.mean(gt_c_nz == loc_gt_c)) if len(gt_c_nz) > 0 else 0.0

        # Code local GT map: 0=GT0, 1=loc_gt_h (host GT), 2=loc_gt_c (if != host GT), 3=other GT
        def code_gt2d(g2):
            out = np.full(g2.shape, 3, dtype=np.uint8)
            out[g2 == 0] = 0
            if loc_gt_h > 0:
                out[g2 == loc_gt_h] = 1
            if loc_gt_c > 0 and loc_gt_c != loc_gt_h:
                out[g2 == loc_gt_c] = 2
            return out

        vis_pack["xz_raw"].append(pad2d(raw_roi[z0:z1, ym, x0:x1], 2 * hz + 1, 2 * hx + 1))
        vis_pack["xz_seg"].append(pad2d(sc_xz, 2 * hz + 1, 2 * hx + 1))
        vis_pack["xz_gt"].append(pad2d(code_gt2d(gt_box[:, ly, :]), 2 * hz + 1, 2 * hx + 1))
        vis_pack["xy_raw"].append(pad2d(raw_roi[zmid, y0:y1, x0:x1], 2 * hx + 1, 2 * hx + 1))
        vis_pack["xy_seg"].append(pad2d(sc_xy, 2 * hx + 1, 2 * hx + 1))
        vis_pack["xy_gt"].append(pad2d(code_gt2d(gt_box[lz, :, :]), 2 * hx + 1, 2 * hx + 1))

        vis_meta.append({
            "vol": vol_name, "bucket": bucket, "c": ci, "h": hi,
            "zmid": zmid, "ym": ym, "xm": xm, "z_span_c": [zmin_c, zmax_c],
            "vox_c": int(round(float(seg_vox_tot[ci]))), "vox_h": int(round(float(seg_vox_tot[hi]))),
            "strict_mio": bool(cand_strict[ii]), "rho": float(rho_A[ci]),
            "touches_bnd": bool(tb_A[ci]), "deg_g": int(deg_A[ci]),
            "mean_bound_c": float(seg_bmean[ci]), "R_gt": int(cand_rel[ii]),
            "loc_gt_c": loc_gt_c, "loc_gt_h": loc_gt_h,
            "loc_same_gt": bool(loc_gt_c > 0 and loc_gt_c == loc_gt_h),
            "loc_cov_c": loc_cov_c, "loc_pur_c": loc_pur_c,
        })

    timings["total_vol_s"] = float(time.time() - t_vol)
    timings["peak_rss_gb"] = rss_gb()
    summary = {
        "vol": vol_name,
        "ws_shape": list(ws.shape),
        "n_ws_nodes": int(n_nodes),
        "n_basecc_segs": int(n_seg),
        "base_b1_b8": base_b,
        "base_pooled": base_p,
        "explicit_output0_test": {
            "bound_thr": BG0_BOUND_THR, "bg0_node_frac": float(is_bg0_node.mean()),
            "gt_vox_hit_frac": float(gt_vox_in_bg0 / gt_vox_total),
            "b1_b8": bg0_eval,
        },
        "top10_block_split_objects": top_obj_records[:10],
        "topology_mirror_18a": topo_mirror,
        "modeA_full_partition": modeA_res,
        "modeB_explicit_bg0": modeB_res,
        "timings": timings,
    }
    return summary, vis_meta, vis_pack


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    s10, vm10, vp10 = run_volume_audit("vol10")
    s11, vm11, vp11 = run_volume_audit("vol11")

    # Pre-registered decision check on BOTH vol10 (15% target = 0.0458) & vol11 (15% target = 0.0682)
    def check_gate(s: dict) -> dict:
        target_15 = 0.15 * s["base_b1_b8"]["vi_total"]
        mA = s["modeA_full_partition"]["families"]
        mB = s["modeB_explicit_bg0"]["families"]
        return {
            "base_vi_b1_b8": s["base_b1_b8"]["vi_total"],
            "target_15pct_bits": target_15,
            "ModeA_MIO_Gcap": mA["Strict_CutVertex_MIO"]["b1_b8"]["G_cap"],
            "ModeA_MIO_Gref": mA["Strict_CutVertex_MIO"]["b1_b8"]["G_ref"],
            "ModeA_MIO_Gcls": mA["Strict_CutVertex_MIO"]["b1_b8"]["G_classic"],
            "ModeA_MIO_dM": mA["Strict_CutVertex_MIO"]["b1_b8"]["dM_classic"],
            "ModeA_Rho080_Gcap": mA["Rho_ge_080_cum_all"]["b1_b8"]["G_cap"],
            "ModeA_Rho080_Gref": mA["Rho_ge_080_cum_all"]["b1_b8"]["G_ref"],
            "ModeA_Rho080_Gcls": mA["Rho_ge_080_cum_all"]["b1_b8"]["G_classic"],
            "ModeA_Rho080_dM": mA["Rho_ge_080_cum_all"]["b1_b8"]["dM_classic"],
            "ModeB_MIO_Gcap": mB["Strict_CutVertex_MIO"]["b1_b8"]["G_cap"],
            "ModeB_MIO_Gref": mB["Strict_CutVertex_MIO"]["b1_b8"]["G_ref"],
            "ModeB_MIO_Gcls": mB["Strict_CutVertex_MIO"]["b1_b8"]["G_classic"],
            "ModeB_MIO_dM": mB["Strict_CutVertex_MIO"]["b1_b8"]["dM_classic"],
            "ModeB_Rho080_Gcap": mB["Rho_ge_080_cum_all"]["b1_b8"]["G_cap"],
            "ModeB_Rho080_Gref": mB["Rho_ge_080_cum_all"]["b1_b8"]["G_ref"],
            "ModeB_Rho080_Gcls": mB["Rho_ge_080_cum_all"]["b1_b8"]["G_classic"],
            "ModeB_Rho080_dM": mB["Rho_ge_080_cum_all"]["b1_b8"]["dM_classic"],
            "passes_15pct_Gcap_MIO": mA["Strict_CutVertex_MIO"]["b1_b8"]["G_cap"] >= target_15,
            "passes_15pct_Gcap_Rho080": mA["Rho_ge_080_cum_all"]["b1_b8"]["G_cap"] >= target_15,
        }

    report = {
        "vol10": s10,
        "vol11_frozen_readout": s11,
        "gate_summary": {"vol10": check_gate(s10), "vol11": check_gate(s11)},
        "total_wall_s": float(time.time() - t_all),
        "peak_rss_gb": rss_gb(),
    }
    out_json = OUT_DIR / "host_enclosure_and_mio_audit_results.json"
    out_json.write_text(json.dumps(report, indent=2))

    # Merge visual audit bundles from vol10 + vol11
    all_meta = vm10 + vm11
    merged_vis = {k: np.stack(vp10[k] + vp11[k]) for k in vp10}
    np.savez_compressed(OUT_DIR / "host_enclosure_visual_cases_v10_v11.npz", **merged_vis, meta_json=json.dumps(all_meta))

    print("\n" + "=" * 86, flush=True)
    print("LOCKED GATE SUMMARY (vol10 vs FROZEN-READOUT vol11):", flush=True)
    print(json.dumps(report["gate_summary"], indent=2), flush=True)
    print(f"[DONE 19a in {report['total_wall_s']:.1f}s | Peak RSS={report['peak_rss_gb']:.2f} GB | Visual cases={len(all_meta)}]", flush=True)
    print("=" * 86, flush=True)


if __name__ == "__main__":
    main()
