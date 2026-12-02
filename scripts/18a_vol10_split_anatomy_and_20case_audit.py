#!/usr/bin/env python3
"""Option A: Complete Quantitative & Topological Anatomy of vol10 Stage-1 Splits
+ Stratified 20-Case Non-3011 Neurite Multi-Slice Raw EM Export for Direct Human-Eye Traceability Audit.

Strictly vol10 ONLY (zero touch on vol11 or blind volumes vol12+).
All reused NumPy arrays are ro()-protected for Python 3.14 + NumPy 2.2.6 safety.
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
P1_DIR = ROOT / "diag_part1_fair_baselines"
OUT_DIR = ROOT / "diag_mnet_internal_audit"

VOL10_BLOCKS = [
    ("B1", (64, 230), (128, 881), (128, 861)),
    ("B2", (64, 230), (128, 881), (861, 1594)),
    ("B3", (64, 230), (881, 1634), (128, 861)),
    ("B4", (64, 230), (881, 1634), (861, 1594)),
    ("B5", (230, 396), (128, 881), (128, 861)),
    ("B6", (230, 396), (128, 881), (861, 1594)),
    ("B7", (230, 396), (881, 1634), (128, 861)),
    ("B8", (230, 396), (881, 1634), (861, 1594)),
]


def ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def prob_to_cost(probs: np.ndarray, beta: float, weights: np.ndarray, exp: float) -> np.ndarray:
    p = ro(0.998 * np.clip(probs.astype(np.float64), 0.0, 1.0) + 0.001)
    c = ro(np.log((1.0 - p) / p) + np.log((1.0 - beta) / beta))
    w = ro((weights.astype(np.float64) / float(weights.max())) ** exp)
    return ro(c * w)


def build_cont(seg_sub: np.ndarray, gt_sub: np.ndarray):
    p_c, c_c = [], []
    for z in range(gt_sub.shape[0]):
        g = gt_sub[z].ravel()
        m = g != 0
        if not np.any(m):
            continue
        keys = (seg_sub[z].ravel()[m].astype(np.uint64) << np.uint64(32)) | g[m].astype(np.uint64)
        uk, uc = np.unique(keys, return_counts=True)
        p_c.append(uk); c_c.append(uc.astype(np.int64))
    ak = ro(np.concatenate(p_c)); ac = ro(np.concatenate(c_c))
    o = ro(np.argsort(ak, kind="mergesort"))
    ks = ro(ak[o]); cs = ro(ac[o])
    st = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
    uk = ro(ks[st]); uc = ro(np.add.reduceat(cs, st))
    return ro((uk >> np.uint64(32)).astype(np.uint32)), ro((uk & np.uint64(0xFFFFFFFF)).astype(np.uint32)), uc


def eval_cont(f: np.ndarray, g: np.ndarray, c: np.ndarray, nl: np.ndarray) -> dict[str, float]:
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
    print("=== [18a Step 1/4: Loading vol10 RAG, Stage-1 BaseCC, GT Blocks & Quotient Graph] ===", flush=True)
    dense_s1 = ro(np.load(OUT_DIR / "vol10_rf12_stage1_dense_cc.npy"))
    n_seg = int(dense_s1.max()) + 1
    nl_base = ro(dense_s1.astype(np.uint64))
    uv10 = ro(np.load(V10_RAG / "uv_ids.npy"))
    iz10 = ro(np.load(V10_RAG / "is_z_edge.npy").astype(bool))
    sl10 = ro(np.load(V10_RAG / "slice_of_node.npy").astype(np.int32))
    rest10 = ro(np.load(V10_RAG / "aff_feats.npy"))
    cnt10 = ro(rest10[:, 11].astype(np.float64))
    p10_rf = ro(np.load(P1_DIR / "vol10_oof_probs.npz")["rf"])
    c10_rf = prob_to_cost(p10_rf, 0.65, cnt10, 0.5)  # positive = merge cost (cut cost if negative? Wait: p=cut_prob -> c=log((1-p)/p) > 0 means MERGE, < 0 means CUT!)

    ws10 = np.load(V10_RAG / "watershed.npy", mmap_mode="r")
    gt10 = np.load(V10_RAG / "gt_roi.npy", mmap_mode="r")
    ws10_gt = ws10[32:364, 128:1634, 128:1594]
    blocks = {
        b: build_cont(ws10_gt[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128],
                      gt10[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128])
        for b, (z0, z1), (y0, y1), (x0, x1) in VOL10_BLOCKS
    }
    base_b = eval_blocks(blocks, nl_base)
    cv = np.load(V10_RAG / "contingencies.npz")
    ful_f, ful_g, ful_c = ro(cv["ful_f"]), ro(cv["ful_g"]), ro(cv["ful_c"])
    N_tot = float(ful_c.sum())
    base_p = eval_cont(ful_f, ful_g, ful_c, nl_base)
    smaj, spure, svox, spur = seg_gt_purity(n_seg, dense_s1, ful_f, ful_g, ful_c)

    # Compute per-segment Z span [z_min, z_max]
    seg_zmin = np.full(n_seg, 9999, dtype=np.int32)
    seg_zmax = np.full(n_seg, -1, dtype=np.int32)
    np.minimum.at(seg_zmin, dense_s1, sl10)
    np.maximum.at(seg_zmax, dense_s1, sl10)
    seg_zmin = ro(seg_zmin); seg_zmax = ro(seg_zmax)

    # Compute per-GT median 2D slice cross-section area & exact BaseCC VI_split contribution!
    slice_areas: dict[int, list[int]] = {}
    for z in range(0, gt10.shape[0], 2):
        vals, cnts = np.unique(gt10[z], return_counts=True)
        for v, c in zip(vals, cnts):
            if v != 0:
                slice_areas.setdefault(int(v), []).append(int(c))
    gt_med_area = {gid: float(np.median(arr)) for gid, arr in slice_areas.items()}

    # Exact per-GT split contribution in BaseCC (pooled)
    s_f = ro(dense_s1[ful_f].astype(np.uint64))
    k_sg = ro((s_f << np.uint64(32)) | ful_g.astype(np.uint64))
    o_sg = ro(np.argsort(k_sg, kind="mergesort"))
    ks_sg = ro(k_sg[o_sg]); cs_sg = ro(ful_c[o_sg])
    st_sg = ro(np.r_[0, np.flatnonzero(ks_sg[1:] != ks_sg[:-1]) + 1])
    uk_sg = ro(ks_sg[st_sg]); pij = ro(np.add.reduceat(cs_sg, st_sg).astype(np.float64))
    ug_sg = ro((uk_sg & np.uint64(0xFFFFFFFF)).astype(np.int64))
    ug_u, inv_g = np.unique(ug_sg, return_inverse=True)
    ag = ro(np.bincount(inv_g, weights=pij, minlength=len(ug_u)))
    split_terms = ro((pij / N_tot) * np.log2(ag[inv_g] / pij))
    gt_split_contrib = ro(np.bincount(inv_g, weights=split_terms, minlength=len(ug_u)))
    gt_n_frags = ro(np.bincount(inv_g, minlength=len(ug_u)))
    top15 = np.argsort(-gt_split_contrib)[:15]
    print(f"  BaseCC: B1-B8={base_b['vi_total']:.4f}[S={base_b['vi_split']:.4f},M={base_b['vi_merge']:.4f}] | "
          f"Pooled={base_p['vi_total']:.4f}[S={base_p['vi_split']:.4f},M={base_p['vi_merge']:.4f}]", flush=True)
    print("\n--- Top-15 GT Objects by Exact Stage-1 VI_split Contribution (Pooled vol10) ---", flush=True)
    top15_list = []
    cum_s = 0.0
    for rk, gi in enumerate(top15):
        gid = int(ug_u[gi])
        sc = float(gt_split_contrib[gi])
        cum_s += sc
        ma = gt_med_area.get(gid, 0.0)
        vox = float(ag[gi])
        nf = int(gt_n_frags[gi])
        cat = "GIANT_SOMA/GLIA" if vox >= 10_000_000 else ("LARGE_DEND/GLIA" if ma >= 1000 else ("MED_PROCESS" if ma >= 250 else "THIN_AXON"))
        print(f"  #{rk+1:2d}: gt={gid:5d} [{cat:15s}] vox={vox/1e6:7.3f}M medA={ma:8.1f}px frags={nf:4d} "
              f"split={sc:.4f} ({100*sc/base_p['vi_split']:5.1f}%, cum={100*cum_s/base_p['vi_split']:5.1f}%)", flush=True)
        top15_list.append({"gt": gid, "cat": cat, "vox": vox, "med_area": ma, "n_frags": nf, "split_bits": sc})

    print("\n=== [18a Step 2/4: Full 3D Quotient-Graph Pair Topology (Z-area, XY-area, 3D Multicut Cost)] ===", flush=True)
    su = ro(dense_s1[uv10[:, 0]].astype(np.int64))
    sv = ro(dense_s1[uv10[:, 1]].astype(np.int64))
    cross = ro(su != sv)
    pa_e = ro(np.minimum(su[cross], sv[cross]))
    pb_e = ro(np.maximum(su[cross], sv[cross]))
    iz_e = ro(iz10[cross])
    ar_e = ro(cnt10[cross])
    co_e = ro(c10_rf[cross])

    pk_e = ro(pa_e * np.int64(n_seg) + pb_e)
    ord_e = ro(np.argsort(pk_e, kind="mergesort"))
    ks_e = ro(pk_e[ord_e])
    st_e = ro(np.r_[0, np.flatnonzero(ks_e[1:] != ks_e[:-1]) + 1])
    uk_e = ro(ks_e[st_e])
    qa = ro((uk_e // np.int64(n_seg)).astype(np.int32))
    qb = ro((uk_e % np.int64(n_seg)).astype(np.int32))

    iz_o = ro(iz_e[ord_e]); ar_o = ro(ar_e[ord_e]); co_o = ro(co_e[ord_e])
    z_area_q = ro(np.add.reduceat(np.where(iz_o, ar_o, 0.0), st_e))
    xy_area_q = ro(np.add.reduceat(np.where(~iz_o, ar_o, 0.0), st_e))
    c_z_q = ro(np.add.reduceat(np.where(iz_o, co_o, 0.0), st_e))
    c_xy_q = ro(np.add.reduceat(np.where(~iz_o, co_o, 0.0), st_e))
    c_tot_q = ro(c_z_q + c_xy_q)
    print(f"  Total unique cross-cluster 1-hop Stage-1 pairs: {len(qa):,} (with Z={int((z_area_q>0).sum()):,}, XY-only={int(((z_area_q==0)&(xy_area_q>0)).sum()):,})", flush=True)

    # Pure same-GT pairs across ALL 1-hop pairs (Z and XY!)
    q_pure_pos = ro(spure[qa] & spure[qb] & (smaj[qa] == smaj[qb]))
    q_pos_3011 = ro(q_pure_pos & (smaj[qa] == 3011))
    q_pos_neur = ro(q_pure_pos & (smaj[qa] != 3011))

    # Classify topological types for Z-touching pairs:
    # Check Z-endpoint contact: does A end <= z_min(B) or B end <= z_min(A) (i.e. non-overlapping Z spans!)?
    z_nonoverlap = ro((seg_zmax[qa] <= seg_zmin[qb]) | (seg_zmax[qb] <= seg_zmin[qa]))
    # Or small Z overlap <= 2 slices AND low XY ratio (xy_area < 0.25 * z_area)
    z_overlap_len = ro(np.maximum(0, np.minimum(seg_zmax[qa], seg_zmax[qb]) - np.maximum(seg_zmin[qa], seg_zmin[qb]) + 1))
    has_z = ro(z_area_q > 0)
    is_type1_pure_z_end = ro(has_z & ((z_overlap_len <= 1) & (xy_area_q <= 0.25 * z_area_q)))
    is_type2_z_plus_xy = ro(has_z & (~is_type1_pure_z_end))
    is_type3_xy_only = ro((~has_z) & (xy_area_q > 0))

    # Also merge ALL pure same-GT Stage-1 segments (regardless of adjacency) to measure Type-IV non-adjacent gap!
    pure_segs = np.flatnonzero(spure)
    # Build UF merging all pure segments sharing the same smaj
    gt_to_first: dict[int, int] = {}
    all_pa, all_pb = [], []
    for s_i in pure_segs:
        g_i = int(smaj[s_i])
        if g_i in gt_to_first:
            all_pa.append(gt_to_first[g_i]); all_pb.append(int(s_i))
        else:
            gt_to_first[g_i] = int(s_i)
    all_pa = np.array(all_pa, dtype=np.int32); all_pb = np.array(all_pb, dtype=np.int32)

    def eval_pair_subset(label: str, mask_q: np.ndarray):
        nl = apply_uf(n_seg, dense_s1, qa[mask_q], qb[mask_q])
        rb = eval_blocks(blocks, nl)
        rp = eval_cont(ful_f, ful_g, ful_c, nl)
        gb = base_b["vi_total"] - rb["vi_total"]
        gp = base_p["vi_total"] - rp["vi_total"]
        print(f"  [{label:42s}] pairs={int(mask_q.sum()):5,d} | B1-B8 VI={rb['vi_total']:.4f} (G={gb:+.4f}) | Pooled VI={rp['vi_total']:.4f} (G={gp:+.4f})", flush=True)
        return {"n_pairs": int(mask_q.sum()), "b1_b8_vi": rb["vi_total"], "b1_b8_gain": gb, "pooled_vi": rp["vi_total"], "pooled_gain": gp}

    print("\n--- Topological Breakdown of Recoverable VI on vol10 (ALL GT objects) ---", flush=True)
    topo_all = {}
    topo_all["all_pure_same_gt_any_hop"] = (lambda nl: {
        "b1_b8_vi": eval_blocks(blocks, nl)["vi_total"],
        "b1_b8_gain": base_b["vi_total"] - eval_blocks(blocks, nl)["vi_total"],
        "pooled_vi": eval_cont(ful_f, ful_g, ful_c, nl)["vi_total"],
        "pooled_gain": base_p["vi_total"] - eval_cont(ful_f, ful_g, ful_c, nl)["vi_total"],
    })(apply_uf(n_seg, dense_s1, all_pa, all_pb))
    print(f"  [{'ALL pure same-GT (any hop, upper ref)':42s}]                 | B1-B8 VI={topo_all['all_pure_same_gt_any_hop']['b1_b8_vi']:.4f} (G={topo_all['all_pure_same_gt_any_hop']['b1_b8_gain']:+.4f}) | Pooled G={topo_all['all_pure_same_gt_any_hop']['pooled_gain']:+.4f}", flush=True)
    topo_all["all_1hop_Z_and_XY"] = eval_pair_subset("ALL 1-hop (Z + XY)", q_pure_pos)
    topo_all["all_1hop_Z"] = eval_pair_subset("ALL 1-hop Z (Type-I + Type-II)", ro(q_pure_pos & has_z))
    topo_all["type1_pure_Z_endpoint"] = eval_pair_subset("Type-I: Pure Z-Endpoint (z_ov<=1, low XY)", ro(q_pure_pos & is_type1_pure_z_end))
    topo_all["type2_Z_with_lateral_XY"] = eval_pair_subset("Type-II: Z + Lateral XY / Side-by-Side", ro(q_pure_pos & is_type2_z_plus_xy))
    topo_all["type3_XY_only"] = eval_pair_subset("Type-III: XY-Only (zero Z contact)", ro(q_pure_pos & is_type3_xy_only))

    print("\n--- Topological Breakdown EXCLUDING Giant gt=3011 (Neurites + Normal Dendrites/Axons) ---", flush=True)
    topo_neur = {}
    topo_neur["neur_all_1hop_Z_and_XY"] = eval_pair_subset("Neurite ALL 1-hop (Z + XY)", q_pos_neur)
    topo_neur["neur_all_1hop_Z"] = eval_pair_subset("Neurite ALL 1-hop Z (Type-I + Type-II)", ro(q_pos_neur & has_z))
    topo_neur["neur_type1_pure_Z_endpoint"] = eval_pair_subset("Neurite Type-I: Pure Z-Endpoint", ro(q_pos_neur & is_type1_pure_z_end))
    topo_neur["neur_type2_Z_with_lateral_XY"] = eval_pair_subset("Neurite Type-II: Z + Lateral XY", ro(q_pos_neur & is_type2_z_plus_xy))
    topo_neur["neur_type3_XY_only"] = eval_pair_subset("Neurite Type-III: XY-Only", ro(q_pos_neur & is_type3_xy_only))
    topo_neur["gt3011_only_1hop_Z"] = eval_pair_subset("ONLY gt=3011 1-hop Z", ro(q_pos_3011 & has_z))
    topo_neur["gt3011_type1_pure_Z"] = eval_pair_subset("ONLY gt=3011 Type-I Pure Z-Endpoint", ro(q_pos_3011 & is_type1_pure_z_end))
    topo_neur["gt3011_type2_Z_lateral_XY"] = eval_pair_subset("ONLY gt=3011 Type-II Z + Lateral XY", ro(q_pos_3011 & is_type2_z_plus_xy))

    print("\n=== [18a Step 3/4: Membrane Sharpness (affz_max / bnd_min) Breakdown on Z-Contact Pairs] ===", flush=True)
    # Map cached Z-contact stats from 17b to unique quotient pairs!
    cache = np.load(OUT_DIR / "vol10_zcontacts_same_window_ofn_cache.npz")
    sa_c = ro(cache["sa"]); sb_c = ro(cache["sb"])
    zc_c = ro(cache["zc"]); yc_c = ro(cache["yc"]); xc_c = ro(cache["xc"])
    ar_c = ro(cache["area"]); fold_c = ro(cache["fold_id"])
    rf_cut_c = ro(cache["rf_pm"]); oi_c = ro(cache["out_iface"].astype(np.float32))
    vox_c = ro(cache["vox_AB"])
    valid_c = ro((vox_c[:, 0] > 0) & (vox_c[:, 1] > 0) & (oi_c[:, 18] > 0))

    # Build lookup from quotient pair key -> (xy_area, z_area, c_z, c_xy, c_tot, is_type1, z_ov)
    q_idx_map = {int(k): i for i, k in enumerate(uk_e)}
    ck_all = ro(sa_c.astype(np.int64) * np.int64(n_seg) + sb_c.astype(np.int64))
    # For each quotient pair, aggregate max(affz_max), max(bnd_min) across its cached contacts
    q_affz_max = np.full(len(qa), -1.0, dtype=np.float32)
    q_bnd_max = np.full(len(qa), -1.0, dtype=np.float32)
    for ci in np.flatnonzero(valid_c):
        qi = q_idx_map.get(int(ck_all[ci]), -1)
        if qi >= 0:
            if oi_c[ci, 3] > q_affz_max[qi]: q_affz_max[qi] = oi_c[ci, 3]
            if oi_c[ci, 14] > q_bnd_max[qi]: q_bnd_max[qi] = oi_c[ci, 14]

    q_has_cache = ro(q_affz_max >= 0)
    m_sharp_black = ro(q_has_cache & (q_affz_max < 0.15) & (q_bnd_max < 0.15))
    m_mid_ambig = ro(q_has_cache & (~m_sharp_black) & (q_affz_max < 0.70))
    m_high_aff = ro(q_has_cache & (q_affz_max >= 0.70))

    print("--- Membrane Sharpness Breakdown (ALL Pure Positive Z Pairs) ---", flush=True)
    mem_all = {
        "sharp_black_mem": eval_pair_subset("ALL: Crisp Black Mem (affz_max<0.15 & bnd<0.15)", ro(q_pure_pos & m_sharp_black)),
        "ambig_moderate": eval_pair_subset("ALL: Ambiguous/Oblique (0.15<=max<0.70)", ro(q_pure_pos & m_mid_ambig)),
        "high_aff_overridden": eval_pair_subset("ALL: High-Aff (>=0.70, Cut by MC!)", ro(q_pure_pos & m_high_aff)),
    }
    print("--- Membrane Sharpness Breakdown (NON-3011 Neurite Positive Z Pairs) ---", flush=True)
    mem_neur = {
        "sharp_black_mem": eval_pair_subset("NEUR: Crisp Black Mem (affz_max<0.15 & bnd<0.15)", ro(q_pos_neur & m_sharp_black)),
        "ambig_moderate": eval_pair_subset("NEUR: Ambiguous/Oblique (0.15<=max<0.70)", ro(q_pos_neur & m_mid_ambig)),
        "high_aff_overridden": eval_pair_subset("NEUR: High-Aff (>=0.70, Cut by MC!)", ro(q_pos_neur & m_high_aff)),
    }

    print("\n=== [18a Step 4/4: Exporting 20 Stratified Non-3011 Neurite Cases (XZ + 4 Consecutive XY Slices)] ===", flush=True)
    vA = ro(np.maximum(svox[sa_c], 1.0)); vB = ro(np.maximum(svox[sb_c], 1.0))
    vs = ro(vA + vB); qv = ro(np.clip(vA / vs, 1e-9, 1.0 - 1e-9)); omq = ro(1.0 - qv)
    dvi_c = ro((vs / N_tot) * (-(qv * np.log2(qv) + omq * np.log2(omq))))

    # Map each valid cached contact to its quotient pair properties
    c_qi = np.array([q_idx_map.get(int(k), -1) for k in ck_all], dtype=np.int32)
    c_is_pos_neur = ro(valid_c & (c_qi >= 0) & spure[sa_c] & spure[sb_c] & (smaj[sa_c] == smaj[sb_c]) & (smaj[sa_c] != 3011))
    c_type1 = ro(np.where(c_qi >= 0, is_type1_pure_z_end[np.maximum(c_qi, 0)], False))
    c_med_a = np.array([gt_med_area.get(int(smaj[a]), 9999.0) for a in sa_c], dtype=np.float32)

    used_pairs: set[tuple[int, int]] = set()
    def pick_stratum(mask: np.ndarray, k: int = 5) -> list[int]:
        idxs = np.flatnonzero(mask)
        ord_i = idxs[np.argsort(-dvi_c[idxs])]
        chosen: list[int] = []
        for ci in ord_i:
            pr = (int(sa_c[ci]), int(sb_c[ci]))
            if pr in used_pairs:
                continue
            used_pairs.add(pr)
            chosen.append(int(ci))
            if len(chosen) >= k:
                break
        return chosen

    s1 = pick_stratum(ro(c_is_pos_neur & c_type1), k=5)                                             # Stratum 1: Pure Z-Endpoint breaks!
    s2 = pick_stratum(ro(c_is_pos_neur & (~c_type1) & (oi_c[:, 3] < 0.30)), k=5)                    # Stratum 2: Side-by-Side / Oblique low-aff
    s3 = pick_stratum(ro(c_is_pos_neur & (oi_c[:, 3] >= 0.30)), k=5)                                # Stratum 3: Moderate/High-aff neurite breaks
    s4 = pick_stratum(ro(c_is_pos_neur & (c_med_a <= 350.0)), k=5)                                  # Stratum 4: Thin axons/processes (<=350 px)

    case_list = (
        [("S1_PureZ_Endpoint", ci) for ci in s1]
        + [("S2_Oblique_LowAff", ci) for ci in s2]
        + [("S3_ModHigh_AffZ", ci) for ci in s3]
        + [("S4_Thin_Axon", ci) for ci in s4]
    )
    print(f"  Selected {len(case_list)} stratified non-3011 neurite cases: S1={len(s1)}, S2={len(s2)}, S3={len(s3)}, S4={len(s4)}", flush=True)

    with h5py.File(V10_H5, "r") as hf:
        meta_h5 = json.loads(hf.attrs["metadata_json"])
        affz_u8 = hf["affs"][0]
    raw_path = Path(meta_h5["raw_path"])
    (rz0, rz1), (ry0, ry1), (rx0, rx1) = meta_h5["roi_bbox_zyx_half_open"]
    raw_roi = np.empty((rz1 - rz0, ry1 - ry0, rx1 - rx0), dtype=np.uint8)
    with tifffile.TiffFile(raw_path) as tf:
        pages = list(tf.series[0].pages) if hasattr(tf.series[0], "pages") else list(tf.pages)
        for gz in range(rz0, rz1):
            raw_roi[gz - rz0] = pages[gz].asarray()[ry0:ry1, rx0:rx1]

    hz, hx = 10, 80
    def pad2d(arr, th, tw):
        out = np.zeros((th, tw), dtype=arr.dtype)
        h, w = min(th, arr.shape[0]), min(tw, arr.shape[1])
        out[:h, :w] = arr[:h, :w]
        return out

    xz_raw, xz_seg = [], []
    xy4_raw, xy4_seg = [], []  # (4, 161, 161) for z-1, z, z+1, z+2!
    cmeta = []
    Z_max = raw_roi.shape[0] - 1
    for rk, (strat, ci) in enumerate(case_list):
        zi, yi, xi = int(zc_c[ci]), int(round(float(yc_c[ci]))), int(round(float(xc_c[ci])))
        z0, z1 = max(0, zi - hz), min(raw_roi.shape[0], zi + hz + 1)
        y0, y1 = max(0, yi - hx), min(raw_roi.shape[1], yi + hx + 1)
        x0, x1 = max(0, xi - hx), min(raw_roi.shape[2], xi + hx + 1)
        a_i, b_i = int(sa_c[ci]), int(sb_c[ci])
        qi = int(c_qi[ci])

        xz_raw.append(pad2d(raw_roi[z0:z1, yi, x0:x1], 2 * hz + 1, 2 * hx + 1))
        sxz = dense_s1[np.asarray(ws10[z0:z1, yi, x0:x1], dtype=np.int64)]
        xz_seg.append(pad2d(np.where(sxz == a_i, 1, np.where(sxz == b_i, 2, 0)).astype(np.uint8), 2 * hz + 1, 2 * hx + 1))

        r4, s4_arr = [], []
        for dz in (-1, 0, 1, 2):
            zz = int(np.clip(zi + dz, 0, Z_max))
            r4.append(pad2d(raw_roi[zz, y0:y1, x0:x1], 2 * hx + 1, 2 * hx + 1))
            ss = dense_s1[np.asarray(ws10[zz, y0:y1, x0:x1], dtype=np.int64)]
            s4_arr.append(pad2d(np.where(ss == a_i, 1, np.where(ss == b_i, 2, 0)).astype(np.uint8), 2 * hx + 1, 2 * hx + 1))
        xy4_raw.append(np.stack(r4))
        xy4_seg.append(np.stack(s4_arr))

        m_item = {
            "idx": rk + 1, "stratum": strat, "fold": int(fold_c[ci]),
            "zc": zi, "yc": yi, "xc": xi, "gt": int(smaj[a_i]),
            "gt_med_area": float(gt_med_area.get(int(smaj[a_i]), 0.0)),
            "vox_a": float(svox[a_i]), "vox_b": float(svox[b_i]),
            "z_span_a": [int(seg_zmin[a_i]), int(seg_zmax[a_i])],
            "z_span_b": [int(seg_zmin[b_i]), int(seg_zmax[b_i])],
            "z_area": float(z_area_q[qi]), "xy_area": float(xy_area_q[qi]),
            "c_z": float(c_z_q[qi]), "c_xy": float(c_xy_q[qi]), "c_tot": float(c_tot_q[qi]),
            "dvi": float(dvi_c[ci]), "affz_mean": float(oi_c[ci, 0]), "affz_max": float(oi_c[ci, 3]),
            "bnd_min": float(oi_c[ci, 14]), "rf_merge": float(1.0 - rf_cut_c[ci]),
        }
        cmeta.append(m_item)
        print(
            f"  Case #{rk+1:2d} [{strat:17s}] F{m_item['fold']} z={zi:3d} gt={m_item['gt']:4d} medA={m_item['gt_med_area']:6.0f}px "
            f"dVI={m_item['dvi']:.5f} zA={m_item['z_area']:5.0f} xyA={m_item['xy_area']:5.0f} "
            f"spanA={m_item['z_span_a']} spanB={m_item['z_span_b']} affz={m_item['affz_mean']:.2f}/{m_item['affz_max']:.2f} "
            f"C3d(z/xy)={m_item['c_z']:+.1f}/{m_item['c_xy']:+.1f}",
            flush=True,
        )

    out_json = OUT_DIR / "vol10_split_anatomy_optionA.json"
    out_json.write_text(json.dumps({
        "base_b1_b8": base_b, "base_pooled": base_p,
        "top15_gt_split": top15_list,
        "topology_all": topo_all, "topology_neurite": topo_neur,
        "membrane_sharpness_all": mem_all, "membrane_sharpness_neurite": mem_neur,
        "cases20_meta": cmeta,
    }, indent=2))
    np.savez_compressed(
        OUT_DIR / "vol10_20neurite_audit.npz",
        xz_raw=np.stack(xz_raw), xz_seg=np.stack(xz_seg),
        xy4_raw=np.stack(xy4_raw), xy4_seg=np.stack(xy4_seg),
        meta_json=json.dumps(cmeta),
    )
    print(f"\n[DONE 18a in {time.time()-t0:.1f}s] Saved {out_json} & vol10_20neurite_audit.npz", flush=True)


if __name__ == "__main__":
    main()
