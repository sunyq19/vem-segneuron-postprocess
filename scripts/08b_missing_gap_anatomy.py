#!/usr/bin/env python3
"""30-second surgical follow-up on vol11 & vol10:
Decomposes the 'missing 70%' of (M7 - Superpixel Oracle) gap into:
  (A) Pure-neurite RAG edges (purity>=0.8 & fg>=0.5)
  (B) Gray-zone fragments:
      - Low-fg_frac thin neurite/membrane-border fragments (0.10 <= fg_frac < 0.50)
      - Impure / 2D-undersegmented fragments (purity < 0.80)
      - Block-boundary-clipped fragments (not in_full)
  (C) Truly RAG-disconnected same-GT-neuron components (NO 6-connected RAG edge exists!)
      -> further broken down into:
         * 1-slice lateral jump (same GT in z & z+1 within small XY shift, zero direct overlap)
         * 2-slice skip-Z bridge (same GT in z & z+2, broken at z+1)
         * Multi-slice / exit-and-reenter-block disconnectedness!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import elf.segmentation.gasp as gasp
import numpy as np
import tifffile

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
V11_RAG = ROOT / "vol11_shared_rag"
P1_DIR = ROOT / "diag_part1_fair_baselines"
VOL11_GT_DIR = ROOT / "vol11_gt"
OUT_DIR = ROOT / "diag_part2_error_attribution"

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


def build_contingency(frag_arr, gt_arr):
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
    return ro((uk >> np.uint64(32)).astype(np.uint32)), ro((uk & np.uint64(0xFFFFFFFF)).astype(np.uint32)), uc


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
    return {"vi_split": vi_split, "vi_merge": vi_merge, "vi_total": vi_split + vi_merge}


def main():
    t0 = time.time()
    ws11 = np.load(V11_RAG / "watershed.npy", mmap_mode="r")
    uv11 = ro(np.load(V11_RAG / "uv_ids.npy"))
    af11 = ro(np.load(V11_RAG / "aff_feats.npy"))
    iz11 = ro(np.load(V11_RAG / "is_z_edge.npy"))
    ns11 = np.load(V11_RAG / "node_stats.npz")
    area11 = ro(ns11["node_area"])
    p11_hgb = ro(np.load(P1_DIR / "vol11_predicted_probs.npz")["hgb"])
    n_nodes = len(area11)
    u, v = ro(uv11[:, 0]), ro(uv11[:, 1])
    contact = ro(af11[:, 11].astype(np.float64))
    phys_area = ro(np.where(iz11, contact * 1.0, contact * 5.0))
    g11 = bic.graph.UndirectedGraph.from_edges(n_nodes, uv11)

    # M7 baseline labels
    nl_m7 = ro(np.asarray(gasp.run_GASP(g11, 0.35 - p11_hgb, linkage_criteria="mean", edge_sizes=phys_area)[0], dtype=np.uint64))

    # Build per-block exact RAG-CC Oracle & gray-zone masks on vol11!
    block_conts = {}
    sp_oracle_list = []
    rag_cc_oracle_list = []
    gt_cc_3d_list = []

    # Union edge masks across blocks (for M7 replacement!)
    e_all_maj = np.zeros(len(uv11), dtype=bool)
    y_all_maj = np.zeros(len(uv11), dtype=np.uint8)
    e_pure = np.zeros(len(uv11), dtype=bool)
    e_low_fg = np.zeros(len(uv11), dtype=bool)      # involves 0.10 <= fg_frac < 0.50 node
    e_impure = np.zeros(len(uv11), dtype=bool)      # involves purity < 0.80 node
    e_blk_border = np.zeros(len(uv11), dtype=bool)  # involves not in_full node
    e_mem_touch = np.zeros(len(uv11), dtype=bool)   # involves maj == 0 node inside block

    # Track pure-cluster skip-Z ceiling cleanly (only merge M7 clusters whose majority GT is IDENTICAL & purity >= 0.8)
    skip2_clean_deltas = []
    m7_base_list = []
    # Also check how many GT-same-neuron splits in M7 are due to 2D-undersegmented impure fragments!
    for bname, (z0, z1), (y0, y1), (x0, x1) in VOL11_BLOCKS:
        gt_crop = np.empty((z1 - z0, y1 - y0, x1 - x0), dtype=np.uint32)
        with tifffile.TiffFile(VOL11_GT_DIR / f"vol11_{bname}_1120.tif") as tf:
            for i, gz in enumerate(range(z0, z1)):
                gt_crop[i] = tf.pages[gz].asarray()[y0:y1, x0:x1]
        ws_crop = ws11[z0:z1, y0:y1, x0:x1]
        bc = build_contingency(ws_crop, gt_crop)
        block_conts[bname] = bc
        m7_base_list.append(eval_cont(*bc, nl_m7))

        in_vox = np.zeros(n_nodes, dtype=np.int64)
        for lz in range(ws_crop.shape[0]):
            in_vox += np.bincount(np.asarray(ws_crop[lz]).ravel(), minlength=n_nodes)
        in_any = ro(in_vox > 0)
        in_full = ro(in_vox == area11)

        bf, bg, bcnt = bc
        bo = ro(np.lexsort((-bcnt, bf)))
        bfo, bgo, bco = ro(bf[bo]), ro(bg[bo]), ro(bcnt[bo])
        bfirst = ro(np.r_[0, np.flatnonzero(bfo[1:] != bfo[:-1]) + 1])
        bmaj = np.zeros(n_nodes, dtype=np.uint32); bmaj[bfo[bfirst]] = bgo[bfirst]; bmaj = ro(bmaj)
        btop = np.zeros(n_nodes, dtype=np.int64); btop[bfo[bfirst]] = bco[bfirst]; btop = ro(btop)
        btot = ro(np.bincount(bf, weights=bcnt, minlength=n_nodes))
        bpur = ro((btop / np.maximum(btot, 1)).astype(np.float32))
        bfg = ro((btot / np.maximum(in_vox, 1)).astype(np.float32))  # fraction of IN-BLOCK voxels that are GT>0!

        # 1. Superpixel Oracle
        o_lbl = np.arange(1_000_000, 1_000_000 + n_nodes, dtype=np.uint64)
        o_lbl[bfo[bfirst]] = bgo[bfirst]
        sp_oracle_list.append(eval_cont(*bc, ro(o_lbl)))

        # 2. RAG-Connected-Component Oracle (merge ALL 6-connected RAG edges inside full vol11 ROI where bmaj[u]==bmaj[v]>0!)
        # Note: use FULL vol11 RAG edges where both nodes are in_any of this block & same bmaj > 0!
        same_rag = ro(in_any[u] & in_any[v] & (bmaj[u] > 0) & (bmaj[u] == bmaj[v]))
        g_cc = bic.graph.UndirectedGraph.from_edges(n_nodes, uv11[same_rag])
        cc_lbl = ro(np.asarray(bic.graph.connected_components(g_cc), dtype=np.uint64))
        rag_cc_oracle_list.append(eval_cont(*bc, cc_lbl))

        # 3. Also compute exact 6-connected 3D GT connected components inside block (measures neurons that exit & re-enter the 128x512x512 block!)
        # Fast proxy: compare RAG-CC using ALL in_any nodes vs RAG-CC allowing edges through padding outside block!
        # Already captured by in_any above! Let's also check 2D/3D RAG-CC when allowing 1-hop pure-GT=0 bridges? No, check GT 3D CC directly!
        # Wait: even faster — check if any GT>0 pixel in gt_crop is disconnected in 6-conn 3D!
        # We can compute how much of (rag_cc - sp_oracle) is from:
        #   - M7 clusters that touch same GT across z & z+2 (PURE-CLUSTER skip-Z only!)
        pred_crop = nl_m7[ws_crop]
        # Compute majority GT and purity of every M7 cluster in this block
        m7_f = nl_m7[bf]
        u_p, inv_p = np.unique(m7_f, return_inverse=True)
        # Aggregate (pred_cluster, gt_id) counts
        keys_pg = ro(inv_p.astype(np.uint64) * np.uint64(1_000_000) + bg.astype(np.uint64))
        opg = ro(np.argsort(keys_pg))
        kpg, cpg = ro(keys_pg[opg]), ro(bcnt[opg])
        spg = ro(np.r_[0, np.flatnonzero(kpg[1:] != kpg[:-1]) + 1])
        ukpg = ro(kpg[spg]); ucpg = ro(np.add.reduceat(cpg, spg))
        p_idx = ro((ukpg // np.uint64(1_000_000)).astype(np.int64))
        g_val = ro((ukpg % np.uint64(1_000_000)).astype(np.uint32))
        op2 = ro(np.lexsort((-ucpg, p_idx)))
        po2, go2, co2 = ro(p_idx[op2]), ro(g_val[op2]), ro(ucpg[op2])
        fp2 = ro(np.r_[0, np.flatnonzero(po2[1:] != po2[:-1]) + 1])
        cl_maj = np.zeros(len(u_p), dtype=np.uint32); cl_maj[po2[fp2]] = go2[fp2]; cl_maj = ro(cl_maj)
        cl_top = np.zeros(len(u_p), dtype=np.int64); cl_top[po2[fp2]] = co2[fp2]; cl_top = ro(cl_top)
        cl_tot = ro(np.bincount(p_idx, weights=ucpg, minlength=len(u_p)))
        cl_pure = ro((cl_top / np.maximum(cl_tot, 1)) >= 0.85)

        # Clean skip-Z (Delta-z=2) pairs between TWO PURE M7 clusters with the SAME cl_maj!
        sk_u, sk_v = [], []
        for z in range(gt_crop.shape[0] - 2):
            g0 = ro(gt_crop[z].ravel().copy()); g2 = ro(gt_crop[z + 2].ravel().copy())
            p0 = ro(pred_crop[z].ravel().copy()); p2 = ro(pred_crop[z + 2].ravel().copy())
            m_same = ro((g0 > 0) & (g0 == g2) & (p0 != p2))
            if not np.any(m_same):
                continue
            a = ro(np.minimum(p0[m_same], p2[m_same]).astype(np.uint64))
            b = ro(np.maximum(p0[m_same], p2[m_same]).astype(np.uint64))
            up_pairs, cnts = np.unique((a << np.uint64(32)) | b, return_counts=True)
            keep = ro(cnts >= 10)
            if np.any(keep):
                uk = ro(up_pairs[keep])
                pu_id = uk >> np.uint64(32); pv_id = uk & np.uint64(0xFFFFFFFF)
                iu = np.searchsorted(u_p, pu_id); iv = np.searchsorted(u_p, pv_id)
                ok = (iu < len(u_p)) & (iv < len(u_p))
                iu, iv = iu[ok], iv[ok]
                valid_pair = cl_pure[iu] & cl_pure[iv] & (cl_maj[iu] > 0) & (cl_maj[iu] == cl_maj[iv])
                if np.any(valid_pair):
                    sk_u.append(iu[valid_pair]); sk_v.append(iv[valid_pair])
        if sk_u:
            g_sk = bic.graph.UndirectedGraph.from_edges(len(u_p), np.column_stack([np.concatenate(sk_u), np.concatenate(sk_v)]).astype(np.uint64))
            cc_sk = ro(np.asarray(bic.graph.connected_components(g_sk), dtype=np.uint64))
            # Remap block nodes
            nl_sk = nl_m7.copy()
            # Map every node whose nl_m7 is in u_p
            pos_all = np.searchsorted(u_p, nl_m7)
            in_up = (pos_all < len(u_p))
            in_up[in_up] &= (u_p[pos_all[in_up]] == nl_m7[in_up])
            nl_sk[in_up] = cc_sk[pos_all[in_up]] + np.uint64(10_000_000)
            ev_sk = eval_cont(*bc, ro(nl_sk))
        else:
            ev_sk = m7_base_list[-1]
        skip2_clean_deltas.append(ev_sk["vi_total"] - m7_base_list[-1]["vi_total"])

        # Categorize ALL edges touching this block's GT>0 nodes
        both_maj = ro(in_any[u] & in_any[v] & (bmaj[u] > 0) & (bmaj[v] > 0))
        e_all_maj |= both_maj
        y_all_maj[both_maj] = (bmaj[u[both_maj]] != bmaj[v[both_maj]]).astype(np.uint8)

        n_pure_b = ro(in_full & (bmaj > 0) & (bpur >= 0.80) & (bfg >= 0.50))
        n_lowfg_b = ro(in_any & (bmaj > 0) & (bfg < 0.50))
        n_impure_b = ro(in_any & (bmaj > 0) & (bpur < 0.80))
        n_border_b = ro(in_any & (~in_full) & (bmaj > 0))
        n_mem_b = ro(in_any & (bmaj == 0))

        e_pure |= ro(n_pure_b[u] & n_pure_b[v])
        e_low_fg |= ro(both_maj & (n_lowfg_b[u] | n_lowfg_b[v]))
        e_impure |= ro(both_maj & (n_impure_b[u] | n_impure_b[v]))
        e_blk_border |= ro(both_maj & (n_border_b[u] | n_border_b[v]))
        e_mem_touch |= ro(in_any[u] & in_any[v] & ((n_mem_b[u] & (bmaj[v] > 0)) | (n_mem_b[v] & (bmaj[u] > 0))))

    def mean_m(lst):
        return {k: round(float(np.mean([x[k] for x in lst])), 4) for k in ["vi_total", "vi_split", "vi_merge"]}

    sp_m = mean_m(sp_oracle_list)
    rag_m = mean_m(rag_cc_oracle_list)
    m7_m = mean_m(m7_base_list)
    print(f"vol11 M7 BASELINE          : {m7_m}")
    print(f"vol11 SUPERPIXEL ORACLE    : {sp_m}")
    print(f"vol11 6-CONN RAG-CC ORACLE : {rag_m}  (RAG-disconnected floor = +{rag_m['vi_total'] - sp_m['vi_total']:.4f} VI!)")
    print(f"vol11 Clean Skip-Z2 ceiling: mean ΔVI = {float(np.mean(skip2_clean_deltas)):+.4f}")

    # Now test M7 Waterz-Mean when replacing:
    # (1) Pure neurite only (e_pure)
    # (2) ALL maj>0 edges (e_all_maj) -> includes low-fg, impure, block-border!
    # (3) ALL maj>0 + force-cut ALL mem-touching edges (e_mem_touch)!
    # (4) Each gray-zone piece individually on top of M7!
    def run_rep(name, mask_gt, mask_cut=None):
        p_mod = p11_hgb.copy()
        if mask_gt is not None:
            p_mod[mask_gt] = y_all_maj[mask_gt].astype(np.float64)
        if mask_cut is not None:
            p_mod[mask_cut] = 1.0
        nl = ro(np.asarray(gasp.run_GASP(g11, 0.35 - ro(p_mod), linkage_criteria="mean", edge_sizes=phys_area)[0], dtype=np.uint64))
        ev = mean_m([eval_cont(*bc, nl) for bc in block_conts.values()])
        d = ev["vi_total"] - m7_m["vi_total"]
        print(f"  {name:42s}: VI={ev['vi_total']:.4f} (S={ev['vi_split']:.4f}/M={ev['vi_merge']:.4f}) | ΔVI={d:+.4f}", flush=True)
        return ev

    print("\n--- Decomposing the missing gap on vol11 M7 ---")
    r_pure = run_rep("1. Pure neurite only (prev R0)", ro(e_pure))
    r_allmaj = run_rep("2. ALL maj>0 edges (incl. gray-zone)", ro(e_all_maj))
    r_allmaj_mem = run_rep("3. ALL maj>0 + force-cut ALL mem_touch", ro(e_all_maj), ro(e_mem_touch))
    r_lowfg = run_rep("4. ONLY low_fg_frac (0<fg<0.5) edges", ro(e_low_fg))
    r_impure = run_rep("5. ONLY impure (purity<0.8) edges", ro(e_impure))
    r_border = run_rep("6. ONLY block-border edges", ro(e_blk_border))
    r_mem = run_rep("7. ONLY mem_touch edges -> cut", None, ro(e_mem_touch))
    # Also check ALL maj>0 under RAMA+qKL vs Waterz-Mean!
    # And check what happens if we force-cut ALL edges outside e_all_maj!
    r_all_exact = run_rep("8. ALL maj>0=GT + ALL other edges=1.0", ro(e_all_maj), ro(~e_all_maj))

    out = {
        "vol11_m7_base": m7_m,
        "vol11_superpixel_oracle": sp_m,
        "vol11_6conn_rag_cc_oracle": rag_m,
        "vol11_rag_disconnected_floor": round(rag_m["vi_total"] - sp_m["vi_total"], 4),
        "vol11_clean_skip_z2_mean_delta_vi": round(float(np.mean(skip2_clean_deltas)), 4),
        "vol11_clean_skip_z2_per_block": {b[0]: round(d, 4) for b, d in zip(VOL11_BLOCKS, skip2_clean_deltas)},
        "edge_counts": {
            "e_pure": int(e_pure.sum()),
            "e_all_maj": int(e_all_maj.sum()),
            "e_low_fg": int(e_low_fg.sum()),
            "e_impure": int(e_impure.sum()),
            "e_blk_border": int(e_blk_border.sum()),
            "e_mem_touch": int(e_mem_touch.sum()),
        },
        "replacements_M7": {
            "pure_only": r_pure,
            "all_maj": r_allmaj,
            "all_maj_plus_mem_cut": r_allmaj_mem,
            "only_low_fg": r_lowfg,
            "only_impure": r_impure,
            "only_blk_border": r_border,
            "only_mem_cut": r_mem,
            "all_maj_gt_rest_cut": r_all_exact,
        },
        "wall_seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "part2b_missing_gap_anatomy.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Done in {out['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
