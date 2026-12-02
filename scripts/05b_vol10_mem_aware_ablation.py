#!/usr/bin/env python3
"""Strictly vol10-only 2-fold spatial CV diagnostic:
Tests why F1_aff12 beat F12/F123 on vol10 OOF VI, and tests Membrane-Aware edge labeling
(including GT-interior gt==0 membrane-touching edges as y=1 MUST CUT).
ZERO vol11 access.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/third_party/RAMA/build-sm89/src")
import p0_features as pf
import rama_py

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
RAG_DIR = ROOT / "shared_rag"
OUT_DIR = ROOT / "p0_vol10"

VOL10_BLOCKS_ZYX = [
    ("B1", (64, 232), (128, 896), (128, 896)),
    ("B2", (64, 232), (128, 896), (826, 1594)),
    ("B3", (64, 232), (866, 1634), (128, 896)),
    ("B4", (64, 232), (866, 1634), (826, 1594)),
    ("B5", (228, 396), (128, 896), (128, 896)),
    ("B6", (228, 396), (128, 896), (826, 1594)),
    ("B7", (228, 396), (866, 1634), (128, 896)),
    ("B8", (228, 396), (866, 1634), (826, 1594)),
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


def rama_qkl(uv, costs_f64):
    t0 = time.time()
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
    return ro(lbl), time.time() - t0


def prob_to_cost(probs, beta, weights, exp):
    p = ro(0.998 * np.clip(probs.astype(np.float64), 0.0, 1.0) + 0.001)
    c = ro(np.log((1.0 - p) / p) + np.log((1.0 - beta) / beta))
    if weights is not None and exp != 0.0:
        w = ro(weights.astype(np.float64) / float(weights.max()))
        if exp != 1.0:
            w = ro(w ** exp)
        c = ro(c * w)
    return c


def make_hgb():
    return HistGradientBoostingClassifier(
        max_iter=300, max_depth=8, learning_rate=0.06, min_samples_leaf=50,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=20, random_state=42,
    )


def main():
    t0 = time.time()
    ws_full = np.load(RAG_DIR / "watershed.npy", mmap_mode="r")
    uv_ids = ro(np.load(RAG_DIR / "uv_ids.npy"))
    aff_feats = ro(np.load(RAG_DIR / "aff_feats.npy"))
    is_z_edge = ro(np.load(RAG_DIR / "is_z_edge.npy"))
    slice_of_node = ro(np.load(RAG_DIR / "slice_of_node.npy"))
    gt_roi = np.load(RAG_DIR / "gt_roi.npy")
    n_nodes = len(slice_of_node)
    n_edges = len(uv_ids)

    ns_npz = np.load(OUT_DIR / "vol10_p0_node_stats_v2.npz")
    node_stats = {k: ro(ns_npz[k]) for k in ns_npz.files}
    feat_pack = pf.build_edge_feature_matrices(uv_ids, aff_feats, is_z_edge, slice_of_node, node_stats)
    z_idx, xy_idx = feat_pack["z_idx"], feat_pack["xy_idx"]
    X_z, X_xy = feat_pack["X_z"], feat_pack["X_xy"]

    ws_gt = ws_full[32:364, 128:1634, 128:1594]
    cont = np.load(RAG_DIR / "contingencies.npz")
    ful_c = (ro(cont["ful_f"]), ro(cont["ful_g"]), ro(cont["ful_c"]))
    giant_ids = list(int(x) for x in cont["giant_gt_ids"])
    m_neu = ro(~np.isin(ful_c[1], giant_ids))
    neu_c = (ro(ful_c[0][m_neu]), ro(ful_c[1][m_neu]), ro(ful_c[2][m_neu]))

    block_conts = {}
    for bname, (bz0, bz1), (by0, by1), (bx0, bx1) in VOL10_BLOCKS_ZYX:
        block_conts[bname] = build_contingency(
            ws_gt[bz0 - 64:bz1 - 64, by0 - 128:by1 - 128, bx0 - 128:bx1 - 128],
            gt_roi[bz0 - 64:bz1 - 64, by0 - 128:by1 - 128, bx0 - 128:bx1 - 128],
        )

    def eval_all(nl):
        bm = [eval_cont(*bc, nl) for bc in block_conts.values()]
        return (
            float(np.mean([m["vi_total"] for m in bm])),
            float(np.mean([m["vi_split"] for m in bm])),
            float(np.mean([m["vi_merge"] for m in bm])),
            eval_cont(*ful_c, nl)["vi_total"],
            eval_cont(*neu_c, nl)["vi_total"],
        )

    # Identify strictly-interior GT nodes (excluding ROI padding outside GT bbox!)
    in_gt_nodes = np.zeros(n_nodes, dtype=bool)
    in_gt_nodes[np.unique(ws_gt)] = True
    # Also exclude fragments that touch the outer boundary of GT bbox (partially outside GT!)
    in_gt_vox = np.zeros(n_nodes, dtype=np.int64)
    for lz in range(ws_gt.shape[0]):
        in_gt_vox += np.bincount(np.asarray(ws_gt[lz]).ravel(), minlength=n_nodes)
    in_gt_full = ro(in_gt_vox == node_stats["node_area"])

    ff, fg, fc = ful_c
    order = ro(np.lexsort((-fc, ff)))
    fo, go, co = ro(ff[order]), ro(fg[order]), ro(fc[order])
    first = ro(np.r_[0, np.flatnonzero(fo[1:] != fo[:-1]) + 1])
    node_gt_maj = np.zeros(n_nodes, dtype=np.uint32)
    node_gt_maj[fo[first]] = go[first]
    node_gt_maj = ro(node_gt_maj)
    node_gt_top = np.zeros(n_nodes, dtype=np.int64)
    node_gt_top[fo[first]] = co[first]
    node_gt_top = ro(node_gt_top)
    node_gt_tot = ro(np.bincount(ff, weights=fc, minlength=n_nodes))
    node_purity = ro((node_gt_top / np.maximum(node_gt_tot, 1)).astype(np.float32))
    node_fg_frac = ro((node_gt_tot / np.maximum(node_stats["node_area"], 1)).astype(np.float32))

    u, v = uv_ids[:, 0], uv_ids[:, 1]
    su, sv = ro(slice_of_node[u]), ro(slice_of_node[v])
    ef0 = ro((su >= 32) & (su < 198) & (sv >= 32) & (sv < 198))
    ef1 = ro((su >= 198) & (su < 364) & (sv >= 198) & (sv < 364))

    # Neurite nodes & strict pure-membrane nodes (100% inside GT bbox, <10% foreground!)
    node_neu = ro(in_gt_full & (node_gt_maj > 0) & (node_purity >= 0.80) & (node_fg_frac >= 0.50))
    node_mem = ro(in_gt_full & (node_fg_frac < 0.10))
    print(f"Nodes inside GT bbox: neurite={int(node_neu.sum()):,}, pure_membrane={int(node_mem.sum()):,}", flush=True)

    # Label mode 1: Neurite-only (baseline P0)
    ev_neu = ro(node_neu[u] & node_neu[v])
    y_neu = ro((node_gt_maj[u] != node_gt_maj[v]).astype(np.uint8))

    # Label mode 2: Membrane-Aware (Neurite-Neurite + Membrane-Neurite + Membrane-Membrane -> y=1!)
    e_mem_touch = ro((node_mem[u] & (node_neu[v] | node_mem[v])) | (node_mem[v] & node_neu[u]))
    ev_mema = ro(ev_neu | e_mem_touch)
    y_mema = ro(np.where(e_mem_touch, np.uint8(1), y_neu))
    print(f"Edges: neurite_only={int(ev_neu.sum()):,}, mem_touch={int(e_mem_touch.sum()):,}, mem_aware_total={int(ev_mema.sum()):,}", flush=True)

    contact = ro(aff_feats[:, 11].astype(np.float64))
    phys_area = ro(np.where(is_z_edge, contact * 1.0, contact * 5.0))

    cols_f1 = list(range(0, 12))
    cols_f13 = list(range(0, 12)) + list(range(27, 36))
    cols_f123 = list(range(0, 36))

    experiments = [
        ("F1_NeuriteOnly", cols_f1, ev_neu, y_neu),
        ("F13_NeuriteOnly", cols_f13, ev_neu, y_neu),
        ("F123_NeuriteOnly", cols_f123, ev_neu, y_neu),
        ("F1_MemAware", cols_f1, ev_mema, y_mema),
        ("F13_MemAware", cols_f13, ev_mema, y_mema),
        ("F123_MemAware", cols_f123, ev_mema, y_mema),
    ]

    results = {}
    for name, cols, ev_mask, y_target in experiments:
        oof_p = np.zeros(n_edges, dtype=np.float64)
        for etype, eidx, X_full in [("Z", z_idx, X_z), ("XY", xy_idx, X_xy)]:
            X_sub = ro(X_full[:, cols].copy())
            ev = ro(ev_mask[eidx])
            f0 = ro(ef0[eidx])
            f1 = ro(ef1[eidx])
            yt = ro(y_target[eidx])
            m0 = ro(ev & f0)
            m1 = ro(ev & f1)
            c0 = make_hgb(); c0.fit(X_sub[m0], yt[m0]); p0 = c0.predict_proba(X_sub)[:, 1]
            c1 = make_hgb(); c1.fit(X_sub[m1], yt[m1]); p1 = c1.predict_proba(X_sub)[:, 1]
            po = 0.5 * (p0 + p1)
            po[f1] = p0[f1]
            po[f0] = p1[f0]
            oof_p[eidx] = po
        oof_p = ro(oof_p)

        # Check mean predicted cut prob on membrane-touching edges!
        mem_cut_z = float(oof_p[ro(e_mem_touch & is_z_edge)].mean())
        mem_cut_xy = float(oof_p[ro(e_mem_touch & (~is_z_edge))].mean())
        # Check neurite-only edge AUC
        em_z = ro(ev_neu[z_idx] & ro(ef0[z_idx] | ef1[z_idx]))
        em_xy = ro(ev_neu[xy_idx] & ro(ef0[xy_idx] | ef1[xy_idx]))
        auc_z = pf.binary_edge_metrics(y_neu[z_idx][em_z], oof_p[z_idx][em_z])["auc"]
        auc_xy = pf.binary_edge_metrics(y_neu[xy_idx][em_xy], oof_p[xy_idx][em_xy])["auc"]

        best = None
        sweep = {}
        for beta in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
            c = prob_to_cost(oof_p, beta=beta, weights=phys_area, exp=0.5)
            nl, _ = rama_qkl(uv_ids, c)
            mb, ms, mm, fu, ng = eval_all(nl)
            sweep[f"b{beta:.2f}"] = {"meanB": round(mb, 4), "S": round(ms, 4), "M": round(mm, 4), "full": round(fu, 4), "nonG": round(ng, 4)}
            if best is None or mb < best[0]:
                best = (mb, ms, mm, fu, ng, beta)
        results[name] = {
            "neu_auc_z": round(auc_z, 5),
            "neu_auc_xy": round(auc_xy, 5),
            "mem_edge_mean_p_cut_z": round(mem_cut_z, 4),
            "mem_edge_mean_p_cut_xy": round(mem_cut_xy, 4),
            "best_beta": best[5],
            "best_meanB": round(best[0], 4),
            "best_S": round(best[1], 4),
            "best_M": round(best[2], 4),
            "best_full": round(best[3], 4),
            "best_nonG": round(best[4], 4),
            "sweep": sweep,
        }
        print(
            f"[{name:18s}] Z_AUC={auc_z:.4f} XY_AUC={auc_xy:.4f} | "
            f"mem_p_cut(Z/XY)={mem_cut_z:.3f}/{mem_cut_xy:.3f} | "
            f"BEST(b={best[5]:.2f}): meanB={best[0]:.4f} (S={best[1]:.4f}/M={best[2]:.4f}) "
            f"full={best[3]:.4f} nonG={best[4]:.4f}",
            flush=True,
        )
    (OUT_DIR / "vol10_mem_aware_ablation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
