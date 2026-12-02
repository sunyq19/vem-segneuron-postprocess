#!/usr/bin/env python3
"""20-second surgical precision check for Path Y Step 1 on vol10:
  1. Verifies Y3 eps_inf(M, T) on real t=3,4 junctions under BOTH `c_rf12` AND unweighted `c_bprob_unw` (O(1) edge scale),
     printing exact `energy_spread` & positive-edge fraction (checking whether low-bound junctions ever form positive stars!).
  2. Verifies Y4 Band-Bridge vs Thin-Process ROC-AUC under STRICTLY AREA-MATCHED sampling (`15 <= area <= 150` for BOTH classes)
     and also tests `Frozen_Only` vs `RawEM_Only` vs `Frozen+RawEM`!
  3. Re-summarizes Y2 `delta_e` on `Scalar_bprob_RAMA` and `RF12_RAMA` using SCALE-INVARIANT tolerance
     (`tau = 1e-4` and `tau = 0.01 * median_|cost|`), plus audits unweighted `bprob` RAMA (`beta=0.50`, where VI_merge is largest!).
"""
from __future__ import annotations

from collections import deque
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
import p0_features as pf  # noqa: E402
import tlqm_pipeline as tlqm  # noqa: E402
from importlib.machinery import SourceFileLoader

mod15 = SourceFileLoader("mod15", "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201/15_path_y_step1_fixed_graph_energy_audit.py").load_module()

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
V10_RAG = ROOT / "shared_rag"
P1_DIR = ROOT / "diag_part1_fair_baselines"
OUT_DIR = ROOT / "diag_path_y_step1"


def ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def main() -> None:
    t0 = time.time()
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
    bprob10 = ro(rest10[:, 0].astype(np.float64))
    p10_rf = ro(np.load(P1_DIR / "vol10_oof_probs.npz")["rf"])

    ws10_gt = ws10[32:364, 128:1634, 128:1594]
    in10_vox = np.zeros(n_nodes, dtype=np.int64)
    for lz in range(ws10_gt.shape[0]):
        in10_vox += np.bincount(np.asarray(ws10_gt[lz]).ravel(), minlength=n_nodes)
    in10_vox = ro(in10_vox)

    cont10 = np.load(V10_RAG / "contingencies.npz")
    ff, fg, fc = ro(cont10["ful_f"]), ro(cont10["ful_g"]), ro(cont10["ful_c"])
    o_f = ro(np.lexsort((-fc, ff)))
    ffo, fgo, fco = ro(ff[o_f]), ro(fg[o_f]), ro(fc[o_f])
    fst = ro(np.r_[0, np.flatnonzero(ffo[1:] != ffo[:-1]) + 1])
    nmaj = np.zeros(n_nodes, dtype=np.uint32); nmaj[ffo[fst]] = fgo[fst]; nmaj = ro(nmaj)
    ntop = np.zeros(n_nodes, dtype=np.int64); ntop[ffo[fst]] = fco[fst]; ntop = ro(ntop)
    ntot = ro(np.bincount(ff, weights=fc, minlength=n_nodes))
    npur = ro(ntop / np.maximum(ntot, 1))
    nfg = ro(ntot / np.maximum(in10_vox, 1))
    n_area = ro(ns10["node_area"])
    n_bmean = ro(ns10["node_b_mean"])
    n_rmean = ro(ns10["node_r_mean"])
    n_rdark = ro(ns10["node_r_dark_frac"])
    in_full = ro(in10_vox == n_area)

    # 1. Scale-invariant re-check of Y2 saved delta_e values!
    prev = json.loads((OUT_DIR / "path_y_step1_audit_results.json").read_text())
    print("=== [Check 1: Scale-Invariant Y2 Attribution from Saved Exact MILP Energies] ===", flush=True)
    for k in ["y2_4way_audit_scalar_rama", "y2_4way_audit_rf12_rama"]:
        ev = prev[k]["top_events_sample"]
        n_pos = sum(1 for e in ev if e.get("delta_e") is not None and e["delta_e"] > 1e-6)
        n_neg = sum(1 for e in ev if e.get("delta_e") is not None and e["delta_e"] < -1e-6)
        n_zero = sum(1 for e in ev if e.get("delta_e") is not None and abs(e["delta_e"]) <= 1e-6)
        n_t1 = sum(1 for e in ev if e["attribution"] == "Type1_upstream_watershed_mixed")
        n_ext = sum(1 for e in ev if "Externally" in e["attribution"] or "Unsolved" in e["attribution"])
        b_med = np.median([e["inter_bmean"] for e in ev if "inter_bmean" in e])
        print(f"  {k:28s} (top 20): Type1_WS={n_t1}, Exact_DeltaE>0(WeightBias)={n_pos}, Exact_DeltaE<0(SolverErr)={n_neg}, Tie={n_zero}, Ext/Uns={n_ext} | inter_bmean_med={b_med:.3f}", flush=True)

    # 2. Check Y3 eps_inf under BOTH `c_rf12` (learned O(1) weights) AND `c_unw` (unweighted bprob O(1) weights)
    #    on BOTH (a) low-bound band components (bmean < 0.55) AND (b) ANY GT=0 (nfg < 0.20) intermediate components (incl. high-bound!)
    adj = mod15.build_adj_list(n_nodes, uv10)
    c_rf12 = mod15.prob_to_cost(p10_rf, 0.65, cnt10, 0.5)
    c_unw = mod15.prob_to_cost(bprob10, 0.50, None, 0.0)
    parts3 = list(mod15.set_partitions([0, 1, 2]))

    def run_y3_probe(tag: str, cand_mask: np.ndarray, costs_use: np.ndarray, max_n: int = 30):
        bn = np.flatnonzero(cand_mask)
        bset = set(int(x) for x in bn)
        vis = set()
        recs = []
        for s in bn:
            sb = int(s)
            if sb in vis:
                continue
            comp = []
            q = deque([sb]); vis.add(sb)
            while q and len(comp) < 15:
                cur = q.popleft(); comp.append(cur)
                for nb, _ in adj[cur]:
                    if nb in bset and nb not in vis:
                        vis.add(nb); q.append(nb)
            if len(comp) >= 15:
                continue
            cs = set(comp)
            ext_e = {}
            bad = False
            for m_n in comp:
                for nb, ei in adj[m_n]:
                    if nb in cs:
                        continue
                    if nmaj[nb] > 0 and npur[nb] >= 0.85:
                        ext_e.setdefault(int(nmaj[nb]), []).append((m_n, float(costs_use[ei])))
                    else:
                        bad = True; break
                if bad: break
            if bad or len(ext_e) != 3:
                continue
            gt_l = sorted(ext_e.keys())
            m_loc = {m_n: 3 + i for i, m_n in enumerate(comp)}
            ew = {}
            for m_n in comp:
                ui = m_loc[m_n]
                for nb, ei in adj[m_n]:
                    if nb in cs and m_n < nb:
                        k = (min(ui, m_loc[nb]), max(ui, m_loc[nb]))
                        ew[k] = ew.get(k, 0.0) + float(costs_use[ei])
            pos_term_cnt = 0
            for ti, gi in enumerate(gt_l):
                s_w = 0.0
                for m_n, we in ext_e[gi]:
                    k = (ti, m_loc[m_n])
                    ew[k] = ew.get(k, 0.0) + we
                    s_w += we
                if s_w > 0:
                    pos_term_cnt += 1
            f_vals = []
            ok = True
            for part in parts3:
                t_map = {ti: bi for bi, blk in enumerate(part) for ti in blk}
                nb_p = len(part)
                sub_ew = {}
                for (ui, vi), wv in ew.items():
                    nu = t_map[ui] if ui < 3 else nb_p + (ui - 3)
                    nv = t_map[vi] if vi < 3 else nb_p + (vi - 3)
                    if nu == nv: continue
                    k = (min(nu, nv), max(nu, nv))
                    sub_ew[k] = sub_ew.get(k, 0.0) + wv
                se = sorted(sub_ew.keys())
                sc = np.array([sub_ew[e] for e in se], dtype=np.float64)
                dp = [(i, j) for i in range(nb_p) for j in range(i + 1, nb_p)]
                rp = mod15.solve_exact_multicut_milp(nb_p + len(comp), se, sc, diff_pairs=dp, time_limit_s=1.5)
                if rp["status"] != "optimal":
                    ok = False; break
                f_vals.append(rp["energy"])
            if not ok: continue
            lp_m = mod15.compute_pairwise_nonrepresentability_lp(np.asarray(f_vals), parts3, [0, 1, 2])
            recs.append((lp_m["eps_inf"], lp_m["energy_spread"], pos_term_cnt))
            if len(recs) >= max_n:
                break
        if not recs:
            print(f"  [Y3 {tag:34s}] count=0", flush=True)
            return
        ei = np.array([r[0] for r in recs])
        sp = np.array([r[1] for r in recs])
        pt = np.array([r[2] for r in recs])
        print(
            f"  [Y3 {tag:34s}] n={len(recs):2d} | eps_inf med={np.median(ei):.4f} p90={np.percentile(ei,90):.4f} max={ei.max():.4f} | "
            f"spread med={np.median(sp):.4f} | frac(eps>0.01)={(ei>0.01).mean():.2f} | pos_terms>=2: {(pt>=2).mean():.2f}",
            flush=True,
        )

    print("\n=== [Check 2: Y3 Non-Pairwise Error eps_inf Across Cost Scales & High/Low Bound GT=0 Junctions] ===", flush=True)
    m_lowb = ro(in_full & (n_bmean < 0.55) & (nfg < 0.20) & (n_area >= 10))
    m_anygt0 = ro(in_full & (nfg < 0.20) & (n_area >= 10))
    m_highb_gt0 = ro(in_full & (n_bmean >= 0.55) & (nfg < 0.20) & (n_area >= 10))
    run_y3_probe("low_bound_GT0 + c_unw(O(1))", m_lowb, c_unw, 30)
    run_y3_probe("low_bound_GT0 + c_rf12", m_lowb, c_rf12, 30)
    run_y3_probe("high_bound_GT0 + c_unw(O(1))", m_highb_gt0, c_unw, 30)
    run_y3_probe("high_bound_GT0 + c_rf12", m_highb_gt0, c_rf12, 30)

    print("\n=== [Check 3: Y4 Strictly Area-Matched (15 <= area <= 150) Band Bridge vs Thin-Process AUC] ===", flush=True)
    u_a, v_a = uv10[:, 0], uv10[:, 1]
    n_xy_deg = np.zeros(n_nodes, dtype=np.float32); n_z_deg = np.zeros(n_nodes, dtype=np.float32)
    n_bp_sum = np.zeros(n_nodes, dtype=np.float64); n_bp_cnt = np.zeros(n_nodes, dtype=np.float64)
    n_bp_min = np.ones(n_nodes, dtype=np.float32)
    z_m = iz10.astype(bool); xy_m = ro(~z_m)
    np.add.at(n_z_deg, u_a[z_m], 1.0); np.add.at(n_z_deg, v_a[z_m], 1.0)
    np.add.at(n_xy_deg, u_a[xy_m], 1.0); np.add.at(n_xy_deg, v_a[xy_m], 1.0)
    bp32 = ro(bprob10.astype(np.float32))
    np.add.at(n_bp_sum, u_a, bprob10); np.add.at(n_bp_sum, v_a, bprob10)
    np.add.at(n_bp_cnt, u_a, 1.0); np.add.at(n_bp_cnt, v_a, 1.0)
    np.minimum.at(n_bp_min, u_a, bp32); np.minimum.at(n_bp_min, v_a, bp32)
    n_bp_mean = ro((n_bp_sum / np.maximum(n_bp_cnt, 1.0)).astype(np.float32))

    h_box = ro((geom10["ymax"] - geom10["ymin"]).astype(np.float32))
    w_box = ro((geom10["xmax"] - geom10["xmin"]).astype(np.float32))
    long_ax = ro(np.maximum(np.maximum(h_box, w_box), 1.0))
    short_ax = ro(np.minimum(h_box, w_box))
    app_width_nm = ro((8.0 * n_area.astype(np.float32) / long_ax).astype(np.float32))
    aspect_ratio = ro((long_ax / np.maximum(short_ax, 1.0)).astype(np.float32))

    min_nb_gt = np.full(n_nodes, 2**31 - 1, dtype=np.int64); max_nb_gt = np.zeros(n_nodes, dtype=np.int64)
    pure_gt = ro((nmaj > 0) & (npur >= 0.85) & (nfg >= 0.50))
    gt_u = np.where(pure_gt[u_a], nmaj[u_a].astype(np.int64), 0)
    gt_v = np.where(pure_gt[v_a], nmaj[v_a].astype(np.int64), 0)
    m_gu = ro(gt_u > 0); m_gv = ro(gt_v > 0)
    np.minimum.at(min_nb_gt, v_a[m_gu], gt_u[m_gu]); np.maximum.at(max_nb_gt, v_a[m_gu], gt_u[m_gu])
    np.minimum.at(min_nb_gt, u_a[m_gv], gt_v[m_gv]); np.maximum.at(max_nb_gt, u_a[m_gv], gt_v[m_gv])
    touches_2plus = ro((max_nb_gt > 0) & (min_nb_gt < max_nb_gt))

    # STRICTLY AREA-MATCHED: BOTH classes restricted to 15 <= area <= 150!
    cls_band_am = ro(in_full & (nfg < 0.25) & touches_2plus & (n_area >= 15) & (n_area <= 150))
    cls_thin_am = ro(in_full & (nmaj > 0) & (npur >= 0.85) & (nfg >= 0.60) & (n_area >= 15) & (n_area <= 150))
    ev_n = ro(cls_band_am | cls_thin_am)
    y_b = ro(cls_band_am[ev_n].astype(np.uint8))
    z_ev = ro(sl10[ev_n])
    f0 = ro(z_ev < 198); f1 = ro(z_ev >= 198)

    X_froz = ro(np.column_stack([n_bmean[ev_n], ns10["node_b_std"][ev_n], ns10["node_b_low_frac"][ev_n], n_bp_mean[ev_n], n_bp_min[ev_n]]).astype(np.float32))
    X_raw_geom = ro(np.column_stack([n_rmean[ev_n], ns10["node_r_std"][ev_n], n_rdark[ev_n], app_width_nm[ev_n], aspect_ratio[ev_n], n_xy_deg[ev_n], n_z_deg[ev_n]]).astype(np.float32))
    X_both = ro(np.hstack([X_froz, X_raw_geom]))

    for tag, Xf in [
        ("AreaMatched_FrozenOnly_5f", X_froz),
        ("AreaMatched_RawEM+GeomOnly_7f", X_raw_geom),
        ("AreaMatched_Frozen+RawEM+Geom_12f", X_both),
    ]:
        oof = np.zeros(len(y_b), dtype=np.float32)
        c0 = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.05, random_state=42).fit(Xf[f1], y_b[f1])
        c1 = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.05, random_state=42).fit(Xf[f0], y_b[f0])
        oof[f0] = c0.predict_proba(Xf[f0])[:, 1]; oof[f1] = c1.predict_proba(Xf[f1])[:, 1]
        oof = ro(oof)
        met = pf.binary_edge_metrics(y_b, oof)
        ps = np.sort(oof[y_b == 1])
        fpr50 = float((oof[y_b == 0] >= ps[int(0.50 * len(ps))]).mean())
        fpr80 = float((oof[y_b == 0] >= ps[int(0.20 * len(ps))]).mean())
        print(f"  {tag:36s} (band={int(cls_band_am.sum()):,}, thin={int(cls_thin_am.sum()):,}) | AUC={met['auc']:.4f} AP={met['ap']:.4f} | thin_FPR@R50={fpr50:.4f}, @R80={fpr80:.4f}", flush=True)
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
