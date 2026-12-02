#!/usr/bin/env python3
"""Deep 30-second diagnostic on cached vol10 O/F/N features:
Answers 4 decisive questions:
  1. WHY did AUC=0.90 / AP=0.42 yield Env_meanG ~ 0.000-0.005?
     - Inspect the exact top-20 highest-scoring false merges (OOD unlabeled impure/glia? tiny area? real pure-GT diff-axon?).
  2. What happens under pair-level aggregation (area-weighted mean / median / max over contacts of (sa,sb))
     and minimum contact area (>=10, >=20 px) on the EXACT official B1-B8 Block-Mean VI (BaseCC = 0.3052)?
  3. What happens if ALL non-same-pure-GT contacts (including impure/background/glia) are included as negatives (y=0)
     instead of leaving them OOD unseen during training?
  4. High-VI-Impact Recall Audit: on the top-200 highest-VI-impact positive breaks (which hold ~80% of G_ref=0.1483),
     what are the exact scores, AUC, and AP of (1-RF12), O_full_out, F_region_iface, N_region_iface, and F_plus_O?
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
import p0_features as p0f  # noqa: E402

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
V10_RAG = ROOT / "shared_rag"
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


def eval_blocks(blocks: dict, b_names: list[str], nl: np.ndarray) -> dict[str, float]:
    ms = [eval_cont(*blocks[b], nl) for b in b_names]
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


def seg_gt_purity(n_seg: int, dense_s1: np.ndarray, f: np.ndarray, g: np.ndarray, c: np.ndarray):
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
    smaj = np.zeros(n_seg, dtype=np.int64)
    smax = np.zeros(n_seg, dtype=np.float64)
    smaj[us2[f2]] = ug2[f2]
    smax[us2[f2]] = uc2[f2]
    spur = ro(smax / np.maximum(tot, 1.0))
    spure = ro((tot >= 50) & (spur >= 0.85) & (smaj > 0))
    return ro(smaj), spure, ro(tot), spur


def fit_mlp(X_tr, y_tr, X_te, epochs=18, seed=42, w_tr=None):
    torch.manual_seed(seed)
    dev = torch.device("cuda:0")
    mu = X_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = X_tr.std(axis=0, dtype=np.float64).astype(np.float32)
    sd[sd < 1e-6] = 1.0
    Xtr = ((X_tr - mu) / sd).astype(np.float32)
    Xte = ((X_te - mu) / sd).astype(np.float32)
    d = Xtr.shape[1]
    m = nn.Sequential(nn.Linear(d, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1)).to(dev)
    xt = torch.from_numpy(np.ascontiguousarray(Xtr)).to(dev)
    yt = torch.from_numpy(np.ascontiguousarray(y_tr.astype(np.float32))).to(dev)
    wt = torch.from_numpy(np.ascontiguousarray(w_tr.astype(np.float32))).to(dev) if w_tr is not None else None
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    N = xt.shape[0]
    m.train()
    for _ in range(epochs):
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, 4096):
            idx = perm[i:i + 4096]
            opt.zero_grad(set_to_none=True)
            lv = loss_fn(m(xt[idx]).squeeze(-1), yt[idx])
            loss = (lv * wt[idx]).mean() if wt is not None else lv.mean()
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    out = np.empty(Xte.shape[0], dtype=np.float32)
    with torch.no_grad():
        for i in range(0, Xte.shape[0], 16384):
            out[i:i + 16384] = torch.sigmoid(m(torch.from_numpy(np.ascontiguousarray(Xte[i:i + 16384])).to(dev)).squeeze(-1)).cpu().numpy()
    return out


def main() -> None:
    t0 = time.time()
    cache = np.load(OUT_DIR / "vol10_zcontacts_same_window_ofn_cache.npz")
    sa = ro(cache["sa"]); sb = ro(cache["sb"])
    zc = ro(cache["zc"]); yc = ro(cache["yc"]); xc = ro(cache["xc"])
    area = ro(cache["area"]); fold_id = ro(cache["fold_id"])
    rf_cut = ro(cache["rf_pm"])  # CUT probability!
    rf_merge = ro(1.0 - rf_cut)  # MERGE probability!
    mu_A = ro(cache["mu_A"].astype(np.float32))
    mu_B = ro(cache["mu_B"].astype(np.float32))
    mu_I = ro(cache["mu_iface"].astype(np.float32))
    prob_A = ro(cache["prob_A"].astype(np.float32))
    prob_B = ro(cache["prob_B"].astype(np.float32))
    logit_A = ro(cache["logit_A"].astype(np.float32))
    logit_B = ro(cache["logit_B"].astype(np.float32))
    out_iface = ro(cache["out_iface"].astype(np.float32))
    vox_AB = ro(cache["vox_AB"])
    W = ro(cache["W_4x64"].astype(np.float64))

    _, _, Vt = np.linalg.svd(W, full_matrices=True)
    U_perp = ro(Vt[4:, :].T.copy())
    n_A = ro((mu_A.astype(np.float64) @ U_perp).astype(np.float32))
    n_B = ro((mu_B.astype(np.float64) @ U_perp).astype(np.float32))
    n_I = ro((mu_I.astype(np.float64) @ U_perp).astype(np.float32))

    dense_s1 = ro(np.load(OUT_DIR / "vol10_rf12_stage1_dense_cc.npy"))
    n_seg = int(dense_s1.max()) + 1
    ws10 = np.load(V10_RAG / "watershed.npy", mmap_mode="r")
    gt10 = np.load(V10_RAG / "gt_roi.npy", mmap_mode="r")
    ws10_gt = ws10[32:364, 128:1634, 128:1594]
    blocks = {
        b: build_cont(ws10_gt[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128],
                      gt10[z0 - 64:z1 - 64, y0 - 128:y1 - 128, x0 - 128:x1 - 128])
        for b, (z0, z1), (y0, y1), (x0, x1) in VOL10_BLOCKS
    }
    f0_bs = ["B1", "B2", "B3", "B4"]
    f1_bs = ["B5", "B6", "B7", "B8"]
    all_bs = f0_bs + f1_bs
    nl_base = ro(dense_s1.astype(np.uint64))
    b_f0 = eval_blocks(blocks, f0_bs, nl_base)
    b_f1 = eval_blocks(blocks, f1_bs, nl_base)
    b_all = eval_blocks(blocks, all_bs, nl_base)
    print(f"[BaseCC Official B1-B8] F0={b_f0['vi_total']:.4f}[S={b_f0['vi_split']:.4f},M={b_f0['vi_merge']:.4f}] | "
          f"F1={b_f1['vi_total']:.4f}[S={b_f1['vi_split']:.4f},M={b_f1['vi_merge']:.4f}] | All={b_all['vi_total']:.4f}", flush=True)

    cv = np.load(V10_RAG / "contingencies.npz")
    smaj_f0, spure_f0, svox_f0, spur_f0 = seg_gt_purity(n_seg, dense_s1, ro(cv["val_f"]), ro(cv["val_g"]), ro(cv["val_c"]))
    smaj_f1, spure_f1, svox_f1, spur_f1 = seg_gt_purity(n_seg, dense_s1, ro(cv["tst_f"]), ro(cv["tst_g"]), ro(cv["tst_c"]))

    valid = ro((vox_AB[:, 0] > 0) & (vox_AB[:, 1] > 0) & (out_iface[:, 18] > 0))
    m_pure_f0 = ro(valid & (fold_id == 0) & spure_f0[sa] & spure_f0[sb])
    m_pure_f1 = ro(valid & (fold_id == 1) & spure_f1[sa] & spure_f1[sb])
    y_f0 = ro((smaj_f0[sa] == smaj_f0[sb]).astype(np.int32))
    y_f1 = ro((smaj_f1[sa] == smaj_f1[sb]).astype(np.int32))

    # Positive = BOTH pure & same GT; ALL OTHER valid contacts = 0 (for "all_neg" regime vs "pure_only" regime!)
    y_allneg_f0 = ro((m_pure_f0 & (y_f0 == 1)).astype(np.int32))
    y_allneg_f1 = ro((m_pure_f1 & (y_f1 == 1)).astype(np.int32))

    out_ic = out_iface.copy()
    out_ic[:, 18] = np.log1p(np.maximum(out_ic[:, 18], 0.0))
    X_O = ro(np.concatenate([prob_A + prob_B, np.abs(prob_A - prob_B), logit_A + logit_B, np.abs(logit_A - logit_B), out_ic], axis=1).astype(np.float32))
    X_F = ro(np.concatenate([mu_A + mu_B, np.abs(mu_A - mu_B), mu_I], axis=1).astype(np.float32))
    X_N = ro(np.concatenate([n_A + n_B, np.abs(n_A - n_B), n_I], axis=1).astype(np.float32))
    X_FO = ro(np.concatenate([X_F, X_O], axis=1).astype(np.float32))

    # Compare 2 training regimes: (A) pure_only (17c), (B) all_valid_with_impure_as_neg (fixes OOD impure/glia!)
    for regime in ("pure_only", "all_valid_impure_as_neg"):
        print(f"\n================ REGIME: {regime} ================", flush=True)
        oof_map = {"1_minus_RF12": rf_merge, "C0_affz_mean": ro(out_iface[:, 0])}
        for name, Xm in [("O_full_out", X_O), ("F_region_iface", X_F), ("N_region_iface", X_N), ("F_plus_O", X_FO)]:
            oof = np.zeros(len(sa), dtype=np.float32)
            for test_f in (0, 1):
                tr_f = 1 - test_f
                if regime == "pure_only":
                    m_tr = m_pure_f0 if tr_f == 0 else m_pure_f1
                    y_tr = y_f0[m_tr] if tr_f == 0 else y_f1[m_tr]
                else:
                    m_tr = valid & (fold_id == tr_f)
                    y_tr = y_allneg_f0[m_tr] if tr_f == 0 else y_allneg_f1[m_tr]
                te_idx = np.flatnonzero(fold_id == test_f)
                oof[te_idx] = fit_mlp(Xm[m_tr], y_tr, Xm[te_idx], seed=42 + test_f)
            oof_map[name] = oof

        # Aggregate contact scores to UNIQUE (sa, sb) pairs per fold (area-weighted mean, max, sum_area)!
        for name, sc in oof_map.items():
            # 1) Top-200 FP audit on Fold 1 (where base split is huge: 0.3522!)
            f1_i = np.flatnonzero((fold_id == 1) & valid)
            top200 = f1_i[np.argsort(-sc[f1_i])[:200]]
            n_tp = int(np.sum(m_pure_f1[top200] & (y_f1[top200] == 1)))
            n_fp_pure = int(np.sum(m_pure_f1[top200] & (y_f1[top200] == 0)))
            n_fp_ood = int(np.sum(~m_pure_f1[top200]))

            # 2) Compute pair-level area-weighted mean score & sweep exact Official B1-B8 VI under dM <= 0.005!
            pair_env_f0 = pair_env_f1 = None
            max_env_f0 = max_env_f1 = None
            for tf, b_names, b_ref in ((0, f0_bs, b_f0), (1, f1_bs, b_f1)):
                fi = np.flatnonzero((fold_id == tf) & valid)
                pk = ro(sa[fi].astype(np.int64) * np.int64(n_seg) + sb[fi].astype(np.int64))
                o = ro(np.argsort(pk, kind="mergesort"))
                ks = ro(pk[o]); st = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
                uk = ro(ks[st])
                ua = ro((uk // np.int64(n_seg)).astype(np.int32))
                ub = ro((uk % np.int64(n_seg)).astype(np.int32))
                ar = ro(area[fi][o].astype(np.float64))
                so = ro(sc[fi][o].astype(np.float64))
                sum_a = ro(np.add.reduceat(ar, st))
                p_wmean = ro(np.add.reduceat(ar * so, st) / np.maximum(sum_a, 1.0))
                p_max = ro(np.maximum.reduceat(so, st))

                # Sweep top-K pairs by p_wmean (also with sum_a >= 20 filter!) and by p_max
                def best_sweep(pscore, mask_ok):
                    idx_ok = np.flatnonzero(mask_ok)
                    ord_p = idx_ok[np.argsort(-pscore[idx_ok])]
                    best_g, best_dM, best_k = 0.0, 0.0, 0
                    for K in (50, 100, 200, 350, 500, 750, 1000, 1500, 2000, 3000, 4500):
                        if K > len(ord_p):
                            break
                        sel = ord_p[:K]
                        nl = apply_uf(n_seg, dense_s1, ua[sel], ub[sel])
                        r = eval_blocks(blocks, b_names, nl)
                        g = b_ref["vi_total"] - r["vi_total"]
                        dM = r["vi_merge"] - b_ref["vi_merge"]
                        if dM <= 0.005 + 1e-9 and g > best_g:
                            best_g, best_dM, best_k = g, dM, K
                    return best_g, best_dM, best_k

                r_wm = best_sweep(p_wmean, sum_a >= 20.0)
                r_mx = best_sweep(p_max, np.ones(len(ua), dtype=bool))
                if tf == 0:
                    pair_env_f0, max_env_f0 = r_wm, r_mx
                else:
                    pair_env_f1, max_env_f1 = r_wm, r_mx

            # 3) Pair-level AUC/AP on ALL valid contacts (with impure as 0) AND on BIG-IMPACT positives (min_vox >= 20k)!
            m_big_f1 = valid & (fold_id == 1) & (np.minimum(svox_f1[sa], svox_f1[sb]) >= 20000) & (area >= 20)
            y_big_f1 = (m_pure_f1 & (y_f1 == 1))[m_big_f1].astype(np.int32)
            met_all = p0f.binary_edge_metrics(y_allneg_f1[valid & (fold_id == 1)], sc[valid & (fold_id == 1)])
            met_big = p0f.binary_edge_metrics(y_big_f1, sc[m_big_f1])
            mean_pair_g = 0.5 * (pair_env_f0[0] + pair_env_f1[0])
            mean_max_g = 0.5 * (max_env_f0[0] + max_env_f1[0])

            print(
                f"  [{name:15s}] Top200(F1): TP={n_tp:3d} FP_pure={n_fp_pure:3d} FP_OOD={n_fp_ood:3d} | "
                f"AllValid AP={met_all['ap']:.4f} | BigAxon(>=20k) AUC={met_big['auc']:.4f} AP={met_big['ap']:.4f} | "
                f"B1-B8 PairWMean(a>=20) EnvG={mean_pair_g:+.4f} (F0={pair_env_f0[0]:+.4f}@K={pair_env_f0[2]}, F1={pair_env_f1[0]:+.4f}@K={pair_env_f1[2]}) | "
                f"RawMax EnvG={mean_max_g:+.4f}",
                flush=True,
            )

            # For F_plus_O in all_valid regime, print the top-10 FP pairs on F1 so we SEE what's breaking precision!
            if regime == "all_valid_impure_as_neg" and name == "F_plus_O":
                fi = np.flatnonzero((fold_id == 1) & valid)
                pk = ro(sa[fi].astype(np.int64) * np.int64(n_seg) + sb[fi].astype(np.int64))
                o = ro(np.argsort(pk, kind="mergesort"))
                ks = ro(pk[o]); st = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
                uk = ro(ks[st]); ua = ro((uk // np.int64(n_seg)).astype(np.int32)); ub = ro((uk % np.int64(n_seg)).astype(np.int32))
                ar = ro(area[fi][o].astype(np.float64)); so = ro(sc[fi][o].astype(np.float64))
                sum_a = ro(np.add.reduceat(ar, st))
                p_wmean = ro(np.add.reduceat(ar * so, st) / np.maximum(sum_a, 1.0))
                ord_p = np.argsort(-p_wmean)
                print("    --- Top-15 highest-scored PAIRS (p_wmean, Fold 1) for F_plus_O ---", flush=True)
                for rank, pi in enumerate(ord_p[:15]):
                    a_i, b_i = int(ua[pi]), int(ub[pi])
                    same = (smaj_f1[a_i] == smaj_f1[b_i]) and spure_f1[a_i] and spure_f1[b_i]
                    print(f"      #{rank+1:2d}: pair=({a_i},{b_i}) p={p_wmean[pi]:.4f} sumA={sum_a[pi]:.0f} "
                          f"same_pure={same} gt=({smaj_f1[a_i]},{smaj_f1[b_i]}) pur=({spur_f1[a_i]:.2f},{spur_f1[b_i]:.2f}) "
                          f"vox=({svox_f1[a_i]:.0f},{svox_f1[b_i]:.0f})", flush=True)

    print(f"\n[DONE 17d in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
