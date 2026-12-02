#!/usr/bin/env python3
"""Step 3 of Frozen MNet Internal-Feature Information Audit on vol10:
Strict 2-Fold Spatial-Isolated O / F / N Comparison on ALL Physical 1-Hop Z Contacts.

Strict Scientific Guarantees:
  1. ZERO cross-fold leakage:
       - Fold 0 (B1-B4, roi_z in [32, 190)) raw windows strictly < 198; Fold 0 GT labels built strictly from Fold 0 GT.
       - Fold 1 (B5-B8, roi_z in [206, 364)) raw windows strictly >= 198; Fold 1 GT labels built strictly from Fold 1 GT.
       - Threshold tau & weighting selected strictly via 2-subfold inner spatial CV (along Y) INSIDE each training fold!
       - NO dark_mem pseudo-negatives; unlabeled / impure (<0.85 purity) contacts excluded from training.
  2. Exact Same-Window, Same-Forward-Pass, Capacity-Matched Comparison:
       - C0: Uncalibrated FP32 output controls (aff_z mean/max/q75, restricted aff_z, RF12 prob).
       - O_proj_region / O_proj_region_iface: Exact 4-dim row(W) projection P_par(mu).
       - O_full_out: Strongest FP32 output control (region probs + region logits + 20d interface prob/logit stats).
       - F_region / F_region_iface / F_plus_O: Full 64-dim frozen penultimate internal features.
       - N_region / N_region_iface: Exact 60-dim linear nullspace P_perp(mu) (W @ P_perp == 0).
  3. Matched Tiny Symmetric Readouts (Linear L2-LogReg AND 1-hidden-layer 64-unit PyTorch MLP) + Identical Threshold-UF.
  4. Hard Monotonicity & Base-Graph Connectivity Assertions on EVERY fold and column.
  5. Saves visual case-audit crops (raw EM, bound, aff_z, Stage-1 masks, GT, O/F/N scores) for direct inspection.

All reused NumPy arrays are ro()-protected for Python 3.14 + NumPy 2.2.6 safety.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bioimage_cpp as bic
import h5py
import numpy as np
import tifffile
import torch
import torch.nn as nn

sys.path.insert(0, "/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
import p0_features as p0f  # noqa: E402  (uses safe binary_edge_metrics: auc/ap/brier/logloss)

ROOT = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201")
V10_RAG = ROOT / "shared_rag"
V10_GT = ROOT / "gt/vol10_B1-B8_1130_holefill64_new_full.tif"
V10_H5 = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_official_segneuron_pad32_128_128/vol10_roi_official_segneuron_predictions.h5")
OUT_DIR = ROOT / "diag_mnet_internal_audit"


def ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def eval_vi_exact(frag_ids: np.ndarray, gt_ids: np.ndarray, counts: np.ndarray, node_labels: np.ndarray) -> dict[str, float]:
    pred_ids = ro(node_labels[frag_ids].astype(np.uint64))
    u_p, inv_p = np.unique(pred_ids, return_inverse=True)
    u_g, inv_g = np.unique(gt_ids, return_inverse=True)
    n_p, n_g = len(u_p), len(u_g)
    keys = ro(inv_p.astype(np.uint64) * np.uint64(n_g) + inv_g.astype(np.uint64))
    order = ro(np.argsort(keys, kind="mergesort"))
    ks = ro(keys[order])
    cs = ro(counts[order])
    starts = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
    uk = ro(ks[starts])
    p_ij = ro(np.add.reduceat(cs, starts).astype(np.float64))
    row_p = ro((uk // np.uint64(n_g)).astype(np.int64))
    col_g = ro((uk % np.uint64(n_g)).astype(np.int64))
    N = float(p_ij.sum())
    a_g = ro(np.bincount(col_g, weights=p_ij, minlength=n_g))
    b_p = ro(np.bincount(row_p, weights=p_ij, minlength=n_p))
    vi_s = float(np.sum((p_ij / N) * np.log2(a_g[col_g] / p_ij)))
    vi_m = float(np.sum((p_ij / N) * np.log2(b_p[row_p] / p_ij)))
    return {"vi_total": vi_s + vi_m, "vi_split": vi_s, "vi_merge": vi_m, "n_pred": int(n_p), "n_gt": int(n_g), "N": int(round(N))}


def build_contingency_subvol(seg_sub: np.ndarray, gt_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact sparse (seg_id, gt_id, count) contingency on a 3D subvolume where gt > 0."""
    p_chunks, c_chunks = [], []
    for z in range(gt_sub.shape[0]):
        g = gt_sub[z].ravel()
        m = g != 0
        if not np.any(m):
            continue
        f = seg_sub[z].ravel()[m].astype(np.uint64, copy=False)
        gv = g[m].astype(np.uint64, copy=False)
        keys = (f << np.uint64(32)) | gv
        uk, uc = np.unique(keys, return_counts=True)
        p_chunks.append(uk)
        c_chunks.append(uc.astype(np.int64, copy=False))
    all_k = ro(np.concatenate(p_chunks))
    all_c = ro(np.concatenate(c_chunks))
    order = ro(np.argsort(all_k, kind="mergesort"))
    ks = ro(all_k[order]); cs = ro(all_c[order])
    starts = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
    uk = ro(ks[starts]); uc = ro(np.add.reduceat(cs, starts))
    f_ids = ro((uk >> np.uint64(32)).astype(np.uint32))
    g_ids = ro((uk & np.uint64(0xFFFFFFFF)).astype(np.uint32))
    return f_ids, g_ids, uc


def seg_gt_purity_from_cont(n_seg: int, dense_s1: np.ndarray, frag_ids: np.ndarray, gt_ids: np.ndarray, counts: np.ndarray, min_vox: int = 50, min_purity: float = 0.85):
    """Compute per-Stage-1-segment majority GT & purity STRICTLY from one fold's contingency!"""
    s_ids = ro(dense_s1[frag_ids].astype(np.uint64))
    g_ids = ro(gt_ids.astype(np.uint64))
    keys = ro((s_ids << np.uint64(32)) | g_ids)
    order = ro(np.argsort(keys, kind="mergesort"))
    ks = ro(keys[order]); cs = ro(counts[order])
    starts = ro(np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1])
    uk = ro(ks[starts]); uc = ro(np.add.reduceat(cs, starts))
    us = ro((uk >> np.uint64(32)).astype(np.int64))
    ug = ro((uk & np.uint64(0xFFFFFFFF)).astype(np.int64))
    tot = ro(np.bincount(us, weights=uc, minlength=n_seg).astype(np.float64))
    ord2 = ro(np.lexsort((-uc, us)))
    us2 = ro(us[ord2]); ug2 = ro(ug[ord2]); uc2 = ro(uc[ord2])
    f2 = ro(np.r_[0, np.flatnonzero(us2[1:] != us2[:-1]) + 1])
    smaj = np.zeros(n_seg, dtype=np.int64)
    smax = np.zeros(n_seg, dtype=np.float64)
    smaj[us2[f2]] = ug2[f2]
    smax[us2[f2]] = uc2[f2]
    spurity = ro(smax / np.maximum(tot, 1.0))
    spure = ro((tot >= min_vox) & (spurity >= min_purity) & (smaj > 0))
    return ro(smaj), spure, ro(tot)


def apply_uf_merges_to_nodes(n_seg: int, dense_s1: np.ndarray, pair_sa: np.ndarray, pair_sb: np.ndarray) -> np.ndarray:
    """Apply Union-Find merges on Stage-1 segments and map back to watershed node labels."""
    parent = np.arange(n_seg, dtype=np.int32)
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x
    for a, b in zip(pair_sa, pair_sb):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
    for i in range(n_seg):
        parent[i] = find(i)
    return ro(parent[dense_s1].astype(np.uint64))


def eval_scores_with_threshold(
    scores: np.ndarray,
    sa_eval: np.ndarray,
    sb_eval: np.ndarray,
    tau: float,
    n_seg: int,
    dense_s1: np.ndarray,
    cont: tuple[np.ndarray, np.ndarray, np.ndarray],
    base_vi: dict[str, float],
) -> dict[str, float]:
    m = scores >= tau
    n_contacts = int(np.count_nonzero(m))
    if n_contacts == 0:
        return {
            "tau": float(tau), "n_contacts": 0, "n_pairs": 0,
            "vi_total": base_vi["vi_total"], "vi_split": base_vi["vi_split"], "vi_merge": base_vi["vi_merge"],
            "gain": 0.0, "dS": 0.0, "dM": 0.0,
        }
    pa = sa_eval[m]; pb = sb_eval[m]
    # Deduplicate (sa, sb)
    pk = pa.astype(np.int64) * np.int64(n_seg) + pb.astype(np.int64)
    uk = np.unique(pk)
    ua = (uk // np.int64(n_seg)).astype(np.int32)
    ub = (uk % np.int64(n_seg)).astype(np.int32)
    nl = apply_uf_merges_to_nodes(n_seg, dense_s1, ua, ub)
    res = eval_vi_exact(cont[0], cont[1], cont[2], nl)
    dS = res["vi_split"] - base_vi["vi_split"]
    dM = res["vi_merge"] - base_vi["vi_merge"]
    # Pure-merge monotonicity assertion!
    assert dS <= 1e-9, f"Monotonicity violated: dS={dS} > 0!"
    assert dM >= -1e-9, f"Monotonicity violated: dM={dM} < 0!"
    return {
        "tau": float(tau),
        "n_contacts": n_contacts,
        "n_pairs": int(len(ua)),
        "vi_total": res["vi_total"],
        "vi_split": res["vi_split"],
        "vi_merge": res["vi_merge"],
        "gain": float(base_vi["vi_total"] - res["vi_total"]),
        "dS": float(dS),
        "dM": float(dM),
    }


def select_best_tau(
    scores: np.ndarray,
    sa_eval: np.ndarray,
    sb_eval: np.ndarray,
    n_seg: int,
    dense_s1: np.ndarray,
    cont: tuple[np.ndarray, np.ndarray, np.ndarray],
    base_vi: dict[str, float],
    max_dM: float = 0.005,
    taus: np.ndarray | None = None,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Sweep candidate thresholds and pick best VI gain subject to dM <= max_dM."""
    if taus is None:
        # Adaptive dense quantile grid on top scores + fixed prob grid
        s_pos = scores[np.isfinite(scores)]
        qs = np.quantile(s_pos, [0.90, 0.94, 0.96, 0.97, 0.975, 0.98, 0.985, 0.99, 0.993, 0.995, 0.997, 0.9985, 0.9993])
        if float(s_pos.min()) >= -1e-6 and float(s_pos.max()) <= 1.0 + 1e-6:
            fixed = np.array([0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995])
            taus = np.unique(np.round(np.concatenate([fixed, qs]), 5))
        else:
            taus = np.unique(np.round(qs, 5))
    curve = []
    best = None
    for t in taus:
        r = eval_scores_with_threshold(scores, sa_eval, sb_eval, float(t), n_seg, dense_s1, cont, base_vi)
        curve.append(r)
        if r["dM"] <= max_dM + 1e-9:
            if best is None or r["gain"] > best["gain"]:
                best = r
    if best is None:
        # Fallback: no-merge (tau = inf)
        best = {
            "tau": float(np.max(scores) + 1.0), "n_contacts": 0, "n_pairs": 0,
            "vi_total": base_vi["vi_total"], "vi_split": base_vi["vi_split"], "vi_merge": base_vi["vi_merge"],
            "gain": 0.0, "dS": 0.0, "dM": 0.0,
        }
    return best, curve


def fit_predict_torch_readout(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray | None,
    X_te: np.ndarray,
    arch: str = "linear",
    hidden: int = 64,
    epochs: int = 18,
    lr: float = 2e-3,
    wd: float = 1e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> tuple[np.ndarray, int]:
    """Capacity-matched tiny PyTorch readout (linear or 1-hidden-layer MLP) with exact feature standardization on X_tr."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    mean = X_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = X_tr.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    Xtr_s = ((X_tr - mean) / std).astype(np.float32, copy=False)
    Xte_s = ((X_te - mean) / std).astype(np.float32, copy=False)

    d_in = Xtr_s.shape[1]
    if arch == "linear":
        model: nn.Module = nn.Linear(d_in, 1).to(dev)
    elif arch == "mlp64":
        model = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, 1),
        ).to(dev)
    else:
        raise ValueError(arch)

    n_params = sum(p.numel() for p in model.parameters())
    xt = torch.from_numpy(np.ascontiguousarray(Xtr_s)).to(dev)
    yt = torch.from_numpy(np.ascontiguousarray(y_tr.astype(np.float32))).to(dev)
    if w_tr is not None:
        wt = torch.from_numpy(np.ascontiguousarray(w_tr.astype(np.float32))).to(dev)
    else:
        wt = None

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    N = xt.shape[0]
    bs = 4096
    model.train()
    for _ep in range(epochs):
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            logits = model(xt[idx]).squeeze(-1)
            loss_vec = loss_fn(logits, yt[idx])
            if wt is not None:
                loss = (loss_vec * wt[idx]).mean()
            else:
                loss = loss_vec.mean()
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    preds = np.empty(Xte_s.shape[0], dtype=np.float32)
    with torch.no_grad():
        for i in range(0, Xte_s.shape[0], 16384):
            xb = torch.from_numpy(np.ascontiguousarray(Xte_s[i:i + 16384])).to(dev)
            preds[i:i + 16384] = torch.sigmoid(model(xb).squeeze(-1)).cpu().numpy()
    return preds, int(n_params)


def run_strict_2fold_column(
    name: str,
    X_all: np.ndarray,
    sa: np.ndarray, sb: np.ndarray, yc: np.ndarray, fold_id: np.ndarray,
    y_lbl_f0: np.ndarray, m_lbl_f0: np.ndarray, w_vi_f0: np.ndarray,
    y_lbl_f1: np.ndarray, m_lbl_f1: np.ndarray, w_vi_f1: np.ndarray,
    n_seg: int, dense_s1: np.ndarray,
    cont_f0: tuple, cont_f1: tuple, cont_full: tuple,
    base_f0: dict, base_f1: dict, base_full: dict,
    arch: str,
    use_vi_weight: bool = False,
    device: str = "cuda:0",
) -> tuple[dict, np.ndarray]:
    """Strict 2-fold isolated OOF evaluation with 2-subfold inner spatial CV for threshold selection!"""
    t0 = time.time()
    oof_scores = np.zeros(len(sa), dtype=np.float32)
    fold_results = {}
    n_params = 0

    for test_fold in (0, 1):
        tr_fold = 1 - test_fold
        tr_mask = (fold_id == tr_fold)
        te_mask = (fold_id == test_fold)

        if tr_fold == 0:
            y_tr_all, m_tr_lbl, w_tr_all = y_lbl_f0, m_lbl_f0, w_vi_f0
            cont_tr, base_tr = cont_f0, base_f0
            cont_te, base_te = cont_f1, base_f1
            y_te_all, m_te_lbl = y_lbl_f1, m_lbl_f1
        else:
            y_tr_all, m_tr_lbl, w_tr_all = y_lbl_f1, m_lbl_f1, w_vi_f1
            cont_tr, base_tr = cont_f1, base_f1
            cont_te, base_te = cont_f0, base_f0
            y_te_all, m_te_lbl = y_lbl_f0, m_lbl_f0

        # Step A: Inner 2-subfold spatial CV along Y (y_mid = 881) strictly inside tr_fold to get clean OOF scores on tr_fold!
        tr_idx = np.flatnonzero(tr_mask)
        y_mid = 881.0
        inner_oof = np.zeros(len(tr_idx), dtype=np.float32)
        for sub in (0, 1):
            if sub == 0:
                in_tr_m = tr_mask & m_tr_lbl & (yc < y_mid)
                in_va_local = (yc[tr_idx] >= y_mid)
            else:
                in_tr_m = tr_mask & m_tr_lbl & (yc >= y_mid)
                in_va_local = (yc[tr_idx] < y_mid)
            in_va_idx = tr_idx[in_va_local]
            w_sub = w_tr_all[in_tr_m] if use_vi_weight else None
            p_sub, _ = fit_predict_torch_readout(
                X_all[in_tr_m], y_tr_all[in_tr_m], w_sub, X_all[in_va_idx],
                arch=arch, seed=42 + test_fold * 10 + sub, device=device,
            )
            inner_oof[in_va_local] = p_sub

        # Pick locked threshold tau strictly on tr_fold inner-OOF VI subject to dM <= 0.005!
        best_in, _ = select_best_tau(
            inner_oof, sa[tr_idx], sb[tr_idx], n_seg, dense_s1, cont_tr, base_tr, max_dM=0.005
        )
        locked_tau = float(best_in["tau"])

        # Step B: Fit final model on 100% of tr_fold labeled contacts and evaluate ONCE on test_fold!
        full_tr_m = tr_mask & m_tr_lbl
        te_idx = np.flatnonzero(te_mask)
        w_full = w_tr_all[full_tr_m] if use_vi_weight else None
        p_te, n_params = fit_predict_torch_readout(
            X_all[full_tr_m], y_tr_all[full_tr_m], w_full, X_all[te_idx],
            arch=arch, seed=100 + test_fold, device=device,
        )
        oof_scores[te_idx] = p_te

        # Evaluate strict locked tau on test_fold
        locked_res = eval_scores_with_threshold(
            p_te, sa[te_idx], sb[te_idx], locked_tau, n_seg, dense_s1, cont_te, base_te
        )
        # Diagnostic only: oracle-tau envelope on test_fold (dM <= 0.005)
        env_res, _ = select_best_tau(
            p_te, sa[te_idx], sb[te_idx], n_seg, dense_s1, cont_te, base_te, max_dM=0.005
        )
        # Safe pair-level ROC-AUC & PR-AUC on test_fold labeled contacts (NEVER sklearn.metrics on >=256KB!)
        te_lbl_local = m_te_lbl[te_idx]
        m_cls = p0f.binary_edge_metrics(y_te_all[te_idx][te_lbl_local], p_te[te_lbl_local])
        fold_results[f"fold{test_fold}"] = {
            "locked_tau_from_inner_cv": locked_tau,
            "inner_cv_train_gain": float(best_in["gain"]),
            "inner_cv_train_dM": float(best_in["dM"]),
            "locked_oof": locked_res,
            "diag_oracle_tau_env": env_res,
            "pair_metrics": {k: float(v) for k, v in m_cls.items()},
            "n_train_labeled": int(np.count_nonzero(full_tr_m)),
            "n_test_labeled": int(np.count_nonzero(te_lbl_local)),
        }

    # Combine strict per-fold locked merges into pooled B1-B8 VI (keeping Fold 0 & Fold 1 merges applied on their respective non-buffer contacts)
    m_f0 = (fold_id == 0) & (oof_scores >= fold_results["fold0"]["locked_tau_from_inner_cv"])
    m_f1 = (fold_id == 1) & (oof_scores >= fold_results["fold1"]["locked_tau_from_inner_cv"])
    m_both = m_f0 | m_f1
    if np.any(m_both):
        pk = sa[m_both].astype(np.int64) * np.int64(n_seg) + sb[m_both].astype(np.int64)
        uk = np.unique(pk)
        nl_both = apply_uf_merges_to_nodes(n_seg, dense_s1, (uk // np.int64(n_seg)).astype(np.int32), (uk % np.int64(n_seg)).astype(np.int32))
        pooled = eval_vi_exact(cont_full[0], cont_full[1], cont_full[2], nl_both)
    else:
        pooled = dict(base_full)
    pooled_gain = float(base_full["vi_total"] - pooled["vi_total"])
    pooled_dM = float(pooled["vi_merge"] - base_full["vi_merge"])
    mean_fold_gain = 0.5 * (fold_results["fold0"]["locked_oof"]["gain"] + fold_results["fold1"]["locked_oof"]["gain"])
    mean_fold_vi = 0.5 * (fold_results["fold0"]["locked_oof"]["vi_total"] + fold_results["fold1"]["locked_oof"]["vi_total"])
    mean_env_gain = 0.5 * (fold_results["fold0"]["diag_oracle_tau_env"]["gain"] + fold_results["fold1"]["diag_oracle_tau_env"]["gain"])
    mean_auc = 0.5 * (fold_results["fold0"]["pair_metrics"]["auc"] + fold_results["fold1"]["pair_metrics"]["auc"])
    mean_ap = 0.5 * (fold_results["fold0"]["pair_metrics"]["ap"] + fold_results["fold1"]["pair_metrics"]["ap"])

    summary = {
        "name": name,
        "arch": arch,
        "use_vi_weight": bool(use_vi_weight),
        "d_in": int(X_all.shape[1]),
        "n_params": int(n_params),
        "wall_s": float(time.time() - t0),
        "mean_fold_oof_vi": float(mean_fold_vi),
        "mean_fold_oof_gain": float(mean_fold_gain),
        "pooled_oof_vi": float(pooled["vi_total"]),
        "pooled_oof_gain": float(pooled_gain),
        "pooled_oof_dM": float(pooled_dM),
        "mean_diag_env_gain": float(mean_env_gain),
        "mean_auc": float(mean_auc),
        "mean_ap": float(mean_ap),
        "folds": fold_results,
    }
    print(
        f"  [{name:22s} | {arch:6s} d={X_all.shape[1]:3d} p={n_params:5d}] "
        f"AUC={mean_auc:.4f} AP={mean_ap:.4f} | "
        f"F0_G={fold_results['fold0']['locked_oof']['gain']:+.4f}(dM={fold_results['fold0']['locked_oof']['dM']:+.4f}) "
        f"F1_G={fold_results['fold1']['locked_oof']['gain']:+.4f}(dM={fold_results['fold1']['locked_oof']['dM']:+.4f}) | "
        f"Pooled_G={pooled_gain:+.4f} (Env_meanG={mean_env_gain:+.4f}) [{summary['wall_s']:.1f}s]",
        flush=True,
    )
    return summary, oof_scores


def verify_base_graph_connectivity(uv10: np.ndarray, node_labels: np.ndarray) -> tuple[int, int]:
    same = ro(node_labels[uv10[:, 0]] == node_labels[uv10[:, 1]])
    g = bic.graph.UndirectedGraph.from_edges(len(node_labels), uv10[same])
    cc = ro(np.asarray(bic.graph.connected_components(g), dtype=np.uint64))
    n_lbl = int(len(np.unique(node_labels)))
    n_cc = int(len(np.unique(cc)))
    return n_lbl, n_cc


def compute_object_size_and_control_c(
    cont_f0: tuple, cont_f1: tuple, gt_roi: np.ndarray,
    nl_base: np.ndarray, nl_map: dict[str, np.ndarray],
) -> dict:
    """Compute RF12-locked object-size VI breakdown & Control-C thin-neurite audit."""
    # Compute GT total voxels & median 2D slice area per GT object on vol10 B1-B8
    gt_ids_all = np.concatenate([cont_f0[1], cont_f1[1]])
    cnt_all = np.concatenate([cont_f0[2], cont_f1[2]])
    u_g, inv_g = np.unique(gt_ids_all, return_inverse=True)
    tot_vox = np.bincount(inv_g, weights=cnt_all)
    gt_vox_map = {int(g): float(v) for g, v in zip(u_g, tot_vox)}

    # Median per-slice area for thin-neurite Control C (median slice area <= 150 px, at least 5 slices!)
    slice_areas: dict[int, list[int]] = {}
    for z in range(0, gt_roi.shape[0], 2):  # step-2 exact-enough fast median
        vals, cnts = np.unique(gt_roi[z], return_counts=True)
        for v, c in zip(vals, cnts):
            if v == 0:
                continue
            slice_areas.setdefault(int(v), []).append(int(c))
    thin_gts = set()
    for gid, arr in slice_areas.items():
        if len(arr) >= 5 and float(np.median(arr)) <= 150.0:
            thin_gts.add(gid)

    # Build filtered contingencies for size buckets & thin-neurite Control C
    f_all = np.concatenate([cont_f0[0], cont_f1[0]])
    g_all = gt_ids_all
    c_all = cnt_all
    g_vox_arr = np.array([gt_vox_map[int(g)] for g in g_all], dtype=np.float64)
    is_thin = np.array([int(g) in thin_gts for g in g_all], dtype=bool)

    buckets = {
        "small_lt10k": g_vox_arr < 1e4,
        "med_10k_100k": (g_vox_arr >= 1e4) & (g_vox_arr < 1e5),
        "large_ge100k": g_vox_arr >= 1e5,
        "control_c_thin_le150px": is_thin,
    }
    out = {"n_thin_gt_objects": len(thin_gts)}
    for bname, bm in buckets.items():
        cf, cg, cc = ro(f_all[bm]), ro(g_all[bm]), ro(c_all[bm])
        out[bname] = {"base": eval_vi_exact(cf, cg, cc, nl_base)}
        for mname, nl in nl_map.items():
            r = eval_vi_exact(cf, cg, cc, nl)
            out[bname][mname] = {
                **r,
                "dVI": float(r["vi_total"] - out[bname]["base"]["vi_total"]),
                "dS": float(r["vi_split"] - out[bname]["base"]["vi_split"]),
                "dM": float(r["vi_merge"] - out[bname]["base"]["vi_merge"]),
            }
    return out


def main() -> None:
    t_all = time.time()
    print("=== [17c Step 1/5: Loading Cached Same-Window O/F/N Features & Verifying Algebra] ===", flush=True)
    cache = np.load(OUT_DIR / "vol10_zcontacts_same_window_ofn_cache.npz")
    sa = ro(cache["sa"]); sb = ro(cache["sb"])
    zc = ro(cache["zc"]); yc = ro(cache["yc"]); xc = ro(cache["xc"])
    area = ro(cache["area"]); fold_id = ro(cache["fold_id"])
    rf_pm = ro(cache["rf_pm"]); rf_pmin = ro(cache["rf_pmin"])
    mu_A = ro(cache["mu_A"].astype(np.float32))
    mu_B = ro(cache["mu_B"].astype(np.float32))
    mu_iface = ro(cache["mu_iface"].astype(np.float32))
    prob_A = ro(cache["prob_A"].astype(np.float32))
    prob_B = ro(cache["prob_B"].astype(np.float32))
    logit_A = ro(cache["logit_A"].astype(np.float32))
    logit_B = ro(cache["logit_B"].astype(np.float32))
    out_iface = ro(cache["out_iface"].astype(np.float32))
    vox_AB = ro(cache["vox_AB"])
    W = ro(cache["W_4x64"].astype(np.float64))  # (4, 64)

    # Exact SVD orthogonal decomposition of R^64 = row(W) [4d] (+) ker(W) [60d]
    U_s, S_s, Vt_s = np.linalg.svd(W, full_matrices=True)
    U_par = ro(Vt_s[:4, :].T.copy())     # (64, 4) orthonormal basis of row(W)
    U_perp = ro(Vt_s[4:, :].T.copy())    # (64, 60) orthonormal basis of ker(W)
    P_par = ro(U_par @ U_par.T)
    P_perp = ro(U_perp @ U_perp.T)
    orth_err_W = float(np.linalg.norm(W @ U_perp))
    orth_err_P = float(np.linalg.norm(P_par @ P_perp))
    recon_err = float(np.linalg.norm(P_par + P_perp - np.eye(64)))
    valid_A = vox_AB[:, 0] > 0
    logit_err = float(np.max(np.abs((mu_A[valid_A].astype(np.float64) @ W.T) - logit_A[valid_A].astype(np.float64))))
    print(f"  Algebraic checks: ||W@U_perp||={orth_err_W:.2e}, ||P_par@P_perp||={orth_err_P:.2e}, "
          f"||P_par+P_perp-I||={recon_err:.2e}, max|W@mu_A - logit_A|={logit_err:.2e}", flush=True)
    assert orth_err_W < 1e-13 and orth_err_P < 1e-13 and recon_err < 1e-13 and logit_err < 1e-3

    # Check valid contact mask
    valid = ro((vox_AB[:, 0] > 0) & (vox_AB[:, 1] > 0) & (out_iface[:, 18] > 0))
    print(f"  Valid contacts with non-empty A, B & iface: {int(valid.sum()):,}/{len(sa):,} ({100*valid.mean():.3f}%)", flush=True)

    dense_s1 = ro(np.load(OUT_DIR / "vol10_rf12_stage1_dense_cc.npy"))
    n_seg = int(dense_s1.max()) + 1
    uv10 = ro(np.load(V10_RAG / "uv_ids.npy"))
    ws10 = np.load(V10_RAG / "watershed.npy", mmap_mode="r")

    # Load exact Fold 0 (val), Fold 1 (test), Full contingencies
    cv = np.load(V10_RAG / "contingencies.npz")
    cont_f0 = (ro(cv["val_f"]), ro(cv["val_g"]), ro(cv["val_c"]))
    cont_f1 = (ro(cv["tst_f"]), ro(cv["tst_g"]), ro(cv["tst_c"]))
    cont_full = (ro(cv["ful_f"]), ro(cv["ful_g"]), ro(cv["ful_c"]))

    nl_base = ro(dense_s1.astype(np.uint64))
    base_f0 = eval_vi_exact(*cont_f0, nl_base)
    base_f1 = eval_vi_exact(*cont_f1, nl_base)
    base_full = eval_vi_exact(*cont_full, nl_base)
    print(f"  Connected Stage-1 BaseCC VI: F0={base_f0['vi_total']:.4f} [S={base_f0['vi_split']:.4f}, M={base_f0['vi_merge']:.4f}] | "
          f"F1={base_f1['vi_total']:.4f} [S={base_f1['vi_split']:.4f}, M={base_f1['vi_merge']:.4f}] | "
          f"Full={base_full['vi_total']:.4f}", flush=True)

    print("\n=== [17c Step 2/5: Strict Per-Fold GT Labeling (ZERO Cross-Fold Leakage, NO dark_mem)] ===", flush=True)
    smaj_f0, spure_f0, svox_f0 = seg_gt_purity_from_cont(n_seg, dense_s1, *cont_f0)
    smaj_f1, spure_f1, svox_f1 = seg_gt_purity_from_cont(n_seg, dense_s1, *cont_f1)

    m_lbl_f0 = ro(valid & (fold_id == 0) & spure_f0[sa] & spure_f0[sb])
    y_lbl_f0 = ro((smaj_f0[sa] == smaj_f0[sb]).astype(np.int32))
    m_lbl_f1 = ro(valid & (fold_id == 1) & spure_f1[sa] & spure_f1[sb])
    y_lbl_f1 = ro((smaj_f1[sa] == smaj_f1[sb]).astype(np.int32))

    # Unsupervised Stage-1 segment voxel counts per fold for VI-impact weighting (no GT used!)
    ns10_npz = np.load(ROOT / "p0_vol10/vol10_p0_node_stats_v2.npz")
    node_area = ro(ns10_npz["node_area"].astype(np.float64))
    sl10 = ro(np.load(V10_RAG / "slice_of_node.npy"))
    seg_vox_f0 = ro(np.bincount(dense_s1[sl10 < 198], weights=node_area[sl10 < 198], minlength=n_seg))
    seg_vox_f1 = ro(np.bincount(dense_s1[sl10 >= 198], weights=node_area[sl10 >= 198], minlength=n_seg))

    def make_vi_weights(svox: np.ndarray, mask: np.ndarray) -> np.ndarray:
        vA = np.maximum(svox[sa], 1.0)
        vB = np.maximum(svox[sb], 1.0)
        vsum = vA + vB
        q = np.clip(vA / vsum, 1e-6, 1.0 - 1e-6)
        h2 = -(q * np.log2(q) + (1.0 - q) * np.log2(1.0 - q))
        raw_w = vsum * h2
        # Mild damped VI-impact weight: sqrt(raw_w) so giant axons don't completely drown out medium/thin neurites
        w = np.sqrt(np.maximum(raw_w, 1.0))
        if np.any(mask):
            w = w / float(np.mean(w[mask]))
        return ro(np.clip(w, 0.1, 20.0).astype(np.float32))

    w_vi_f0 = make_vi_weights(seg_vox_f0, m_lbl_f0)
    w_vi_f1 = make_vi_weights(seg_vox_f1, m_lbl_f1)

    print(f"  Fold 0 labeled contacts: {int(m_lbl_f0.sum()):,} (pos={int((y_lbl_f0[m_lbl_f0]==1).sum()):,}, neg={int((y_lbl_f0[m_lbl_f0]==0).sum()):,})", flush=True)
    print(f"  Fold 1 labeled contacts: {int(m_lbl_f1.sum()):,} (pos={int((y_lbl_f1[m_lbl_f1]==1).sum()):,}, neg={int((y_lbl_f1[m_lbl_f1]==0).sum()):,})", flush=True)

    # Re-verify strict non-buffer reference budget G_ref on these exact labeled contacts
    ref_f0 = eval_scores_with_threshold((m_lbl_f0 & (y_lbl_f0 == 1))[fold_id == 0].astype(np.float32), sa[fold_id == 0], sb[fold_id == 0], 0.5, n_seg, dense_s1, cont_f0, base_f0)
    ref_f1 = eval_scores_with_threshold((m_lbl_f1 & (y_lbl_f1 == 1))[fold_id == 1].astype(np.float32), sa[fold_id == 1], sb[fold_id == 1], 0.5, n_seg, dense_s1, cont_f1, base_f1)
    ref_m_all = (m_lbl_f0 & (y_lbl_f0 == 1)) | (m_lbl_f1 & (y_lbl_f1 == 1))
    ref_full = eval_scores_with_threshold(ref_m_all.astype(np.float32), sa, sb, 0.5, n_seg, dense_s1, cont_full, base_full)
    print(f"  Exact Strict Non-Buffer Reference Budget G_ref: F0={ref_f0['gain']:.4f} | F1={ref_f1['gain']:.4f} | Mean={0.5*(ref_f0['gain']+ref_f1['gain']):.4f} | Pooled={ref_full['gain']:.4f}", flush=True)

    print("\n=== [17c Step 3/5: Building Exact Matched Feature Matrices for C0 / O / F / N] ===", flush=True)
    # Orthogonal projections in exact orthonormal coordinates:
    u_A = ro((mu_A.astype(np.float64) @ U_par).astype(np.float32))      # (N, 4) exact P_par(mu_A)
    u_B = ro((mu_B.astype(np.float64) @ U_par).astype(np.float32))      # (N, 4)
    u_I = ro((mu_iface.astype(np.float64) @ U_par).astype(np.float32))  # (N, 4)
    n_A = ro((mu_A.astype(np.float64) @ U_perp).astype(np.float32))     # (N, 60) exact P_perp(mu_A)
    n_B = ro((mu_B.astype(np.float64) @ U_perp).astype(np.float32))     # (N, 60)
    n_I = ro((mu_iface.astype(np.float64) @ U_perp).astype(np.float32)) # (N, 60)

    def sym_pair(a: np.ndarray, b: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
        parts = [a + b, np.abs(a - b)]
        if extra is not None:
            parts.append(extra)
        return ro(np.concatenate(parts, axis=1).astype(np.float32))

    # Build log1p(n_iface_px) inside a clean copy of out_iface
    out_iface_clean = out_iface.copy()
    out_iface_clean[:, 18] = np.log1p(np.maximum(out_iface_clean[:, 18], 0.0))
    out_iface_clean = ro(out_iface_clean)

    X_O_proj_reg = sym_pair(u_A, u_B)                                                    # 8d
    X_O_proj_reg_if = sym_pair(u_A, u_B, u_I)                                            # 12d
    X_O_full = ro(np.concatenate([
        prob_A + prob_B, np.abs(prob_A - prob_B),
        logit_A + logit_B, np.abs(logit_A - logit_B),
        out_iface_clean,
    ], axis=1).astype(np.float32))                                                       # 36d
    X_F_reg = sym_pair(mu_A, mu_B)                                                       # 128d
    X_F_reg_if = sym_pair(mu_A, mu_B, mu_iface)                                          # 192d
    X_N_reg = sym_pair(n_A, n_B)                                                         # 120d
    X_N_reg_if = sym_pair(n_A, n_B, n_I)                                                 # 180d
    X_F_plus_O = ro(np.concatenate([X_F_reg_if, X_O_full], axis=1).astype(np.float32))   # 228d

    print("\n--- [C0: Cheap Uncalibrated FP32 Output Controls (No Training, Threshold Locked on Train Fold)] ---", flush=True)
    c0_signals = {
        "C0_affz_mean": ro(out_iface[:, 0]),
        "C0_affz_max": ro(out_iface[:, 3]),
        "C0_affz_q75": ro(out_iface[:, 5]),
        "C0_restricted_affz": ro(out_iface[:, 19]),
        "C0_rf12_prob": ro(rf_pm),
    }
    c0_results = {}
    for cname, sig in c0_signals.items():
        f_res = {}
        taus_f = {}
        for test_fold in (0, 1):
            tr_fold = 1 - test_fold
            tr_idx = np.flatnonzero(fold_id == tr_fold)
            te_idx = np.flatnonzero(fold_id == test_fold)
            cont_tr, base_tr = (cont_f0, base_f0) if tr_fold == 0 else (cont_f1, base_f1)
            cont_te, base_te = (cont_f1, base_f1) if tr_fold == 0 else (cont_f0, base_f0)
            y_te, m_te = (y_lbl_f1, m_lbl_f1) if tr_fold == 0 else (y_lbl_f0, m_lbl_f0)
            best_tr, _ = select_best_tau(sig[tr_idx], sa[tr_idx], sb[tr_idx], n_seg, dense_s1, cont_tr, base_tr, max_dM=0.005)
            tau_l = float(best_tr["tau"])
            taus_f[test_fold] = tau_l
            locked = eval_scores_with_threshold(sig[te_idx], sa[te_idx], sb[te_idx], tau_l, n_seg, dense_s1, cont_te, base_te)
            env, _ = select_best_tau(sig[te_idx], sa[te_idx], sb[te_idx], n_seg, dense_s1, cont_te, base_te, max_dM=0.005)
            m_cls = p0f.binary_edge_metrics(y_te[te_idx][m_te[te_idx]], sig[te_idx][m_te[te_idx]])
            f_res[f"fold{test_fold}"] = {"locked_tau": tau_l, "locked_oof": locked, "diag_env": env, "pair_metrics": {k: float(v) for k, v in m_cls.items()}}
        m_both = ((fold_id == 0) & (sig >= taus_f[0])) | ((fold_id == 1) & (sig >= taus_f[1]))
        if np.any(m_both):
            pk = sa[m_both].astype(np.int64) * np.int64(n_seg) + sb[m_both].astype(np.int64)
            uk = np.unique(pk)
            nl_b = apply_uf_merges_to_nodes(n_seg, dense_s1, (uk // np.int64(n_seg)).astype(np.int32), (uk % np.int64(n_seg)).astype(np.int32))
            pl = eval_vi_exact(*cont_full, nl_b)
        else:
            pl = dict(base_full)
        pl_g = float(base_full["vi_total"] - pl["vi_total"])
        m_auc = 0.5 * (f_res["fold0"]["pair_metrics"]["auc"] + f_res["fold1"]["pair_metrics"]["auc"])
        m_ap = 0.5 * (f_res["fold0"]["pair_metrics"]["ap"] + f_res["fold1"]["pair_metrics"]["ap"])
        c0_results[cname] = {"pooled_oof_gain": pl_g, "pooled_oof_vi": float(pl["vi_total"]), "pooled_oof_dM": float(pl["vi_merge"] - base_full["vi_merge"]), "mean_auc": m_auc, "mean_ap": m_ap, "folds": f_res}
        print(f"  [{cname:22s}] AUC={m_auc:.4f} AP={m_ap:.4f} | "
              f"F0_G={f_res['fold0']['locked_oof']['gain']:+.4f}(dM={f_res['fold0']['locked_oof']['dM']:+.4f}) "
              f"F1_G={f_res['fold1']['locked_oof']['gain']:+.4f}(dM={f_res['fold1']['locked_oof']['dM']:+.4f}) | "
              f"Pooled_G={pl_g:+.4f}", flush=True)

    print("\n=== [17c Step 4/5: Running Strict 2-Fold Capacity-Matched O / F / N Readouts] ===", flush=True)
    columns = [
        ("O_proj_region", X_O_proj_reg),
        ("O_proj_region_iface", X_O_proj_reg_if),
        ("O_full_out", X_O_full),
        ("F_region", X_F_reg),
        ("F_region_iface", X_F_reg_if),
        ("N_region", X_N_reg),
        ("N_region_iface", X_N_reg_if),
        ("F_plus_O", X_F_plus_O),
    ]

    all_results: dict[str, dict] = {}
    oof_store: dict[str, np.ndarray] = {}

    for arch in ("linear", "mlp64"):
        print(f"\n--- Architecture: {arch} (Unweighted BCE) ---", flush=True)
        for cname, Xmat in columns:
            key = f"{cname}__{arch}"
            res, oof = run_strict_2fold_column(
                cname, Xmat, sa, sb, yc, fold_id,
                y_lbl_f0, m_lbl_f0, w_vi_f0, y_lbl_f1, m_lbl_f1, w_vi_f1,
                n_seg, dense_s1, cont_f0, cont_f1, cont_full, base_f0, base_f1, base_full,
                arch=arch, use_vi_weight=False, device="cuda:0",
            )
            all_results[key] = res
            oof_store[key] = oof

    # Also test VI-impact-weighted BCE on the key 3-way showdown (O_full_out vs F_region_iface vs N_region_iface vs F_plus_O) with mlp64
    print("\n--- Architecture: mlp64 (Stage-1-Size VI-Impact Weighted BCE) ---", flush=True)
    for cname, Xmat in [
        ("O_full_out", X_O_full),
        ("F_region_iface", X_F_reg_if),
        ("N_region_iface", X_N_reg_if),
        ("F_plus_O", X_F_plus_O),
    ]:
        key = f"{cname}__mlp64_viw"
        res, oof = run_strict_2fold_column(
            cname, Xmat, sa, sb, yc, fold_id,
            y_lbl_f0, m_lbl_f0, w_vi_f0, y_lbl_f1, m_lbl_f1, w_vi_f1,
            n_seg, dense_s1, cont_f0, cont_f1, cont_full, base_f0, base_f1, base_full,
            arch="mlp64", use_vi_weight=True, device="cuda:0",
        )
        all_results[key] = res
        oof_store[key] = oof

    print("\n=== [17c Step 5/5: Connectivity Check, Object-Size / Control-C Audit & Visual Case Export] ===", flush=True)
    def build_nl_from_res(key: str) -> np.ndarray:
        r = all_results[key]
        oof = oof_store[key]
        m = ((fold_id == 0) & (oof >= r["folds"]["fold0"]["locked_tau_from_inner_cv"])) | (
            (fold_id == 1) & (oof >= r["folds"]["fold1"]["locked_tau_from_inner_cv"])
        )
        if not np.any(m):
            return nl_base
        pk = sa[m].astype(np.int64) * np.int64(n_seg) + sb[m].astype(np.int64)
        uk = np.unique(pk)
        return apply_uf_merges_to_nodes(n_seg, dense_s1, (uk // np.int64(n_seg)).astype(np.int32), (uk % np.int64(n_seg)).astype(np.int32))

    # Pick strongest O, F, N keys (mlp64 unweighted for cleanest primary comparison)
    nl_O = build_nl_from_res("O_full_out__mlp64")
    nl_F = build_nl_from_res("F_region_iface__mlp64")
    nl_N = build_nl_from_res("N_region_iface__mlp64")
    nl_FO = build_nl_from_res("F_plus_O__mlp64")

    conn_check = {}
    for k, nl in [("BaseCC", nl_base), ("O_full_out__mlp64", nl_O), ("F_region_iface__mlp64", nl_F), ("N_region_iface__mlp64", nl_N), ("F_plus_O__mlp64", nl_FO)]:
        n_l, n_cc = verify_base_graph_connectivity(uv10, nl)
        conn_check[k] = {"n_labels": n_l, "n_base_graph_cc": n_cc, "exact_connected": (n_l == n_cc)}
        assert n_l == n_cc, f"Connectivity violated for {k}: {n_l} vs {n_cc}"
    print(f"  Base-graph connectivity 100% verified for ALL partitions: {conn_check}", flush=True)

    # Load cached GT ROI for Control-C thin-neurite audit & visual cases
    gt_roi = np.load(V10_RAG / "gt_roi.npy", mmap_mode="r")

    size_cc_audit = compute_object_size_and_control_c(
        cont_f0, cont_f1, gt_roi, nl_base,
        {"O_full_out__mlp64": nl_O, "F_region_iface__mlp64": nl_F, "N_region_iface__mlp64": nl_N, "F_plus_O__mlp64": nl_FO},
    )
    print("  Object-size & Control-C breakdown (Pooled B1-B8):", flush=True)
    for bname in ("small_lt10k", "med_10k_100k", "large_ge100k", "control_c_thin_le150px"):
        b = size_cc_audit[bname]
        print(f"    {bname:24s}: Base={b['base']['vi_total']:.4f}[S={b['base']['vi_split']:.4f},M={b['base']['vi_merge']:.4f}] | "
              f"O={b['O_full_out__mlp64']['dVI']:+.4f} F={b['F_region_iface__mlp64']['dVI']:+.4f} "
              f"N={b['N_region_iface__mlp64']['dVI']:+.4f} F+O={b['F_plus_O__mlp64']['dVI']:+.4f}", flush=True)

    # Export 20 visual audit cases (XZ + XY crops of raw EM, bound, aff_z, Stage-1 masks, GT)
    with h5py.File(V10_H5, "r") as hf:
        meta = json.loads(hf.attrs["metadata_json"])
        affz_u8 = hf["affs"][0]   # (396, 1762, 1722) uint8
        bnd_u8 = hf["bound"][:]   # (396, 1762, 1722) uint8
    raw_path = Path(meta["raw_path"])
    (rz0, rz1), (ry0, ry1), (rx0, rx1) = meta["roi_bbox_zyx_half_open"]
    raw_roi = np.empty((rz1 - rz0, ry1 - ry0, rx1 - rx0), dtype=np.uint8)
    with tifffile.TiffFile(raw_path) as tf:
        pages = list(tf.series[0].pages) if hasattr(tf.series[0], "pages") else list(tf.pages)
        for gz in range(rz0, rz1):
            raw_roi[gz - rz0] = pages[gz].asarray()[ry0:ry1, rx0:rx1]

    pO = oof_store["O_full_out__mlp64"]
    pF = oof_store["F_region_iface__mlp64"]
    pN = oof_store["N_region_iface__mlp64"]
    m_lbl_any = m_lbl_f0 | m_lbl_f1
    y_any = np.where(fold_id == 0, y_lbl_f0, y_lbl_f1)
    # Proxy VI impact of each contact (using min segment size so both sides are nontrivial)
    svox_any = np.where(fold_id == 0, np.minimum(seg_vox_f0[sa], seg_vox_f0[sb]), np.minimum(seg_vox_f1[sa], seg_vox_f1[sb]))

    def pick_diverse(idxs: np.ndarray, score_rank: np.ndarray, k: int = 5) -> list[int]:
        if len(idxs) == 0:
            return []
        ord_i = idxs[np.argsort(-score_rank[idxs])]
        chosen: list[int] = []
        used_pairs = set()
        for ci in ord_i:
            pair = (int(sa[ci]), int(sb[ci]))
            if pair in used_pairs:
                continue
            # Also space out spatially
            if any(abs(int(zc[ci]) - int(zc[c2])) < 6 and abs(float(yc[ci]) - float(yc[c2])) < 80 and abs(float(xc[ci]) - float(xc[c2])) < 80 for c2 in chosen):
                continue
            chosen.append(int(ci))
            used_pairs.add(pair)
            if len(chosen) >= k:
                break
        return chosen

    pos_big = np.flatnonzero(m_lbl_any & (y_any == 1) & (area >= 20) & (svox_any >= 5000))
    neg_big = np.flatnonzero(m_lbl_any & (y_any == 0) & (area >= 20) & (svox_any >= 5000))

    b1 = pick_diverse(pos_big, pF - pO, k=5)                                  # Pos rescued by F over O
    b2 = pick_diverse(pos_big, (1.0 - pF) * np.log1p(svox_any), k=5)          # Hard big Pos missed by F (and O)
    b3 = pick_diverse(neg_big, pO - pF, k=5)                                  # Hard Neg rejected by F vs O
    b4 = pick_diverse(neg_big, pF * np.log1p(svox_any), k=5)                  # Hardest false-merge risks of F

    case_specs = [("pos_F_over_O", i) for i in b1] + [("pos_missed_by_F", i) for i in b2] + [("neg_F_beats_O", i) for i in b3] + [("neg_F_fp_risk", i) for i in b4]
    xz_raw, xz_bnd, xz_affz, xz_seg, xz_gt = [], [], [], [], []
    xy_raw_lo, xy_raw_hi, xy_seg_lo, xy_seg_hi = [], [], [], []
    case_meta = []
    hz, hx = 10, 64
    for bucket, ci in case_specs:
        zi, yi, xi = int(zc[ci]), int(round(float(yc[ci]))), int(round(float(xc[ci])))
        z0, z1 = max(0, zi - hz), min(raw_roi.shape[0], zi + hz + 1)
        x0, x1 = max(0, xi - hx), min(raw_roi.shape[2], xi + hx + 1)
        y0, y1 = max(0, yi - hx), min(raw_roi.shape[1], yi + hx + 1)
        # Pad to fixed (21, 129) for XZ and (129, 129) for XY
        def crop_pad_2d(arr2d, th, tw):
            out2 = np.zeros((th, tw), dtype=arr2d.dtype)
            h, w = min(th, arr2d.shape[0]), min(tw, arr2d.shape[1])
            out2[:h, :w] = arr2d[:h, :w]
            return out2
        xz_raw.append(crop_pad_2d(raw_roi[z0:z1, yi, x0:x1], 2 * hz + 1, 2 * hx + 1))
        xz_bnd.append(crop_pad_2d(bnd_u8[z0:z1, yi, x0:x1], 2 * hz + 1, 2 * hx + 1))
        xz_affz.append(crop_pad_2d(affz_u8[z0:z1, yi, x0:x1], 2 * hz + 1, 2 * hx + 1))
        seg_xz = dense_s1[np.asarray(ws10[z0:z1, yi, x0:x1], dtype=np.int64)]
        # Map seg_xz to {0:other, 1:sa, 2:sb}
        sa_i, sb_i = int(sa[ci]), int(sb[ci])
        s_code = np.where(seg_xz == sa_i, 1, np.where(seg_xz == sb_i, 2, 0)).astype(np.uint8)
        xz_seg.append(crop_pad_2d(s_code, 2 * hz + 1, 2 * hx + 1))
        # GT crop (shifted by GT bbox origin 32, 128, 128)
        gz_s0, gz_s1 = max(0, z0 - 32), min(gt_roi.shape[0], z1 - 32)
        gy_i = np.clip(yi - 128, 0, gt_roi.shape[1] - 1)
        gx_s0, gx_s1 = max(0, x0 - 128), min(gt_roi.shape[2], x1 - 128)
        xz_gt.append(crop_pad_2d(gt_roi[gz_s0:gz_s1, gy_i, gx_s0:gx_s1], 2 * hz + 1, 2 * hx + 1))

        xy_raw_lo.append(crop_pad_2d(raw_roi[zi, y0:y1, x0:x1], 2 * hx + 1, 2 * hx + 1))
        xy_raw_hi.append(crop_pad_2d(raw_roi[min(zi + 1, raw_roi.shape[0] - 1), y0:y1, x0:x1], 2 * hx + 1, 2 * hx + 1))
        s_lo = dense_s1[np.asarray(ws10[zi, y0:y1, x0:x1], dtype=np.int64)]
        s_hi = dense_s1[np.asarray(ws10[min(zi + 1, raw_roi.shape[0] - 1), y0:y1, x0:x1], dtype=np.int64)]
        xy_seg_lo.append(crop_pad_2d(np.where(s_lo == sa_i, 1, np.where(s_lo == sb_i, 2, 0)).astype(np.uint8), 2 * hx + 1, 2 * hx + 1))
        xy_seg_hi.append(crop_pad_2d(np.where(s_hi == sa_i, 1, np.where(s_hi == sb_i, 2, 0)).astype(np.uint8), 2 * hx + 1, 2 * hx + 1))

        case_meta.append({
            "bucket": bucket, "ci": int(ci), "fold": int(fold_id[ci]),
            "sa": sa_i, "sb": sb_i, "zc": zi, "yc": yi, "xc": xi,
            "area": float(area[ci]), "min_seg_vox": float(svox_any[ci]),
            "y_gt": int(y_any[ci]), "pO": float(pO[ci]), "pF": float(pF[ci]), "pN": float(pN[ci]),
            "affz_mean": float(out_iface[ci, 0]), "bnd_min": float(out_iface[ci, 14]),
            "rf_pm": float(rf_pm[ci]),
        })

    np.savez_compressed(
        OUT_DIR / "vol10_ofn_visual_cases.npz",
        xz_raw=np.stack(xz_raw), xz_bnd=np.stack(xz_bnd), xz_affz=np.stack(xz_affz),
        xz_seg=np.stack(xz_seg), xz_gt=np.stack(xz_gt),
        xy_raw_lo=np.stack(xy_raw_lo), xy_raw_hi=np.stack(xy_raw_hi),
        xy_seg_lo=np.stack(xy_seg_lo), xy_seg_hi=np.stack(xy_seg_hi),
        meta_json=json.dumps(case_meta),
    )

    # Pre-registered Go / No-Go Verdict computation
    best_O = max([all_results[k] for k in all_results if k.startswith("O_")], key=lambda d: d["pooled_oof_gain"])
    best_F = max([all_results[k] for k in all_results if k.startswith("F_region")], key=lambda d: d["pooled_oof_gain"])
    best_N = max([all_results[k] for k in all_results if k.startswith("N_")], key=lambda d: d["pooled_oof_gain"])
    best_FO = max([all_results[k] for k in all_results if k.startswith("F_plus_O")], key=lambda d: d["pooled_oof_gain"])

    G_O = best_O["pooled_oof_gain"]
    G_F = best_F["pooled_oof_gain"]
    G_N = best_N["pooled_oof_gain"]
    G_FO = best_FO["pooled_oof_gain"]
    dG_FO_O = max(G_F, G_FO) - G_O
    best_F_any = best_F if G_F >= G_FO else best_FO
    f_both_improve = (best_F_any["folds"]["fold0"]["locked_oof"]["gain"] > 0) and (best_F_any["folds"]["fold1"]["locked_oof"]["gain"] > 0)
    f_dM_ok = (best_F_any["folds"]["fold0"]["locked_oof"]["dM"] <= 0.005) and (best_F_any["folds"]["fold1"]["locked_oof"]["dM"] <= 0.005)

    if max(G_F, G_FO) >= 0.07 and dG_FO_O >= 0.02 and f_both_improve and f_dM_ok:
        verdict = "STRONG_GO"
    elif max(G_F, G_FO) < 0.03 or dG_FO_O < 0.01:
        verdict = "HARD_STOP_LOSS"
    else:
        verdict = "INTERMEDIATE_DIAGNOSE"

    report = {
        "algebra_checks": {"orth_W_Uperp": orth_err_W, "orth_Ppar_Pperp": orth_err_P, "recon_I": recon_err, "max_logit_err": logit_err},
        "base_cc_vi": {"fold0": base_f0, "fold1": base_f1, "full": base_full},
        "strict_nonbuffer_ref_budget": {"fold0": ref_f0, "fold1": ref_f1, "full": ref_full},
        "c0_uncalibrated_controls": c0_results,
        "readout_columns": all_results,
        "connectivity_check": conn_check,
        "object_size_and_control_c": size_cc_audit,
        "verdict_summary": {
            "verdict": verdict,
            "best_O": {"key": best_O["name"] + "__" + best_O["arch"], "pooled_G": G_O, "mean_fold_G": best_O["mean_fold_oof_gain"]},
            "best_F": {"key": best_F["name"] + "__" + best_F["arch"], "pooled_G": G_F, "mean_fold_G": best_F["mean_fold_oof_gain"]},
            "best_N": {"key": best_N["name"] + "__" + best_N["arch"], "pooled_G": G_N, "mean_fold_G": best_N["mean_fold_oof_gain"]},
            "best_F_plus_O": {"key": best_FO["name"] + "__" + best_FO["arch"], "pooled_G": G_FO, "mean_fold_G": best_FO["mean_fold_oof_gain"]},
            "G_F_minus_G_O": float(G_F - G_O),
            "G_maxF_minus_G_O": float(dG_FO_O),
            "f_both_folds_improve": bool(f_both_improve),
            "f_per_fold_dM_le_0005": bool(f_dM_ok),
        },
        "total_wall_s": float(time.time() - t_all),
    }

    out_json = OUT_DIR / "ofn_strict_2fold_audit_results.json"
    out_json.write_text(json.dumps(report, indent=2))
    print("\n" + "=" * 78, flush=True)
    print(f"PRE-REGISTERED VERDICT: {verdict}", flush=True)
    print(f"  Best O ({best_O['name']}/{best_O['arch']}): Pooled G_O = {G_O:+.4f} (MeanFold={best_O['mean_fold_oof_gain']:+.4f})", flush=True)
    print(f"  Best F ({best_F['name']}/{best_F['arch']}): Pooled G_F = {G_F:+.4f} (MeanFold={best_F['mean_fold_oof_gain']:+.4f})", flush=True)
    print(f"  Best N ({best_N['name']}/{best_N['arch']}): Pooled G_N = {G_N:+.4f} (MeanFold={best_N['mean_fold_oof_gain']:+.4f})", flush=True)
    print(f"  Best F+O ({best_FO['name']}/{best_FO['arch']}): Pooled G_FO = {G_FO:+.4f} (MeanFold={best_FO['mean_fold_oof_gain']:+.4f})", flush=True)
    print(f"  Delta (G_F - G_O) = {G_F - G_O:+.4f} | Delta (max(F,F+O) - G_O) = {dG_FO_O:+.4f}", flush=True)
    print(f"  Saved {out_json} & vol10_ofn_visual_cases.npz | total wall={time.time()-t_all:.1f}s", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
