#!/usr/bin/env python3
"""Render fig15_host_enclosure_v10_v11_audit.png:
  - Top: Quantitative Host-Enclosure & MergeInternalObjects Gate Summary (vol10 vs Frozen-Readout vol11)
         + Cross-Volume Error & Topology Comparison (VI_merge vs Type-I vs Type-II vs Enclosed G_cap).
  - Bottom: 8 Multi-Host Visual Cases (4 vol10 + 4 vol11, including Strict-Closed Same-Host, High-Rho Open Same-Host,
            and Matched Hetero-Cellular DIFF-HOST False Merges) WITH explicit LOCAL GT IDENTITY panels!
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

DATA_DIR = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201/diag_host_enclosure_audit")
OUT_PNG = Path("/tmp/fig15_host_enclosure_v10_v11_audit.png")


def overlay_ch(gray_u8: np.ndarray, seg_code: np.ndarray, alpha: float = 0.36) -> np.ndarray:
    rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1).astype(np.float32) / 255.0
    m_c = seg_code == 1  # Candidate C = bright orange
    m_h = seg_code == 2  # Host H = cyan
    rgb[m_c] = (1.0 - alpha) * rgb[m_c] + alpha * np.array([1.00, 0.35, 0.05], dtype=np.float32)
    rgb[m_h] = (1.0 - alpha) * rgb[m_h] + alpha * np.array([0.05, 0.80, 0.98], dtype=np.float32)
    return np.clip(rgb, 0.0, 1.0)


def render_local_gt(gt_code: np.ndarray) -> np.ndarray:
    """0=GT0 (black), 1=host GT (teal/green), 2=distinct cand GT (crimson red), 3=other GT (slate gray)."""
    h, w = gt_code.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[gt_code == 0] = [0.08, 0.08, 0.08]
    rgb[gt_code == 1] = [0.18, 0.72, 0.45]
    rgb[gt_code == 2] = [0.90, 0.16, 0.22]
    rgb[gt_code == 3] = [0.46, 0.50, 0.56]
    return rgb


def main() -> None:
    rep = json.loads((DATA_DIR / "host_enclosure_and_mio_audit_results.json").read_text())
    vis = np.load(DATA_DIR / "host_enclosure_visual_cases_v10_v11.npz")
    meta = json.loads(str(vis["meta_json"]))

    fig = plt.figure(figsize=(21.0, 23.0), dpi=155, facecolor="white")
    # Separate top and bottom gridspecs so top Panel A has generous left margin for y-axis label!
    top_gs = gridspec.GridSpec(1, 2, left=0.055, right=0.985, top=0.948, bottom=0.755, wspace=0.20)
    bot_gs_outer = gridspec.GridSpec(1, 1, left=0.012, right=0.988, top=0.715, bottom=0.012)

    # Panel A: G_cap vs G_ref vs G_classic on vol10 & vol11 against 15% gate!
    axA = fig.add_subplot(top_gs[0])
    g10 = rep["gate_summary"]["vol10"]
    g11 = rep["gate_summary"]["vol11"]
    cats = [
        "vol10\nStrict MIO", "vol10\nRho>=0.80",
        "vol11 (frozen)\nStrict MIO", "vol11 (frozen)\nRho>=0.80",
    ]
    g_caps = [g10["ModeA_MIO_Gcap"], g10["ModeA_Rho080_Gcap"], g11["ModeA_MIO_Gcap"], g11["ModeA_Rho080_Gcap"]]
    g_refs = [g10["ModeA_MIO_Gref"], g10["ModeA_Rho080_Gref"], g11["ModeA_MIO_Gref"], g11["ModeA_Rho080_Gref"]]
    g_clss = [g10["ModeA_MIO_Gcls"], g10["ModeA_Rho080_Gcls"], g11["ModeA_MIO_Gcls"], g11["ModeA_Rho080_Gcls"]]

    x = np.arange(len(cats))
    w = 0.25
    b1 = axA.bar(x - w, g_caps, w, label="G_cap = S(P0) - S(Pall) [Provable Upper Bound]", color="#74a9cf", edgecolor="#045a8d", lw=0.8)
    b2 = axA.bar(x, g_refs, w, label="G_ref [GT Same-Host Oracle]", color="#41ab5d", edgecolor="#005a32", lw=0.8)
    b3 = axA.bar(x + w, g_clss, w, label="G_classic [Zero-Training Actual Rule]", color="#fe9929", edgecolor="#993404", lw=0.8)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2, h + 0.0012, f"{h:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    axA.axhline(g10["target_15pct_bits"], color="#e31a1c", ls="--", lw=1.7, label=f"vol10 15% Stop-Loss Floor ({g10['target_15pct_bits']:.4f})")
    axA.axhline(g11["target_15pct_bits"], color="#800026", ls=":", lw=1.8, label=f"vol11 15% Stop-Loss Floor ({g11['target_15pct_bits']:.4f})")
    axA.set_xticks(x); axA.set_xticklabels(cats, fontsize=9)
    axA.set_ylim(0, 0.082)
    axA.set_ylabel("Official B1-B8 VI Gain (bits)", fontsize=10, fontweight="bold")
    axA.set_title("A. Host-Enclosure Gate: HARD STOP-LOSS (G_cap is 6x-14x Below 15% Floor)", fontsize=10.8, fontweight="bold", pad=8)
    axA.grid(axis="y", alpha=0.25)
    axA.legend(loc="upper left", fontsize=7.8, frameon=True)

    # Panel B: Cross-Volume Error Structure Comparison (vol10 vs vol11)
    axB = fig.add_subplot(top_gs[1])
    t10 = rep["vol10"]["topology_mirror_18a"]
    t11 = rep["vol11_frozen_readout"]["topology_mirror_18a"]
    metrics = ["Stage-1\nVI_merge", "All 1-hop Z\nG_ref", "Type-I Pure Z\nG_ref", "Type-II Z+XY\nG_ref", "MIO+Rho>=0.8\nG_cap"]
    v10_vals = [
        rep["vol10"]["base_b1_b8"]["vi_merge"],
        t10["all_1hop_Z"]["b1_b8_gain"],
        t10["type1_pure_Z_endpoint"]["b1_b8_gain"],
        t10["type2_Z_with_lateral_XY"]["b1_b8_gain"],
        rep["vol10"]["modeA_full_partition"]["families"]["Union_MIO_or_Rho080"]["b1_b8"]["G_cap"],
    ]
    v11_vals = [
        rep["vol11_frozen_readout"]["base_b1_b8"]["vi_merge"],
        t11["all_1hop_Z"]["b1_b8_gain"],
        t11["type1_pure_Z_endpoint"]["b1_b8_gain"],
        t11["type2_Z_with_lateral_XY"]["b1_b8_gain"],
        rep["vol11_frozen_readout"]["modeA_full_partition"]["families"]["Union_MIO_or_Rho080"]["b1_b8"]["G_cap"],
    ]
    xb = np.arange(len(metrics))
    wb = 0.34
    bv10 = axB.bar(xb - wb / 2, v10_vals, wb, label="vol10 (BaseCC=0.3052)", color="#3182bd", edgecolor="#08306b", lw=0.8)
    bv11 = axB.bar(xb + wb / 2, v11_vals, wb, label="vol11 Frozen Readout (BaseCC=0.4541)", color="#e6550d", edgecolor="#7f2704", lw=0.8)
    for bars in (bv10, bv11):
        for bar in bars:
            h = bar.get_height()
            axB.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axB.set_xticks(xb); axB.set_xticklabels(metrics, fontsize=8.8)
    axB.set_ylim(0, 0.215)
    axB.set_ylabel("Official B1-B8 VI / Gain (bits)", fontsize=10, fontweight="bold")
    axB.set_title("B. Cross-Volume Anatomy (vol10 vs vol11): High VI_merge & Open Type-II Splits", fontsize=10.8, fontweight="bold", pad=8)
    axB.grid(axis="y", alpha=0.25)
    axB.legend(loc="upper right", fontsize=8.4, frameon=True)

    # ---------------- BOTTOM: 8 Multi-Host Cases WITH Local GT Identity ----------------
    def pick_one(vol: str, bucket: str, skip: set[int]) -> list[int]:
        out = []
        for i, m in enumerate(meta):
            if i in skip: continue
            if m["vol"] == vol and m["bucket"] == bucket:
                out.append(i)
        return out

    chosen_idx = []
    used = set()
    plan = [
        ("vol10", "StrictClosed_SameHost", 1),
        ("vol10", "HighRhoOpen_SameHost", 1),
        ("vol10", "EnclosedOrHighRho_DIFF_HOST", 2),
        ("vol11", "StrictClosed_SameHost", 1),
        ("vol11", "HighRhoOpen_SameHost", 1),
        ("vol11", "EnclosedOrHighRho_DIFF_HOST", 2),
    ]
    for vol, bkt, k in plan:
        cands = pick_one(vol, bkt, used)
        for ci in cands[:k]:
            chosen_idx.append(ci); used.add(ci)

    bot_gs = gridspec.GridSpecFromSubplotSpec(len(chosen_idx), 5, subplot_spec=bot_gs_outer[0], wspace=0.05, hspace=0.24, width_ratios=[1.0, 1.12, 1.12, 0.98, 0.98])
    col_titles = [
        "Candidate / Host Metadata",
        "XZ Raw EM + Cand C (orange) / Host H (cyan)",
        "XZ LOCAL GT [Green=Host GT, Red=Diff Cand GT, Black=GT0]",
        "XY Mid-Z Raw EM + C / H",
        "XY Mid-Z LOCAL GT Identity",
    ]
    bkt_colors = {
        "StrictClosed_SameHost": "#1b7837",
        "HighRhoOpen_SameHost": "#d95f02",
        "EnclosedOrHighRho_DIFF_HOST": "#b2182b",
        "UnknownOrImpure": "#525252",
    }

    for r_i, idx in enumerate(chosen_idx):
        m = meta[idx]
        col = bkt_colors.get(m["bucket"], "#333333")

        axT = fig.add_subplot(bot_gs[r_i, 0]); axT.axis("off")
        rel_str = "SAME HOST (R=1)" if m["R_gt"] == 1 else ("DIFF HOST (R=0, FP!)" if m["R_gt"] == 0 else "UNKNOWN (R=-1)")
        info = (
            f"[{m['vol'].upper()}] {m['bucket']}\n"
            f"{rel_str} | local_same={m['loc_same_gt']}\n"
            f"C={m['c']} -> H={m['h']} | MIO={m['strict_mio']} | rho={m['rho']:.3f}\n"
            f"deg={m['deg_g']} | bnd={m['touches_bnd']} | z={m['z_span_c']}\n"
            f"vox=(C:{m['vox_c']:,}, H:{m['vox_h']:,})\n"
            f"mean_bnd={m['mean_bound_c']:.2f} | loc_cov={m['loc_cov_c']:.2f} pur={m['loc_pur_c']:.2f}"
        )
        axT.text(0.96, 0.5, info, transform=axT.transAxes, ha="right", va="center",
                 fontsize=7.8, fontweight="bold", color=col,
                 bbox=dict(boxstyle="round,pad=0.33", fc="#f8f9fa", ec=col, lw=1.1))

        ax0 = fig.add_subplot(bot_gs[r_i, 1])
        ax1 = fig.add_subplot(bot_gs[r_i, 2])
        ax2 = fig.add_subplot(bot_gs[r_i, 3])
        ax3 = fig.add_subplot(bot_gs[r_i, 4])

        ax0.imshow(overlay_ch(vis["xz_raw"][idx], vis["xz_seg"][idx]), aspect=3.4, interpolation="nearest")
        ax1.imshow(render_local_gt(vis["xz_gt"][idx]), aspect=3.4, interpolation="nearest")
        ax2.imshow(overlay_ch(vis["xy_raw"][idx], vis["xy_seg"][idx]), aspect="equal", interpolation="nearest")
        ax3.imshow(render_local_gt(vis["xy_gt"][idx]), aspect="equal", interpolation="nearest")

        c_xy = vis["xy_raw"].shape[-1] // 2
        for ax_xy in (ax2, ax3):
            ax_xy.plot([c_xy - 8, c_xy + 8], [c_xy, c_xy], color="#ffee33", lw=0.9)
            ax_xy.plot([c_xy, c_xy], [c_xy - 8, c_xy + 8], color="#ffee33", lw=0.9)

        for ax in (ax0, ax1, ax2, ax3):
            ax.set_xticks([]); ax.set_yticks([])

        if r_i == 0:
            for ax, ct in zip((axT, ax0, ax1, ax2, ax3), col_titles):
                ax.set_title(ct, fontsize=9.0, fontweight="bold", pad=5)

    fig.suptitle(
        "19a Locked Host-Enclosure & MergeInternalObjects Audit (vol10 + Frozen-Readout vol11) WITH Local GT Identity",
        fontsize=13.5, fontweight="bold", y=0.986,
    )
    fig.savefig(OUT_PNG, dpi=155)
    plt.close(fig)
    print(f"[SAVED] {OUT_PNG}")


if __name__ == "__main__":
    main()
