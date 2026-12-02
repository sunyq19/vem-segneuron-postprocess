#!/usr/bin/env python3
"""Render clean, zero-overlap fig12_mnet_ofn_audit_and_raw_cases.png:
  - Top: Quantitative O / F / N audit (All-contact AP vs Big-Object AP; B1-B8 VI Gain vs pre-registered red lines)
  - Bottom: Raw EM visual audit of:
      * 2 Top gt=3011 giant-cell breaks (#1, #2 — 47.7% of vol10 G_ref!)
      * 4 Top non-3011 neurite breaks (gt=109, 3022, 826, 2273 — 52.3% of vol10 G_ref!)
      * 2 Hard Big-Object Negatives (aff_z = 0.60-0.98 yet cut by Stage-1 Multicut!)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

DATA_DIR = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201/diag_mnet_internal_audit")
OUT_PNG = Path("/tmp/fig12_mnet_ofn_audit_and_raw_cases.png")


def overlay_ab(gray_u8: np.ndarray, seg_code: np.ndarray, alpha: float = 0.34) -> np.ndarray:
    rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1).astype(np.float32) / 255.0
    m1 = seg_code == 1
    m2 = seg_code == 2
    c1 = np.array([0.05, 0.82, 0.98], dtype=np.float32)  # cyan
    c2 = np.array([1.00, 0.38, 0.08], dtype=np.float32)  # orange
    rgb[m1] = (1.0 - alpha) * rgb[m1] + alpha * c1
    rgb[m2] = (1.0 - alpha) * rgb[m2] + alpha * c2
    return np.clip(rgb, 0.0, 1.0)


def main() -> None:
    d_top = np.load(DATA_DIR / "vol10_top_vi_breaks_visual.npz")
    meta_top = json.loads(str(d_top["meta_json"]))
    d_neur = np.load(DATA_DIR / "vol10_top8_non3011_neurite_breaks.npz")
    meta_neur = json.loads(str(d_neur["meta_json"]))

    fig = plt.figure(figsize=(20.5, 22.8), dpi=160, facecolor="white")
    outer = gridspec.GridSpec(2, 1, height_ratios=[0.23, 0.77], hspace=0.14)

    # ---------------- TOP: Quantitative O / F / N Audit ----------------
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.22)

    axA = fig.add_subplot(top_gs[0])
    methods = ["1 - RF12\n(Stage-1)", "C0 aff_z\n(FP32)", "O_full_out\n(FP32 ctrl)", "F_reg+if\n(64d feat)", "N_reg+if\n(60d null)", "F + O\n(228d)"]
    ap_pure_all = [0.1428, 0.2395, 0.3913, 0.3927, 0.4119, 0.4255]
    ap_allvalid = [0.1428, 0.1195, 0.1661, 0.1732, 0.1748, 0.1799]
    ap_big = [0.0435, 0.0281, 0.0325, 0.0358, 0.0290, 0.0351]

    x = np.arange(len(methods))
    w = 0.26
    b1 = axA.bar(x - w, ap_pure_all, w, label="Pure-GT All Contacts AP (dominated by tiny frags)", color="#6baed6", edgecolor="#1f4e79", lw=0.8)
    b2 = axA.bar(x, ap_allvalid, w, label="All-Valid Contacts AP (incl. impure/glia as neg)", color="#fd8d3c", edgecolor="#8c2d04", lw=0.8)
    b3 = axA.bar(x + w, ap_big, w, label="Big-Object Contacts (>=20k vox) AP (drives VI!)", color="#de2d26", edgecolor="#67000d", lw=0.8)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    axA.set_xticks(x)
    axA.set_xticklabels(methods, fontsize=9)
    axA.set_ylim(0, 0.51)
    axA.set_ylabel("Pair-Level PR-AUC (AP)", fontsize=10, fontweight="bold")
    axA.set_title("A. Frozen MNet Signal Audit: Tiny-Frag AP (~0.40) vs Big-Object AP (~0.03)", fontsize=11, fontweight="bold", pad=8)
    axA.grid(axis="y", alpha=0.25)
    axA.legend(loc="upper left", fontsize=8.3, frameon=True)

    axB = fig.add_subplot(top_gs[1])
    b_labels = ["1-RF12\n(Env)", "O_full_out\n(Env)", "F_reg+if\n(Env)", "N_reg+if\n(Env)", "F + O\n(Env)", "Strict Non-Buf\nRef Budget G_ref"]
    gains = [0.0013, 0.0001, 0.0015, 0.0004, 0.0020, 0.1483]
    colors = ["#969696", "#3182bd", "#e6550d", "#756bb1", "#31a354", "#2ca25f"]
    xb = np.arange(len(b_labels))
    barsB = axB.bar(xb, gains, width=0.54, color=colors, edgecolor="#222222", lw=0.9)
    for bar, g in zip(barsB, gains):
        axB.text(bar.get_x() + bar.get_width() / 2, g + 0.003, f"+{g:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    axB.axhline(0.03, color="#d7191c", ls="--", lw=1.8, label="Pre-registered HARD STOP-LOSS floor (G_F < 0.03)")
    axB.axhline(0.07, color="#1a9641", ls="-.", lw=1.8, label="Pre-registered STRONG GO threshold (G_F >= 0.07)")
    axB.set_xticks(xb)
    axB.set_xticklabels(b_labels, fontsize=9)
    axB.set_ylim(0, 0.175)
    axB.set_ylabel("Official vol10 B1-B8 VI Gain (bits, dM <= 0.005)", fontsize=10, fontweight="bold")
    axB.set_title("B. Pre-Registered Verdict: HARD STOP-LOSS (All O/F/N Gains <= 0.002)", fontsize=11, fontweight="bold", pad=8)
    axB.grid(axis="y", alpha=0.25)
    axB.legend(loc="upper left", fontsize=8.5, frameon=True)

    # ---------------- BOTTOM: 8 Visual Audit Rows ----------------
    # Rows:
    #   0-1: Top gt=3011 giant-cell breaks (d_top idx 0, 1)
    #   2-5: Top non-3011 neurite breaks (d_neur idx 0 [gt=109], 1 [gt=3022], 2 [gt=826], 3 [gt=2273])
    #   6-7: Giant hard negative Z contacts (d_top idx 8, 9)
    rows = [
        ("GIANT CELL #1\n(gt=3011, 47.7% G_ref)", "#8e0152", d_top, meta_top[0], 0, True),
        ("GIANT CELL #2\n(gt=3011)", "#8e0152", d_top, meta_top[1], 1, True),
        ("NEURITE #1\n(gt=109)", "#b2182b", d_neur, meta_neur[0], 0, False),
        ("NEURITE #2\n(gt=3022)", "#b2182b", d_neur, meta_neur[1], 1, False),
        ("NEURITE #3\n(gt=826)", "#b2182b", d_neur, meta_neur[2], 2, False),
        ("NEURITE #4\n(gt=2273)", "#b2182b", d_neur, meta_neur[3], 3, False),
        ("HARD NEG #1\n(Stage-1 cut!)", "#2166ac", d_top, meta_top[8], 8, True),
        ("HARD NEG #2\n(Stage-1 cut!)", "#2166ac", d_top, meta_top[9], 9, True),
    ]

    bot_gs = gridspec.GridSpecFromSubplotSpec(len(rows), 5, subplot_spec=outer[1], wspace=0.05, hspace=0.24, width_ratios=[0.88, 1.15, 1.0, 0.98, 0.98])

    col_titles = [
        "Case Metadata",
        "XZ Longitudinal Raw EM + Seg A (cyan) / B (orange)\n[z-12..z+12, yellow dashed = contact plane]",
        "XZ Predicted aff_z (SegNeuron)\n[bright = high Z-aff, dark = Z-cut]",
        "XY Slice z (Lower) Raw EM + A/B",
        "XY Slice z+1 (Upper) Raw EM + A/B",
    ]

    for r_i, (tag, col, npz, m, idx, is_top_npz) in enumerate(rows):
        if is_top_npz:
            xz_rgb = overlay_ab(npz["xz_raw"][idx], npz["xz_seg"][idx], alpha=0.35)
            xy_lo_rgb = overlay_ab(npz["xy_raw_lo"][idx], npz["xy_seg_lo"][idx], alpha=0.35)
            xy_hi_rgb = overlay_ab(npz["xy_raw_hi"][idx], npz["xy_seg_hi"][idx], alpha=0.35)
            gt_txt = f"gt=({m['gt_a']},{m['gt_b']})"
        else:
            xz_rgb = overlay_ab(npz["xz_raw"][idx], npz["xz_seg"][idx], alpha=0.35)
            xy_lo_rgb = overlay_ab(npz["xy_lo"][idx], npz["xys_lo"][idx], alpha=0.35)
            xy_hi_rgb = overlay_ab(npz["xy_hi"][idx], npz["xys_hi"][idx], alpha=0.35)
            gt_txt = f"gt={m['gt']} (same)"
        xz_az = npz["xz_affz"][idx].astype(np.float32) / 255.0

        axT = fig.add_subplot(bot_gs[r_i, 0])
        ax0 = fig.add_subplot(bot_gs[r_i, 1])
        ax1 = fig.add_subplot(bot_gs[r_i, 2])
        ax2 = fig.add_subplot(bot_gs[r_i, 3])
        ax3 = fig.add_subplot(bot_gs[r_i, 4])

        axT.axis("off")
        info = (
            f"{tag}\n"
            f"F{m['fold']} z={m['zc']} | {gt_txt}\n"
            f"vox=({m['vox_a']/1e6:.2f}M, {m['vox_b']/1e6:.2f}M)\n"
            f"dVI={m['dvi']:.4f} | area={m['area']:.0f}px\n"
            f"affz={m['affz_mean']:.3f}  bnd={m['bnd_min']:.3f}\n"
            f"rf_merge={m['rf_merge']:.3f}"
        )
        axT.text(0.96, 0.5, info, transform=axT.transAxes, ha="right", va="center",
                 fontsize=8.3, fontweight="bold", color=col,
                 bbox=dict(boxstyle="round,pad=0.35", fc="#f8f9fa", ec=col, lw=1.1))

        ax0.imshow(xz_rgb, aspect=4.0, interpolation="nearest")
        ax0.axhline(12.5, color="#ffee33", ls="--", lw=1.1)
        ax1.imshow(xz_az, cmap="inferno", vmin=0.0, vmax=1.0, aspect=4.0, interpolation="nearest")
        ax1.axhline(12.5, color="#00ffff", ls="--", lw=1.1)
        ax2.imshow(xy_lo_rgb, aspect="equal", interpolation="nearest")
        ax3.imshow(xy_hi_rgb, aspect="equal", interpolation="nearest")

        c_xy = xy_lo_rgb.shape[0] // 2
        for ax_xy in (ax2, ax3):
            ax_xy.plot([c_xy - 9, c_xy + 9], [c_xy, c_xy], color="#ffee33", lw=1.0)
            ax_xy.plot([c_xy, c_xy], [c_xy - 9, c_xy + 9], color="#ffee33", lw=1.0)

        for ax in (ax0, ax1, ax2, ax3):
            ax.set_xticks([]); ax.set_yticks([])

        if r_i == 0:
            for ax, ct in zip((axT, ax0, ax1, ax2, ax3), col_titles):
                ax.set_title(ct, fontsize=9.2, fontweight="bold", pad=6)

    fig.suptitle(
        "Frozen SegNeuron Internal-Feature Audit (vol10 Strict 2-Fold) & Raw EM Case Audit: Giant Cell (gt=3011) vs Neurites vs Hard Negatives",
        fontsize=13.5, fontweight="bold", y=0.992,
    )
    plt.subplots_adjust(left=0.015, right=0.985, top=0.955, bottom=0.012)
    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"[SAVED] {OUT_PNG}")


if __name__ == "__main__":
    main()
