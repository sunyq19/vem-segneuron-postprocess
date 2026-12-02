#!/usr/bin/env python3
"""Render two crystal-clear 10-case sheets of all 20 stratified non-3011 neurite breaks on vol10:
  - fig13_vol10_neurite_audit_S1_S2.png: Cases #1-#5 (S1 Pure Z-Endpoint) & #6-#10 (S2 Oblique/Side-by-Side LowAff)
  - fig14_vol10_neurite_audit_S3_S4.png: Cases #11-#15 (S3 Mod/High AffZ) & #16-#20 (S4 Thin Axon)
Each row shows: Metadata | XZ (z-10..z+10) | XY z-1 | XY z | XY z+1 | XY z+2 (with cyan=A, orange=B overlay).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

DATA_NPZ = Path("/mnt/sda/yaqi/SegNeuron/outputs/vol10_B1-B8_postprocess_benchmark_20261201/diag_mnet_internal_audit/vol10_20neurite_audit.npz")


def overlay_ab(gray_u8: np.ndarray, seg_code: np.ndarray, alpha: float = 0.34) -> np.ndarray:
    rgb = np.stack([gray_u8, gray_u8, gray_u8], axis=-1).astype(np.float32) / 255.0
    m1 = seg_code == 1
    m2 = seg_code == 2
    c1 = np.array([0.05, 0.82, 0.98], dtype=np.float32)
    c2 = np.array([1.00, 0.38, 0.08], dtype=np.float32)
    rgb[m1] = (1.0 - alpha) * rgb[m1] + alpha * c1
    rgb[m2] = (1.0 - alpha) * rgb[m2] + alpha * c2
    return np.clip(rgb, 0.0, 1.0)


def render_sheet(d, meta, idxs: list[int], title: str, out_png: Path) -> None:
    fig = plt.figure(figsize=(22.0, 23.5), dpi=150, facecolor="white")
    gs = gridspec.GridSpec(len(idxs), 6, wspace=0.04, hspace=0.18, width_ratios=[1.05, 1.15, 1.0, 1.0, 1.0, 1.0])
    col_titles = [
        "Case Metadata",
        "XZ (z-10..z+10) Raw + A(cyan)/B(orange)",
        "XY z - 1",
        "XY z (Lower Contact)",
        "XY z + 1 (Upper Contact)",
        "XY z + 2",
    ]
    strat_colors = {
        "S1_PureZ_Endpoint": "#1b7837",
        "S2_Oblique_LowAff": "#b2182b",
        "S3_ModHigh_AffZ": "#d95f02",
        "S4_Thin_Axon": "#7570b3",
    }

    for r_i, idx in enumerate(idxs):
        m = meta[idx]
        col = strat_colors.get(m["stratum"], "#333333")
        axT = fig.add_subplot(gs[r_i, 0])
        axT.axis("off")
        info = (
            f"#{m['idx']} [{m['stratum']}]\n"
            f"F{m['fold']} z={m['zc']} | gt={m['gt']} (medA={m['gt_med_area']:.0f}px)\n"
            f"vox=({m['vox_a']/1e3:.1f}k, {m['vox_b']/1e3:.1f}k) | dVI={m['dvi']:.5f}\n"
            f"spanA={m['z_span_a']} spanB={m['z_span_b']}\n"
            f"zA={m['z_area']:.0f} xyA={m['xy_area']:.0f} | affz={m['affz_mean']:.2f}/{m['affz_max']:.2f}\n"
            f"bnd={m['bnd_min']:.2f} | C3d(z/xy)={m['c_z']:+.1f}/{m['c_xy']:+.1f}"
        )
        axT.text(0.96, 0.5, info, transform=axT.transAxes, ha="right", va="center",
                 fontsize=7.9, fontweight="bold", color=col,
                 bbox=dict(boxstyle="round,pad=0.32", fc="#f8f9fa", ec=col, lw=1.1))

        axXZ = fig.add_subplot(gs[r_i, 1])
        axXZ.imshow(overlay_ab(d["xz_raw"][idx], d["xz_seg"][idx]), aspect=4.0, interpolation="nearest")
        axXZ.axhline(10.5, color="#ffee33", ls="--", lw=1.1)
        axXZ.set_xticks([]); axXZ.set_yticks([])

        c_xy = d["xy4_raw"].shape[-1] // 2
        for k in range(4):
            ax = fig.add_subplot(gs[r_i, 2 + k])
            ax.imshow(overlay_ab(d["xy4_raw"][idx, k], d["xy4_seg"][idx, k]), aspect="equal", interpolation="nearest")
            ax.plot([c_xy - 8, c_xy + 8], [c_xy, c_xy], color="#ffee33", lw=0.9)
            ax.plot([c_xy, c_xy], [c_xy - 8, c_xy + 8], color="#ffee33", lw=0.9)
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                ax.set_title(col_titles[2 + k], fontsize=9.5, fontweight="bold", pad=5)

        if r_i == 0:
            axT.set_title(col_titles[0], fontsize=9.5, fontweight="bold", pad=5)
            axXZ.set_title(col_titles[1], fontsize=9.5, fontweight="bold", pad=5)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.992)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.962, bottom=0.01)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"[SAVED] {out_png}")


def main() -> None:
    d = np.load(DATA_NPZ)
    meta = json.loads(str(d["meta_json"]))
    render_sheet(
        d, meta, list(range(0, 10)),
        "vol10 Non-3011 Neurite Raw EM Audit (Part 1/2): S1 Pure Z-Endpoint (#1-#5) & S2 Oblique/Side-by-Side Low-Aff (#6-#10)",
        Path("/tmp/fig13_vol10_neurite_audit_S1_S2.png"),
    )
    render_sheet(
        d, meta, list(range(10, 20)),
        "vol10 Non-3011 Neurite Raw EM Audit (Part 2/2): S3 Moderate/High-Aff (#11-#15) & S4 Thin Axons (#16-#20)",
        Path("/tmp/fig14_vol10_neurite_audit_S3_S4.png"),
    )


if __name__ == "__main__":
    main()
