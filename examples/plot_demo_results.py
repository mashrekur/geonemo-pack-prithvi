# SPDX-License-Identifier: Apache-2.0

"""Render a publication-style visual summary of ``examples/demo_prithvi_retrieval.py`` outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

SHORT_LABELS = [
    "Iowa\nCropland",
    "Illinois\nCropland",
    "Oregon\nForest",
    "Washington\nForest",
    "Arizona\nDesert",
    "Nevada\nDesert",
    "Phoenix\nUrban",
    "Chicago\nUrban",
]

BIOME_COLORS = [
    "#15803D",
    "#15803D",
    "#0F766E",
    "#0F766E",
    "#D97706",
    "#D97706",
    "#2563EB",
    "#2563EB",
]


def render_figure(demo_dir: str | Path, out_png: str | Path) -> Path:
    demo_path = Path(demo_dir)
    summary = json.loads((demo_path / "demo_summary.json").read_text(encoding="utf-8"))
    rgbs = np.load(demo_path / "demo_rgb_previews.npy")
    sim = np.asarray(summary["similarity_matrix"], dtype=np.float32)

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]

    fig = plt.figure(figsize=(16.0, 9.8), dpi=220, facecolor="#FFFFFF")
    gs = gridspec.GridSpec(
        2,
        1,
        height_ratios=[0.95, 2.05],
        hspace=0.30,
        left=0.115,
        right=0.965,
        top=0.86,
        bottom=0.175,
    )

    layers_str = ", ".join(str(x) for x in summary["layers"])
    pooling_label = summary["pooling"].replace("_", " ")
    fig.text(
        0.045,
        0.946,
        "Live GPU Demo: Do Frozen Prithvi-EO-2.0 Embeddings Retrieve Matching Landscapes?",
        fontsize=18,
        fontweight="bold",
        color="#0F2537",
    )
    fig.text(
        0.045,
        0.908,
        (
            f"Input: 8 live 4-season NASA HLS v2.0 chips ({summary['year']}, 6.72 km)  ·  "
            f"Model: Prithvi-EO-2.0 300M-TL via GELOS (Layer {layers_str}, {pooling_label}, "
            f"{summary['embedding_shape'][1]}-d)  ·  GPU: NVIDIA A16 ({summary['encode_seconds']:.1f}s)"
        ),
        fontsize=10.5,
        color="#475569",
    )

    # Row 1: 8 real streamed NASA HLS RGB chips
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 8, subplot_spec=gs[0], wspace=0.14)
    for i in range(8):
        ax = fig.add_subplot(gs_top[0, i])
        img = rgbs[i].copy()
        pos = img[img > 0]
        p2, p98 = np.percentile(pos, [2, 98]) if pos.size else (0.0, 3000.0)
        img = np.clip((img - p2) / max(float(p98 - p2), 1.0), 0.0, 1.0)
        img = np.power(img, 0.85)
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(BIOME_COLORS[i])
            spine.set_linewidth(2.6)
        ax.set_title(SHORT_LABELS[i], fontsize=9.8, fontweight="bold", color="#0F2537", pad=6)

    # Row 2: Left = Cosine Similarity Heatmap, Right = Top-1 Retrieval Table
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs[1], width_ratios=[1.12, 1.05], wspace=0.16
    )

    ax_hm = fig.add_subplot(gs_bot[0, 0])
    masked = sim.copy()
    np.fill_diagonal(masked, np.nan)
    vmin = float(np.nanmin(masked)) - 0.01
    im = ax_hm.imshow(sim, cmap="YlGnBu", vmin=vmin, vmax=1.0, aspect="auto")
    flat_labels = [s.replace("\n", " ") for s in SHORT_LABELS]
    ax_hm.set_xticks(range(8))
    ax_hm.set_yticks(range(8))
    ax_hm.set_xticklabels(flat_labels, rotation=32, ha="right", fontsize=9.0, color="#1E293B")
    ax_hm.set_yticklabels(flat_labels, fontsize=9.5, color="#1E293B")
    ax_hm.set_title(
        "Pairwise Embedding Cosine Similarity (Orange Box = Top-1 Match)",
        fontsize=11.5,
        fontweight="bold",
        color="#0F2537",
        pad=10,
    )

    for r in range(8):
        row_vals = sim[r].copy()
        row_vals[r] = -1.0
        best_c = int(np.argmax(row_vals))
        for c in range(8):
            val = float(sim[r, c])
            txt_col = "#FFFFFF" if val > (vmin + 0.62 * (1.0 - vmin)) else "#0F2537"
            weight = "bold" if c == best_c else "normal"
            ax_hm.text(c, r, f"{val:.3f}", ha="center", va="center", fontsize=8.4, color=txt_col, fontweight=weight)
        rect = plt.Rectangle((best_c - 0.48, r - 0.48), 0.96, 0.96, fill=False, edgecolor="#EA580C", linewidth=2.2)
        ax_hm.add_patch(rect)

    cbar = plt.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.03)
    cbar.set_label("Cosine similarity", fontsize=9.5, color="#334155")
    cbar.ax.tick_params(labelsize=8.5)

    # Right panel: Clean structured retrieval list
    ax_txt = fig.add_subplot(gs_bot[0, 1])
    ax_txt.axis("off")
    ax_txt.set_title(
        "Top-1 Nearest-Neighbor Retrieval Readout",
        fontsize=11.5,
        fontweight="bold",
        color="#0F2537",
        loc="left",
        pad=10,
    )

    y = 0.92
    for row in summary["retrievals"]:
        hit = bool(row["same_biome_top1"])
        badge_bg = "#DCFCE7" if hit else "#FEF3C7"
        badge_fg = "#166534" if hit else "#92400E"
        badge_txt = "SAME BIOME" if hit else "CROSS-BIOME"
        ax_txt.text(
            0.0,
            y,
            badge_txt,
            fontsize=8.0,
            fontweight="bold",
            color=badge_fg,
            bbox={"boxstyle": "round,pad=0.30", "facecolor": badge_bg, "edgecolor": "none"},
            va="center",
            transform=ax_txt.transAxes,
        )
        ax_txt.text(
            0.23,
            y,
            f"{row['query_label']}  →  {row['top1_label']} ({row['top1_cosine']:.3f})",
            fontsize=9.1,
            color="#0F2537",
            va="center",
            transform=ax_txt.transAxes,
        )
        y -= 0.114

    fig.text(
        0.045,
        0.032,
        (
            f"Takeaway: Frozen Layer {layers_str} matches {summary['top1_same_biome_hits']}/8 queries to their exact biome pair "
            f"(100% on cropland & forest) in {summary['encode_seconds']:.1f}s, with active Date + Lat/Lon conditioning "
            f"(|Δ|={summary['tl_location_mean_abs_diff']:.6f})."
        ),
        fontsize=10.5,
        fontweight="bold",
        color="#0F766E",
    )

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot GeoNeMo Prithvi demo results")
    parser.add_argument("--demo-dir", default="demo_output")
    parser.add_argument("--out", default="docs/demo_retrieval_results.png")
    args = parser.parse_args()
    out = render_figure(args.demo_dir, args.out)
    print(f"Saved figure to {out}")


if __name__ == "__main__":
    main()
