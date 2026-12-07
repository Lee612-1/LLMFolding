#!/usr/bin/env python3
"""Build ultra-clean, airy, print-native Figure 1 teaser from hero 3D schematic art + crisp vector typography."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ART_PATH = ROOT / "paper" / "figures" / "figures" / "fig1_hero_art_raw.jpg"
OUT_DIRS = [ROOT / "paper" / "figures" / "figures", ROOT / "paper" / "figures"]


def main():
    im = Image.open(ART_PATH).convert("RGB")
    arr = np.asarray(im)
    # Cleanly whiten near-white JPEG background so embedded raster blends seamlessly onto PDF white
    bg = np.all(arr > 246, axis=-1)
    arr = arr.copy()
    arr[bg] = 255

    # Crop vertical band y=[110..665] -> 1376 x 555 (crisp 2.48:1 horizontal ratio with generous air)
    y0, y1 = 110, 665
    crop = arr[y0:y1, :, :]
    H, W, _ = crop.shape

    fig = plt.figure(figsize=(10.5, 4.25), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(crop, extent=[0, W, H, 0], interpolation="lanczos")
    ax.set_xlim(10, W - 10)
    ax.set_ylim(H + 18, -28)
    ax.axis("off")

    # Color palette matching the artwork
    C_DARK = "#1c2833"
    C_MUTED = "#4a5d6e"
    C_TEAL = "#137a6f"
    C_CORAL = "#c84639"
    C_AMBER = "#c2741a"
    C_BLUE = "#24527a"

    # Top titles (aligned pixel-perfectly above protein & each of the 3 cards: x = 213, 595.5, 900.5, 1205.5)
    y_title = 30
    y_sub = 62
    ax.text(213.0, y_title, "3D Protein Geometry", ha="center", va="center", fontsize=12.0, fontweight="bold", color=C_DARK)
    ax.text(213.0, y_sub, "Distance vs. Directed Turns", ha="center", va="center", fontsize=9.4, color=C_MUTED)

    ax.text(595.5, y_title, "Stage 1: 3D Probing", ha="center", va="center", fontsize=12.0, fontweight="bold", color=C_BLUE)
    ax.text(595.5, y_sub, "Predict from Identical Bytes", ha="center", va="center", fontsize=9.4, color=C_MUTED)

    ax.text(900.5, y_title, "Stage 2: Attribution", ha="center", va="center", fontsize=12.0, fontweight="bold", color=C_TEAL)
    ax.text(900.5, y_sub, "Perturb One Evidence Source", ha="center", va="center", fontsize=9.4, color=C_MUTED)

    ax.text(1205.5, y_title, "Stage 3: Echoing", ha="center", va="center", fontsize=12.0, fontweight="bold", color=C_CORAL)
    ax.text(1205.5, y_sub, "Perturb Solver Feedback", ha="center", va="center", fontsize=9.4, color=C_MUTED)

    # Compact two-line legend cleanly under the protein ribbon (x=213)
    ax.text(
        213.0, 520,
        "Teal dashed: distance $d$\nCoral / Amber: directed turns $\\theta_{ij},\\,\\theta_{ji}$",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_DARK, linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7f9fa", ec="#d5dde2", lw=0.8),
    )

    # Crisp captions neatly inside the bottom air of each card (100% clear of the return arrow!)
    ax.text(595.5, 386, "LLMs vs. 656K Comparator", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_DARK)
    ax.text(900.5, 386, "Mask · Permute · Rewire", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_DARK)
    ax.text(1205.5, 386, "3D Coordinate Solver", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_DARK)

    # Bottom return arrow label ("Reasoning vs. Echoing") centered cleanly under the feedback loop (x=900.5)
    ax.text(
        900.5, 520,
        "Returned Solver Angles (+0°, ±15°, ±45°, ±90°, Wrong Protein)\n→ Genuine 3D Reasoning or Blind Echoing?",
        ha="center", va="center", fontsize=9.1, fontweight="bold", color=C_CORAL, linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.36", fc="#fdf4f2", ec="#e6b0aa", lw=0.9),
    )

    for od in OUT_DIRS:
        od.mkdir(parents=True, exist_ok=True)
        fig.savefig(od / "fig1_overview_3d_geometry.pdf", bbox_inches="tight", pad_inches=0.04)
        fig.savefig(od / "fig1_overview_3d_geometry.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved redesigned clean Figure 1 -> fig1_overview_3d_geometry.{pdf,png}")


if __name__ == "__main__":
    main()
