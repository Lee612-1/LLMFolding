"""Redesigned Figure 1 (Crystal-Clear Overview Schematic):
Panel A: Conceptual Illustration of the Proposal-Basin Diagnostic Framework (clean 2-stage flow).
Panel B: Ultra-clear 3-column Capability Matrix explaining WHY LLM protein tasks split cleanly!
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

V3_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = V3_ROOT / "figures"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


def make_fig0():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.35), gridspec_kw={"width_ratios": [1.05, 1.25]}
    )
    plt.subplots_adjust(wspace=0.10)

    # =========================================================================
    # PANEL A: Conceptual Illustration of the Proposal-Basin Framework
    # =========================================================================
    xs = np.linspace(-8.2, 8.2, 700)
    funnel = -2.85 * np.exp(-0.5 * (xs / 1.40) ** 2)
    rug = 0.22 * np.sin(2.5 * xs) * np.exp(-0.02 * xs ** 2) + 0.13 * np.cos(4.7 * xs)
    mask = 1.0 - np.exp(-0.5 * (xs / 1.8) ** 2)
    ys = 2.55 + funnel + mask * rug

    ax1.axvspan(-2.2, 2.2, color="#E8F8F5", alpha=0.85, zorder=0)
    ax1.axvspan(-8.2, -2.2, color="#FDF2F2", alpha=0.45, zorder=0)
    ax1.axvspan(2.2, 8.2, color="#FDF2F2", alpha=0.45, zorder=0)
    ax1.axvline(-2.2, color="#2A9D8F", linestyle="--", linewidth=1.0, alpha=0.75, zorder=1)
    ax1.axvline(2.2, color="#2A9D8F", linestyle="--", linewidth=1.0, alpha=0.75, zorder=1)

    ax1.plot(xs, ys, color="#222222", linewidth=2.1, zorder=3)
    ax1.fill_between(xs, -0.65, ys, color="#F3F4F6", alpha=0.45, zorder=1)

    ax1.scatter([0.0], [ys[np.argmin(np.abs(xs))]], s=140, marker="*", color="#0F766E",
                edgecolors="white", linewidth=0.7, zorder=6)
    ax1.text(0.0, 0.25, "Native\nFold", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F766E")

    # Region captions at bottom
    ax1.annotate("", xy=(-2.15, -0.35), xytext=(2.15, -0.35),
                 arrowprops=dict(arrowstyle="<->", color="#0F766E", lw=1.3))
    ax1.text(0.0, -0.52, "Near-Native Neighborhood\n(Strong scoring on clean folds;\nself-verification still fragile)",
             ha="center", va="top", fontsize=7.2, fontweight="bold", color="#0F766E")

    # 1. Specialized Neural Folder
    ax1.annotate(
        "Specialized Neural Folder\n(Amortized Seq → 3D Map)\nLands near native (0.91 TM)",
        xy=(0.90, 0.55), xytext=(2.45, 4.15),
        ha="left", va="center", fontsize=7.3, fontweight="bold", color="#312E81",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EEF2FF", edgecolor="#6366F1", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#4338CA", lw=1.7, connectionstyle="arc3,rad=0.16"),
        zorder=7
    )

    # 2. Blind LLM Folding
    bx = -5.9
    by = ys[np.argmin(np.abs(xs - bx))]
    ax1.scatter([bx], [by], s=70, color="#DC2626", marker="X", edgecolors="#111111", lw=0.6, zorder=6)
    ax1.annotate(
        "LLM Blind Monomer Folding\nMean 13.5–17.1 Å away\n(0.22–0.26 TM; Exp. 1)",
        xy=(bx, by + 0.14), xytext=(-7.95, 4.15),
        ha="left", va="center", fontsize=7.3, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF2F2", edgecolor="#F87171", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.4),
        zorder=7
    )

    # 3. 3-Helix Gen-Verify
    ex = -2.75
    ey = ys[np.argmin(np.abs(xs - ex))]
    ax1.scatter([ex], [ey], s=65, color="#D95F02", marker="D", edgecolors="white", lw=0.7, zorder=6)
    ax1.annotate(
        "3-Helix Gen-Verify (Exp. 3)\nProposals ~2.3–3.0 Å +\n0.10–0.12 TM verifier regret",
        xy=(ex, ey - 0.12), xytext=(-7.95, 0.92),
        ha="left", va="center", fontsize=7.2, fontweight="bold", color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFF7ED", edgecolor="#FB923C", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#D95F02", lw=1.35, connectionstyle="arc3,rad=0.18"),
        zorder=7
    )

    # 4. Oracle Contact Reconstruction
    ax1.annotate(
        "Oracle Contacts (Exp. 1)\nPython MDS + L-BFGS\n→ 0.89–0.92 std TM",
        xy=(0.25, 1.35), xytext=(2.60, 1.10),
        ha="left", va="center", fontsize=7.2, fontweight="bold", color="#075985",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#E0F2FE", edgecolor="#38BDF8", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#0284C7", lw=1.4, connectionstyle="arc3,rad=-0.12"),
        zorder=7
    )

    ax1.set_xlim(-8.2, 8.2)
    ax1.set_ylim(-1.35, 4.95)
    ax1.set_xticks([-5.9, -2.2, 0, 2.2, 5.9])
    ax1.set_xticklabels(["Far\n(13–17 Å)", "Rim", "0 Å\n(Native)", "Rim", "Far\n(13–17 Å)"], fontsize=7.6)
    ax1.set_yticks([])
    ax1.set_ylabel("Conceptual Folding Landscape", fontsize=8.8, fontweight="bold")
    ax1.set_xlabel("Structural Distance from Native Fold (Conceptual)", fontsize=8.4)
    ax1.set_title("A. Conceptual Illustration: The Proposal–Basin Framework", fontsize=9.8, fontweight="bold", pad=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # =========================================================================
    # PANEL B: Crystal-Clear 3-Column Capability Matrix
    # =========================================================================
    ax2.axis("off")
    ax2.set_xlim(0, 10.6)
    ax2.set_ylim(0, 10.2)
    ax2.set_title("B. Why LLM Protein Tasks Split: Capability Matrix", fontsize=9.8, fontweight="bold", pad=8)

    # Column headers
    hdr_y = 9.45
    hdr_bg = patches.FancyBboxPatch(
        (0.05, hdr_y - 0.38), 10.50, 0.76,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#1E293B", edgecolor="#1E293B", linewidth=0.8
    )
    ax2.add_patch(hdr_bg)
    ax2.text(0.25, hdr_y, "Protein Task", fontsize=8.1, fontweight="bold", color="white", va="center", ha="left")
    ax2.text(4.35, hdr_y, "What Is Given?", fontsize=8.1, fontweight="bold", color="white", va="center", ha="center")
    ax2.text(7.10, hdr_y, "Global Contact\nProposal?", fontsize=7.6, fontweight="bold", color="white", va="center", ha="center")
    ax2.text(9.35, hdr_y, "LLM\nOutcome", fontsize=7.6, fontweight="bold", color="white", va="center", ha="center")

    rows = [
        ("Inverse Folding\n(Uehara et al.; Exp. 4)", "Fixed 3D backbone", "No", "Strong", "#F0FDF4", "#15803D", "#DCFCE7"),
        ("Docking / Side-Chains\n/ Anchored Gaps", "3D scaffolds or\nflanking anchors", "No", "0.70–0.96\nTM (Exp. 1)", "#F0FDF4", "#15803D", "#DCFCE7"),
        ("All-α Backbone\nDesign (Exp. 4)", "Analytic helical\nfold equations", "No", "0.86–0.93\nscTM", "#F0FDF4", "#15803D", "#DCFCE7"),
        ("Contact-Guided\nFolding (Exp. 1)", "Oracle contacts\n(0 coordinates)", "No", "0.89–0.92\nstd TM", "#F0F9FF", "#0369A1", "#E0F2FE"),
        ("Mixed α/β & All-β\nDesign (Exp. 4)", "Prescribed twisted\nβ-sheet topology", "Partial", "0.34–0.57\nscTM", "#FFF7ED", "#C2410C", "#FFEDD5"),
        ("Global Monomer\nFolding (Exp. 1)", "1D sequence\nONLY", "YES", "0.22–0.26\nTM (Fails)", "#FEF2F2", "#B91C1C", "#FEE2E2"),
    ]

    y_start = 8.15
    step = 1.48
    for idx, (task, given, prop, out, row_bg, fg, pill_bg) in enumerate(rows):
        y = y_start - idx * step
        rect = patches.FancyBboxPatch(
            (0.05, y - 0.62), 10.50, 1.24,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=row_bg, edgecolor="#CBD5E1", linewidth=0.85
        )
        ax2.add_patch(rect)
        # Task
        ax2.text(0.25, y, task, fontsize=7.7, fontweight="bold", color="#0F172A", va="center", ha="left")
        # Given
        ax2.text(4.35, y, given, fontsize=7.4, color="#334155", va="center", ha="center")
        # Proposal pill
        p_col = "#15803D" if prop == "No" else ("#C2410C" if prop == "Partial" else "#B91C1C")
        p_bg = "#DCFCE7" if prop == "No" else ("#FFEDD5" if prop == "Partial" else "#FEE2E2")
        ax2.text(
            7.10, y, prop, fontsize=7.7, fontweight="bold", color=p_col,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.26", facecolor=p_bg, edgecolor=p_col, lw=0.85)
        )
        # Outcome pill
        ax2.text(
            9.35, y, out, fontsize=7.4, fontweight="bold", color=fg,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=fg, lw=0.85)
        )

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig0_mechanism_overview.{ext}")
    plt.close(fig)
    print("Saved redesigned fig0_mechanism_overview.{pdf,png}")


if __name__ == "__main__":
    make_fig0()
