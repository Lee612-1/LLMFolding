"""Figure 1 (Large-Font, High-Clarity Overview for Non-Specialists):
Designed at 8.8 x 3.25 in for 0.98\textwidth inclusion -> crisp ~8.5-9.5pt actual print text!
Panel A: Formal Error Decomposition (Total Error = Proposal Gap + Verifier Regret).
Panel B: Clean 4-row Task Matrix explaining why LLMs succeed on design/local tasks yet fail blind folding.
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
    "font.size": 10.0,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


def make_fig0():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.2, 3.35), gridspec_kw={"width_ratios": [1.02, 1.18]}
    )
    plt.subplots_adjust(wspace=0.18)

    # =========================================================================
    # PANEL A: Error Decomposition Bar (Experiment 3 Real Numbers + Framework!)
    # =========================================================================
    models = ["Claude-Opus-5.5\n(Self-Verify)", "Claude\n(+ CA-MPNN)", "Gemini-4-Neon\n(Self-Verify)", "Gemini\n(+ CA-MPNN)"]
    achieved = np.array([0.541, 0.650, 0.648, 0.730])
    regret   = np.array([0.115, 0.006, 0.104, 0.023])
    prop_gap = 1.0 - (achieved + regret)
    y = np.arange(len(models))[::-1]
    h = 0.56

    ax1.barh(y, achieved, height=h, color="#2A9D8F", edgecolor="white", linewidth=0.8, label="Achieved TM")
    ax1.barh(y, regret, left=achieved, height=h, color="#E76F51", edgecolor="white", linewidth=0.8, label="Verifier Regret")
    ax1.barh(y, prop_gap, left=achieved + regret, height=h, color="#CBD5E1", edgecolor="white", linewidth=0.8, label="Proposal Gap")

    for yi, a, r, p in zip(y, achieved, regret, prop_gap):
        ax1.text(a / 2, yi, f"{a:.2f}", ha="center", va="center", fontsize=9.2, fontweight="bold", color="white")
        if r >= 0.06:
            ax1.text(a + r / 2, yi, f"{r:.2f}", ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")
        ax1.text(a + r + p / 2, yi, f"{p:.2f}", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#334155")

    ax1.set_yticks(y)
    ax1.set_yticklabels(models, fontsize=8.9, fontweight="semibold")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax1.set_xticklabels(["0.0", "0.25", "0.50", "0.75", "1.0"], fontsize=8.8)
    ax1.set_xlabel("Fraction of Ideal Score (TM = 1.0)", fontsize=9.4, fontweight="semibold")
    ax1.set_title("A. Total Error = Proposal Gap + Verifier Regret", fontsize=10.2, fontweight="bold", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3, frameon=False, fontsize=8.6, handletextpad=0.4, columnspacing=0.9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # =========================================================================
    # PANEL B: Crisp 4-Row Capability Matrix (Big, Breathable Fonts!)
    # =========================================================================
    ax2.axis("off")
    ax2.set_xlim(0, 11.2)
    ax2.set_ylim(0, 10.0)
    ax2.set_title("B. Why LLM Protein Tasks Split Cleanly", fontsize=10.2, fontweight="bold", pad=8)

    hdr_y = 9.15
    ax2.add_patch(patches.FancyBboxPatch(
        (0.05, hdr_y - 0.55), 11.10, 1.10,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        facecolor="#1E293B", edgecolor="#1E293B"
    ))
    ax2.text(0.25, hdr_y, "Task", fontsize=9.1, fontweight="bold", color="white", va="center", ha="left")
    ax2.text(6.15, hdr_y, "Topology\nNeeded?", fontsize=8.6, fontweight="bold", color="white", va="center", ha="center")
    ax2.text(9.35, hdr_y, "LLM Outcome", fontsize=9.1, fontweight="bold", color="white", va="center", ha="center")

    rows = [
        ("Inverse Folding & Loops\n(Fixed / Anchored 3D)", "No", "Strong\n(0.70–0.96 TM)", "#F0FDF4", "#15803D", "#DCFCE7"),
        ("Contact-Guided Folding\n(Exp. 1; 0 Coords)", "No", "0.89–0.92 TM\n(Near Oracle)", "#F0F9FF", "#0369A1", "#E0F2FE"),
        ("De Novo Design (Exp. 4)\nAll-α vs. β-Folds", "Partial", "0.89 vs. 0.48\nscTM", "#FFF7ED", "#C2410C", "#FFEDD5"),
        ("Blind Monomer Folding\n(1D Sequence Only)", "YES", "0.22–0.26 TM\n(Stalls)", "#FEF2F2", "#B91C1C", "#FEE2E2"),
    ]

    y_start = 7.25
    step = 2.08
    for idx, (task, need, out, rbg, fg, pbg) in enumerate(rows):
        yc = y_start - idx * step
        ax2.add_patch(patches.FancyBboxPatch(
            (0.05, yc - 0.84), 11.10, 1.68,
            boxstyle="round,pad=0.04,rounding_size=0.18",
            facecolor=rbg, edgecolor="#CBD5E1", linewidth=0.9
        ))
        ax2.text(0.25, yc, task, fontsize=8.3, fontweight="bold", color="#0F172A", va="center", ha="left")
        p_col = "#15803D" if need == "No" else ("#C2410C" if need == "Partial" else "#B91C1C")
        p_fill = "#DCFCE7" if need == "No" else ("#FFEDD5" if need == "Partial" else "#FEE2E2")
        ax2.text(
            6.15, yc, need, fontsize=8.6, fontweight="bold", color=p_col, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=p_fill, edgecolor=p_col, lw=0.9)
        )
        ax2.text(
            9.35, yc, out, fontsize=8.3, fontweight="bold", color=fg, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=fg, lw=0.9)
        )

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig0_mechanism_overview.{ext}")
    plt.close(fig)
    print("Saved large-font fig0_mechanism_overview.{pdf,png}")


if __name__ == "__main__":
    make_fig0()
