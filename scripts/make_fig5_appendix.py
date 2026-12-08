"""Generate Appendix Figure 6 (Supplementary Diagnostics):
Panel A: Study 2 local distance accuracy (lDDT) across all 6 conditions + anchored gap RMSD inset.
Panel B: Study 3A LLM inverse-folding designability vs. ProteinMPNN oracle across fold classes.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

V3_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = V3_ROOT / "figures"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})

C_CLAUDE = "#1F6F8B"
C_GEMINI = "#D95F02"
C_CLAUDE_L = "#7FB3C8"
C_GEMINI_L = "#F4A261"
C_GRAY = "#6C757D"


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#AAAAAA", zorder=0)
    ax.set_axisbelow(True)


def make_fig5():
    st = json.loads((V3_ROOT / "results/stats_all_studies.json").read_text())
    s2 = st["study2"]
    s3a = st["study3a"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 4.15), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    plt.subplots_adjust(wspace=0.26)

    # --- Panel A: Study 2 lDDT across all 6 conditions ---
    conds = [
        ("C0_seq_only", "Seq\nOnly"),
        ("C3_sparse20_anchors", "Sparse\n20%"),
        ("C2_gap30_anchored", "30-aa\nGap"),
        ("C1_gap12_anchored", "12-aa\nGap"),
        ("C4_oracle_binary_contact", "Binary\n(0 coord)"),
        ("C5_oracle_dist_contact", "Dist.\n(0 coord)"),
    ]
    x = np.arange(len(conds))
    w = 0.34
    for idx, (mkey, mlbl, col) in enumerate([
        ("claude-opus-5-5", "Claude-Opus-5.5", C_CLAUDE),
        ("gemini-4-neon", "Gemini-4-Neon", C_GEMINI),
    ]):
        off = -w / 2 if idx == 0 else w / 2
        means, lo_e, hi_e = [], [], []
        for ck, _ in conds:
            m, lo, hi = s2[mkey][ck]["lddt_ci"]
            means.append(m); lo_e.append(m - lo); hi_e.append(hi - m)
        ax1.bar(x + off, means, width=w, color=col, alpha=0.90, edgecolor="white", label=mlbl, zorder=3)
        ax1.errorbar(x + off, means, yerr=[lo_e, hi_e], fmt="none", ecolor="#222222", elinewidth=0.95, capsize=2.5, zorder=4)
        for bx, mv, eh in zip(x + off, means, hi_e):
            ax1.text(bx, mv + eh + 0.015, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#222222")

    ax1.axvspan(3.55, 5.48, color="#EDF6F9", alpha=0.80, zorder=1)
    ax1.text(
        0.58, 1.00,
        "Anchor-Frame (Local) Gap RMSD:\n12-aa: 9.9 (4.1) Å C / 4.4 (2.8) Å G\n30-aa: 19.9 (9.1) Å C / 9.2 (5.8) Å G",
        ha="center", va="top", fontsize=6.7, color="#1A1A1A",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF8E7", edgecolor="#E6A23C", lw=0.75),
        zorder=6
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in conds], fontsize=8.0)
    ax1.set_xlim(-0.52, 5.55)
    ax1.set_ylim(0.0, 1.18)
    ax1.set_ylabel("Local Distance Accuracy (lDDT)")
    ax1.set_title("A. Exp. 1 Local Accuracy (lDDT) Across All 6 Regimes")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.8)
    clean_axes(ax1)

    # --- Panel B: Study 3A ProteinMPNN vs. LLM Inverse Folding scTM ---
    classes = [("all_alpha", "All-α"), ("alpha_beta", "Mixed α/β"), ("all_beta", "All-β")]
    x2 = np.arange(len(classes))
    w2 = 0.19
    series = [
        ("Claude + MPNN", C_CLAUDE, "designability_best_mpnn_by_model_class", "claude-opus-5-5"),
        ("Claude + Own InvFold", C_CLAUDE_L, "designability_llminv_by_model_class", "claude-opus-5-5"),
        ("Gemini + MPNN", C_GEMINI, "designability_best_mpnn_by_model_class", "gemini-4-neon"),
        ("Gemini + Own InvFold", C_GEMINI_L, "designability_llminv_by_model_class", "gemini-4-neon"),
    ]
    for i, (lbl, col, skey, mkey) in enumerate(series):
        off = (i - 1.5) * w2
        vals = [s3a[skey][mkey][fc]["sc_tm_mean"] for fc, _ in classes]
        ax2.bar(x2 + off, vals, width=w2 * 0.92, color=col, edgecolor="white", linewidth=0.5, label=lbl, zorder=3)
        for bx, v in zip(x2 + off, vals):
            ax2.text(bx, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#222222")

    ax2.axhline(0.50, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in classes], fontsize=8.5)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("Mean ESMFold Designability (scTM)")
    ax2.set_title("B. Exp. 4: Oracle MPNN vs. LLM Inverse Folding")
    ax2.legend(loc="upper right", ncol=2, fontsize=7.2, columnspacing=0.6, handletextpad=0.3)
    clean_axes(ax2)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_appendix_diagnostics.{ext}")
    plt.close(fig)
    print("Saved fig5_appendix_diagnostics.{pdf,png}")


if __name__ == "__main__":
    make_fig5()
