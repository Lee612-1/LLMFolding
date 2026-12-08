"""Appendix Figure 6 (Large-Font Supplementary Diagnostics):
Panel A: Experiment 1 local distance accuracy (Calpha-only lDDT) across all 6 conditions.
Panel B: Experiment 4 ProteinMPNN vs. LLM-own inverse folding designability.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

V3_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = V3_ROOT / "figures"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 10.0,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.4,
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
        1, 2, figsize=(9.4, 3.55), gridspec_kw={"width_ratios": [1.32, 1.0]}
    )
    plt.subplots_adjust(wspace=0.26)

    conds = [
        ("C0_seq_only", "Seq\nOnly"),
        ("C3_sparse20_anchors", "Sparse\n20%"),
        ("C2_gap30_anchored", "30-aa\nGap"),
        ("C1_gap12_anchored", "12-aa\nGap"),
        ("C4_oracle_binary_contact", "Binary\n(0 coord)"),
        ("C5_oracle_dist_contact", "Dist.\n(0 coord)"),
    ]
    x = np.arange(len(conds))
    w = 0.35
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
        ax1.errorbar(x + off, means, yerr=[lo_e, hi_e], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.6, zorder=4)
        for bx, mv, eh in zip(x + off, means, hi_e):
            ax1.text(bx, mv + eh + 0.022, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#222222")

    ax1.axvspan(3.55, 5.48, color="#EDF6F9", alpha=0.80, zorder=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in conds], fontsize=8.6)
    ax1.set_xlim(-0.52, 5.55)
    ax1.set_ylim(0.0, 1.18)
    ax1.set_ylabel("Local Accuracy ($C_\\alpha$-lDDT)")
    ax1.set_title("A. Exp. 1 Local Accuracy Across 6 Conditions")
    ax1.legend(loc="upper left", ncol=2, fontsize=8.3)
    clean_axes(ax1)

    classes = [("all_alpha", "All-α"), ("alpha_beta", "Mixed α/β"), ("all_beta", "All-β")]
    x2 = np.arange(len(classes))
    w2 = 0.195
    series = [
        ("Claude + MPNN", C_CLAUDE, "designability_best_mpnn_by_model_class", "claude-opus-5-5"),
        ("Claude InvFold", C_CLAUDE_L, "designability_llminv_by_model_class", "claude-opus-5-5"),
        ("Gemini + MPNN", C_GEMINI, "designability_best_mpnn_by_model_class", "gemini-4-neon"),
        ("Gemini InvFold", C_GEMINI_L, "designability_llminv_by_model_class", "gemini-4-neon"),
    ]
    for i, (lbl, col, skey, mkey) in enumerate(series):
        off = (i - 1.5) * w2
        vals = [s3a[skey][mkey][fc]["sc_tm_mean"] for fc, _ in classes]
        ax2.bar(x2 + off, vals, width=w2 * 0.92, color=col, edgecolor="white", linewidth=0.5, label=lbl, zorder=3)
        for bx, v in zip(x2 + off, vals):
            ax2.text(bx, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#222222")

    ax2.axhline(0.50, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in classes], fontsize=9.2)
    ax2.set_ylim(0.0, 1.12)
    ax2.set_ylabel("Mean Designability (scTM)")
    ax2.set_title("B. Exp. 4: ProteinMPNN vs. LLM InvFold")
    ax2.legend(loc="upper right", ncol=2, fontsize=7.8, columnspacing=0.6, handletextpad=0.3)
    clean_axes(ax2)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_appendix_diagnostics.{ext}")
    plt.close(fig)
    print("Saved large-font fig5_appendix_diagnostics.{pdf,png}")


if __name__ == "__main__":
    make_fig5()
