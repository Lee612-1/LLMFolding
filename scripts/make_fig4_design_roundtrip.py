"""Figure 5 (Large-Font, High-Clarity Experiment 4):
Designed at 9.0 x 3.5 in for 0.98\textwidth inclusion!
Panel A: Fold-Class Designability Gap (All-alpha vs. Mixed alpha/beta & All-beta).
Panel B: Shared-Reference Round-Trip (explicitly distinguishing MPNN vs. LLM-own inverse-folded sequences!).
"""
from __future__ import annotations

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
    "font.size": 10.0,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.4,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#DDDDDD",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})

C_CLAUDE = "#1F6F8B"
C_GEMINI = "#D95F02"
C_GRAY   = "#6C757D"
C_FAIL   = "#C92A2A"


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#AAAAAA", zorder=0)
    ax.set_axisbelow(True)


def make_fig4():
    des = pd.read_csv(V3_ROOT / "results/study3a_design/study3a_designability_summary.csv")
    ref = pd.read_csv(V3_ROOT / "results/study3a_design/study3a_roundtrip_summary.csv")
    best_m = (
        des[des["seq_source"].str.startswith("mpnn")]
        .sort_values("sc_tm", ascending=False)
        .groupby(["model", "design_id"], as_index=False)
        .first()
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.2, 3.55), gridspec_kw={"width_ratios": [1.0, 1.12]}
    )
    plt.subplots_adjust(wspace=0.28)

    # --- Panel A: Fold-Class Designability ---
    classes = [("all_alpha", "All-α\nBundles"), ("alpha_beta", "Mixed\nα/β"), ("all_beta", "All-β\nFolds")]
    x = np.arange(len(classes))
    w = 0.35

    for idx, (mkey, mlabel, col) in enumerate([
        ("claude-opus-5-5", "Claude (n=3/class)", C_CLAUDE),
        ("gemini-4-neon", "Gemini (n=3/class)", C_GEMINI),
    ]):
        off = -w / 2 if idx == 0 else w / 2
        means = []
        for ci, (fc, _) in enumerate(classes):
            vals = best_m[(best_m["model"] == mkey) & (best_m["fold_class"] == fc)]["sc_tm"].values
            mv = float(vals.mean())
            means.append(mv)
            jit = np.linspace(-0.075, 0.075, len(vals))
            ax1.scatter(np.full(len(vals), ci + off) + jit, vals, s=38, facecolors="white", edgecolors=col, linewidth=1.6, zorder=5)
            ax1.text(
                ci + off, max(mv, vals.max()) + 0.038, f"{mv:.2f}",
                ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85), zorder=6
            )
        ax1.bar(x + off, means, width=w, color=col, alpha=0.84, edgecolor="white", linewidth=0.7, label=mlabel, zorder=3)

    ax1.axhline(0.50, color=C_GRAY, linestyle=":", linewidth=1.1, zorder=2)
    ax1.text(2.48, 0.47, "Designable (0.50)", ha="right", va="top", fontsize=8.3, color="#444444",
             bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.85), zorder=4)
    ax1.text(
        1.45, 0.96, "AUROC = 1.00\n(All-α 0.89 vs. β 0.48)",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#1A1A1A",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF8E7", edgecolor="#E6A23C", lw=0.9), zorder=6
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in classes], fontsize=9.2)
    ax1.set_xlim(-0.52, 2.52)
    ax1.set_ylim(0.0, 1.13)
    ax1.set_ylabel("Designability (scTM)")
    ax1.set_title("A. Designability by Fold Class (18 Designs)")
    ax1.legend(loc="lower left", fontsize=8.3)
    clean_axes(ax1)

    # --- Panel B: Shared-Reference Round-Trip (MPNN vs. Own LLM-InvFold clearly separated!) ---
    ax2.plot([0.1, 1.0], [0.1, 1.0], color="#444444", linestyle="--", linewidth=1.2, zorder=2)
    ax2.fill_between([0.1, 1.0], [0.1, 1.0], [0.1, 0.1], color="#FEF2F2", alpha=0.45, zorder=0)
    ax2.text(0.84, 0.91, "Equal (y = x)", rotation=35, ha="center", va="center", fontsize=8.4, color="#444444", fontweight="semibold")

    ref["is_inv"] = ~ref["seq_source"].str.startswith("mpnn")
    for mkey, mshort, col in [("claude-opus-5-5", "Claude", C_CLAUDE), ("gemini-4-neon", "Gemini", C_GEMINI)]:
        sub_m = ref[(ref["model"] == mkey) & (~ref["is_inv"])]
        sub_i = ref[(ref["model"] == mkey) & (ref["is_inv"])]
        ax2.scatter(sub_m["sc_tm"], sub_m["tm_vs_design"], s=68, color=col, marker="o",
                    edgecolors="white", linewidth=0.9, alpha=0.95, zorder=5, label=f"{mshort} (MPNN seq)")
        if len(sub_i) > 0:
            ax2.scatter(sub_i["sc_tm"], sub_i["tm_vs_design"], s=74, color=col, marker="^",
                        edgecolors="#111111", linewidth=0.9, alpha=0.95, zorder=6, label=f"{mshort} (Own InvFold)")
        for _, r in sub_m[sub_m["sc_tm"] > 0.85].iterrows():
            ax2.plot([r["sc_tm"], r["sc_tm"]], [r["sc_tm"], r["tm_vs_design"]], color=col, linestyle=":", linewidth=1.1, alpha=0.6, zorder=3)

    ax2.text(
        0.845, 0.69, "17/18 drop\n(12/12 backbones)\nOwn InvFold: 5/6",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#F87171", lw=0.85), zorder=6
    )

    ax2.axhline(0.50, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=2)
    ax2.set_xlim(0.46, 1.00)
    ax2.set_ylim(0.10, 1.00)
    ax2.set_xlabel("ESMFold vs. Design: $\\mathrm{TM}(S_{\\mathrm{ESM}}, S_{\\mathrm{design}})$")
    ax2.set_ylabel("Blind LLM vs. Design: $\\mathrm{TM}(S_{\\mathrm{LLM}}, S_{\\mathrm{design}})$")
    ax2.set_title("B. Shared-Reference Round-Trip (18 Seqs)")
    ax2.legend(loc="upper left", ncol=1, fontsize=8.0, handletextpad=0.3, borderpad=0.32)
    clean_axes(ax2)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_design_roundtrip.{ext}")
    plt.close(fig)
    print("Saved large-font fig4_design_roundtrip.{pdf,png}")


if __name__ == "__main__":
    make_fig4()
