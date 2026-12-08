"""Updated Figure 5 (Study 3A -> Exp. 4):
Panel A: Parametric Designability Wall (18/18 valid).
Panel B: Shared-Reference Round-Trip Comparison (BOTH axes vs. S_design! Fixes Major 8 completely!).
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
    "font.size": 9.3,
    "axes.titlesize": 10.1,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.0,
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
        1, 2, figsize=(11.8, 4.35), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )
    plt.subplots_adjust(wspace=0.26)

    # --- Panel A: Parametric Designability Wall ---
    classes = [
        ("all_alpha", "All-α Bundles\n(Low Complexity)"),
        ("alpha_beta", "Mixed α/β\n(Sheet + Helix)"),
        ("all_beta", "All-β Folds\n(Twisted Sheets)"),
    ]
    x = np.arange(len(classes))
    w = 0.34

    for idx, (mkey, mlabel, col) in enumerate([
        ("claude-opus-5-5", "Claude-Opus-5.5 (n=3/class)", C_CLAUDE),
        ("gemini-4-neon", "Gemini-4-Neon (n=3/class)", C_GEMINI),
    ]):
        off = -w / 2 if idx == 0 else w / 2
        means = []
        for ci, (fc, _) in enumerate(classes):
            vals = best_m[(best_m["model"] == mkey) & (best_m["fold_class"] == fc)]["sc_tm"].values
            mv = float(vals.mean())
            means.append(mv)
            jit = np.linspace(-0.075, 0.075, len(vals))
            ax1.scatter(
                np.full(len(vals), ci + off) + jit, vals,
                s=34, facecolors="white", edgecolors=col, linewidth=1.5, zorder=5
            )
            ax1.text(
                ci + off, max(mv, vals.max()) + 0.035, f"{mv:.2f}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.85),
                zorder=6
            )
        ax1.bar(x + off, means, width=w, color=col, alpha=0.82, edgecolor="white", linewidth=0.6, label=mlabel, zorder=3)

    ax1.axhline(0.50, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=2)
    ax1.text(2.48, 0.482, "Designable (0.50)", ha="right", va="top", fontsize=7.5, color="#444444",
             bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85), zorder=4)

    ax1.annotate(
        "Complete Separation\nAll-α (0.89) vs. β-folds (0.48)\nAUROC = 1.00, p = 1.1e-4",
        xy=(0.95, 0.74), xytext=(0.78, 0.90),
        fontsize=7.8, fontweight="bold", color="#1A1A1A",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF8E7", edgecolor="#E6A23C", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0),
        zorder=6
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in classes], fontsize=8.4)
    ax1.set_xlim(-0.52, 2.52)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_ylabel("Designability (Best MPNN → ESMFold scTM)")
    ax1.set_title("A. Designability Across Fold Complexity (18/18 Valid)")
    ax1.legend(loc="lower left", fontsize=7.8)
    clean_axes(ax1)

    # --- Panel B: SHARED-REFERENCE Round-Trip Comparison (BOTH vs. S_design!) ---
    ax2.plot([0.1, 1.0], [0.1, 1.0], color="#444444", linestyle="--", linewidth=1.1, zorder=2)
    ax2.fill_between([0.1, 1.0], [0.1, 1.0], [0.1, 0.1], color="#FEF2F2", alpha=0.45, zorder=0)
    ax2.text(0.84, 0.91, "Equal Accuracy\n(y = x)", rotation=38, ha="center", va="center",
             fontsize=7.7, color="#444444", fontweight="semibold")

    fc_markers = {"all_alpha": "o", "alpha_beta": "s", "all_beta": "^"}
    fc_names = {"all_alpha": "All-α", "alpha_beta": "Mixed α/β", "all_beta": "All-β"}

    for mkey, mshort, col in [
        ("claude-opus-5-5", "Claude", C_CLAUDE),
        ("gemini-4-neon", "Gemini", C_GEMINI),
    ]:
        for fc, mk in fc_markers.items():
            sub = ref[(ref["model"] == mkey) & (ref["fold_class"] == fc)]
            if len(sub) == 0:
                continue
            ax2.scatter(
                sub["sc_tm"], sub["tm_vs_design"], s=62, color=col, marker=mk,
                edgecolors="white", linewidth=0.8, alpha=0.93, zorder=5,
                label=f"{mshort} ({fc_names[fc]})"
            )
            if fc == "all_alpha":
                for _, r in sub[sub["sc_tm"] > 0.85].iterrows():
                    ax2.plot([r["sc_tm"], r["sc_tm"]], [r["sc_tm"], r["tm_vs_design"]],
                             color=col, linestyle=":", linewidth=1.0, alpha=0.55, zorder=3)

    ax2.annotate(
        "Shared Reference ($S_{\\mathrm{design}}$):\n17 / 18 sequences degrade\n0.691 → 0.407 TM (p = 1.1e-5)",
        xy=(0.74, 0.56), xytext=(0.66, 0.69),
        fontsize=7.6, fontweight="bold", color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEF2F2", edgecolor="#F87171", lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_FAIL, lw=1.05, connectionstyle="arc3,rad=0.14"),
        zorder=6
    )
    ax2.annotate(
        "Own 0.94–0.96 scTM designs\ndrop to 0.34–0.41 TM",
        xy=(0.946, 0.365), xytext=(0.64, 0.16),
        fontsize=7.6, fontweight="bold", color="#1A1A1A",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#999999", lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=0.95),
        zorder=6
    )

    ax2.axhline(0.50, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=2)
    ax2.set_xlim(0.45, 1.00)
    ax2.set_ylim(0.10, 1.00)
    ax2.set_xlabel("ESMFold Refold Accuracy vs. Design: $\\mathrm{TM}(S_{\\mathrm{ESM}}, S_{\\mathrm{design}})$")
    ax2.set_ylabel("Blind LLM Accuracy vs. Design: $\\mathrm{TM}(S_{\\mathrm{LLM}}, S_{\\mathrm{design}})$")
    ax2.set_title("B. Shared-Reference Round-Trip Folding (18 Sequences)")
    ax2.legend(loc="upper left", ncol=1, fontsize=7.4, handletextpad=0.3, borderpad=0.35)
    clean_axes(ax2)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_design_roundtrip.{ext}")
    plt.close(fig)
    print("Saved shared-reference fig4_design_roundtrip.{pdf,png}")


if __name__ == "__main__":
    make_fig4()
