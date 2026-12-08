"""Generate publication-grade vector PDF & 300-DPI PNG figures for Studies 1A, 1B, 2, and 3B.

Style: Clean academic (Nature / NeurIPS), colorblind-safe palette,
zero overlapping labels, plain-English intuitive annotations for non-specialists.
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
FIG_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9.5,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.5,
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
C_ORACLE = "#4A4E69"
C_PASS   = "#2A9D8F"
C_FAIL   = "#C92A2A"
C_GRAY   = "#6C757D"


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#AAAAAA", zorder=0)
    ax.set_axisbelow(True)


# =============================================================================
# FIGURE 1: Study 2 — Anchoring & Zero-Coordinate Contact Decoupling
# =============================================================================
def make_fig1():
    stats = json.loads((V3_ROOT / "results/stats_studies_1_2_3b.json").read_text())["study2"]
    s2 = pd.read_csv(V3_ROOT / "results/study2_anchoring/study2_anchoring_summary.csv")
    nonllm = pd.read_csv(V3_ROOT / "results/study2_anchoring/control_nonllm_baseline.csv")
    esm_tm = stats["esmfold_mean_tm"]

    def boot_ci(vals, n_boot=4000, seed=42):
        rng = np.random.default_rng(seed)
        arr = np.asarray(vals, dtype=float)
        bs = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
        return float(arr.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.0, 4.40), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    plt.subplots_adjust(wspace=0.24)

    # --- Panel A: Grouped bars with 95% bootstrap CIs + Non-LLM Classical Baseline ---
    conds = [
        ("C0_seq_only", "Sequence\nOnly\n(C0)"),
        ("C3_sparse20_anchors", "20% Sparse\nAnchors\n(C3)"),
        ("C2_gap30_anchored", "30-aa Gap\nAnchored\n(C2)"),
        ("C1_gap12_anchored", "12-aa Gap\nAnchored\n(C1)"),
        ("C4_oracle_binary_contact", "Binary\nContacts\n(0 Coords)"),
        ("C5_oracle_dist_contact", "Distance\nContacts\n(0 Coords)"),
    ]
    x = np.arange(len(conds))
    w_pair = 0.34
    w_tri = 0.255

    for idx, (mkey, mlabel, col) in enumerate([
        ("claude-opus-5-5", "Claude-Opus-5.5", C_CLAUDE),
        ("gemini-4-neon", "Gemini-4-Neon", C_GEMINI),
    ]):
        xs_m, ws_m, means, err_lo, err_hi = [], [], [], [], []
        for ci, (ck, _) in enumerate(conds):
            m, lo, hi = stats[mkey][ck]["tm_ci"]
            means.append(m); err_lo.append(m - lo); err_hi.append(hi - m)
            if ci < 4:
                xs_m.append(ci + (-w_pair / 2 if idx == 0 else w_pair / 2))
                ws_m.append(w_pair)
            else:
                xs_m.append(ci + (-w_tri if idx == 0 else 0.0))
                ws_m.append(w_tri)
        xs_m = np.array(xs_m)
        ax1.bar(
            xs_m, means, width=ws_m, color=col, alpha=0.92,
            edgecolor="white", linewidth=0.6, label=mlabel, zorder=3
        )
        ax1.errorbar(
            xs_m, means, yerr=[err_lo, err_hi],
            fmt="none", ecolor="#222222", elinewidth=0.95, capsize=2.4, zorder=4
        )
        for bx, mv, eh in zip(xs_m, means, err_hi):
            ax1.text(
                bx, mv + eh + 0.016, f"{mv:.2f}",
                ha="center", va="bottom", fontsize=7.2, color="#222222", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.04", facecolor="white", edgecolor="none", alpha=0.75),
                zorder=6
            )

    # Non-LLM classical MDS + L-BFGS-B baseline on C4 & C5
    nl_xs, nl_m, nl_lo, nl_hi = [], [], [], []
    for ci, ck in [(4, "C4_oracle_binary_contact"), (5, "C5_oracle_dist_contact")]:
        vals = nonllm[nonllm["cond"] == ck]["tm"].values
        m, lo, hi = boot_ci(vals)
        nl_xs.append(ci + w_tri)
        nl_m.append(m); nl_lo.append(m - lo); nl_hi.append(hi - m)
    ax1.bar(
        nl_xs, nl_m, width=w_tri, color="#7C8594", alpha=0.92, hatch="//",
        edgecolor="#333333", linewidth=0.6, label="Non-LLM MDS+L-BFGS", zorder=3
    )
    ax1.errorbar(
        nl_xs, nl_m, yerr=[nl_lo, nl_hi],
        fmt="none", ecolor="#222222", elinewidth=0.95, capsize=2.4, zorder=4
    )
    for bx, mv, eh in zip(nl_xs, nl_m, nl_hi):
        ax1.text(
            bx, mv + eh + 0.016, f"{mv:.2f}",
            ha="center", va="bottom", fontsize=7.2, color="#374151", fontweight="bold"
        )

    ax1.axvspan(3.52, 5.48, color="#EDF6F9", alpha=0.80, zorder=1)
    ax1.text(
        4.50, 1.07, "Zero 3D Coordinates Given",
        ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1F5673",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E0F2FE", edgecolor="#7DD3FC", lw=0.7)
    )

    ax1.axhline(esm_tm, color=C_ORACLE, linestyle="--", linewidth=1.25, zorder=2)
    ax1.text(
        -0.44, esm_tm + 0.015, f"ESMFold v1 ({esm_tm:.3f})",
        fontsize=7.6, color=C_ORACLE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85),
        zorder=5
    )
    ax1.axhline(0.50, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=2)
    ax1.text(
        -0.44, 0.515, "Same-fold (0.50)",
        fontsize=7.4, color="#555555",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85),
        zorder=5
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in conds], fontsize=7.8)
    ax1.set_xlim(-0.52, 5.55)
    ax1.set_ylim(0.0, 1.22)
    ax1.set_ylabel("Global Fold Accuracy (TM-score)")
    ax1.set_title("A. Anchoring vs. Zero-Coordinate Contact Reconstruction (N=12)")
    ax1.legend(loc="upper left", ncol=3, frameon=True, bbox_to_anchor=(0.0, 1.00), fontsize=7.3, columnspacing=0.7, handletextpad=0.35)
    clean_axes(ax1)

    # --- Panel B: Per-target paired slopegraph (C0 -> C4 -> C5) ---
    stages = ["C0_seq_only", "C4_oracle_binary_contact", "C5_oracle_dist_contact"]
    sx = np.array([0.0, 1.0, 2.0])
    for mkey, mlabel, col, jitter in [
        ("claude-opus-5-5", "Claude-Opus-5.5 (12/12)", C_CLAUDE, -0.045),
        ("gemini-4-neon", "Gemini-4-Neon (11/12 paired)", C_GEMINI, +0.045),
    ]:
        sub = s2[(s2["model"] == mkey) & (s2["ok"] == True)]
        piv = sub.pivot(index="target_id", columns="cond", values="tm")
        first = True
        for tid, row in piv.iterrows():
            ys = [row.get(c, np.nan) for c in stages]
            if np.all(np.isfinite(ys)):
                ax2.plot(sx + jitter, ys, color=col, alpha=0.35, linewidth=1.1, zorder=2)
                ax2.scatter(
                    sx + jitter, ys, color=col, s=22, alpha=0.72, edgecolors="white",
                    linewidth=0.4, zorder=3, label=mlabel if first else None
                )
                first = False
        m_ys = [stats[mkey][c]["tm_ci"][0] for c in stages]
        ax2.plot(sx + jitter, m_ys, color=col, linewidth=2.5, marker="D", markersize=5.5,
                 markeredgecolor="white", markeredgewidth=0.7, zorder=5)

    ax2.axhline(esm_tm, color=C_ORACLE, linestyle="--", linewidth=1.2, zorder=1)
    ax2.axhline(0.50, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=1)
    ax2.annotate(
        "+0.63 to +0.70 TM\n(p < 5e-4, 0 coords!)",
        xy=(1.94, 0.92), xytext=(0.45, 1.02),
        fontsize=8.1, fontweight="bold", color="#1A1A1A",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF8E7", edgecolor="#E6A23C", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )
    ax2.annotate(
        "10CW_A: mirror flip\n(best-hand TM = 0.92)",
        xy=(2.045, 0.333), xytext=(1.10, 0.25),
        fontsize=7.3, color="#9C3D00", fontweight="semibold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF5EB", edgecolor="#F0B27A", lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_GEMINI, lw=0.9),
    )

    ax2.set_xticks(sx)
    ax2.set_xticklabels(["Sequence\nOnly (C0)", "Binary\nContacts (C4)", "Distance\nContacts (C5)"], fontsize=8.3)
    ax2.set_xlim(-0.28, 2.28)
    ax2.set_ylim(0.0, 1.18)
    ax2.set_ylabel("Per-Target TM-score")
    ax2.set_title("B. Per-Target Jump Across 12 Novel Proteins")
    ax2.legend(loc="lower right", bbox_to_anchor=(0.99, 0.01), fontsize=7.8)
    clean_axes(ax2)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_contact_decoupling.{ext}")
    plt.close(fig)
    print("Saved fig1_contact_decoupling.{pdf,png}")


# =============================================================================
# FIGURE 2: Studies 3B & 1A — Biophysical Verification Robustness
# =============================================================================
def make_fig2():
    s3b = pd.read_csv(V3_ROOT / "results/study3b_natural_funnel/study3b_natural_funnel_summary.csv")
    s1a = pd.read_csv(V3_ROOT / "results/study1_funnel/study1a_fragility_summary.csv")
    shuf = pd.read_csv(V3_ROOT / "results/study3b_natural_funnel/shuffled_control/study3b_shuffled_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.35), gridspec_kw={"width_ratios": [1.18, 1.0]})
    plt.subplots_adjust(wspace=0.25, top=0.83)

    # --- Panel A: Exp 2a Natural 2026 4-way Fold Recognition + Controls ---
    # 3 x-groups: Crystal (sigma0), Perturbed (sigma2), Shuffled Seq Control (sigma0)
    x = np.array([0.0, 1.0, 2.0])
    w = 0.205
    cl_s0 = (int(s3b[(s3b["model"]=="claude-opus-5-5")&(s3b["sigma"]=="sigma0")&(s3b["ok"]==True)]["llm_correct"].sum()), 8)
    cl_s2 = (int(s3b[(s3b["model"]=="claude-opus-5-5")&(s3b["sigma"]=="sigma2")&(s3b["ok"]==True)]["llm_correct"].sum()), 8)
    cl_sh = (int(shuf[shuf["model"]=="claude-opus-5-5"]["picked_native"].sum()), 8)

    ge_s0 = (int(s3b[(s3b["model"]=="gemini-4-neon")&(s3b["sigma"]=="sigma0")&(s3b["ok"]==True)]["llm_correct"].sum()), 8)
    ge_s2 = (int(s3b[(s3b["model"]=="gemini-4-neon")&(s3b["sigma"]=="sigma2")&(s3b["ok"]==True)]["llm_correct"].sum()),
             int(((s3b["model"]=="gemini-4-neon")&(s3b["sigma"]=="sigma2")&(s3b["ok"]==True)).sum()))
    ge_sh = (int(shuf[shuf["model"]=="gemini-4-neon"]["picked_native"].sum()), 8)

    handles_all, labels_all = [], []

    # Plot 4 bars at x=0,1 (MPNN, Claude, Gemini, Best Seq-Free Heuristic) and 2 bars at x=2 (Claude, Gemini)
    series_spec = [
        ("ProteinMPNN (Oracle)", C_ORACLE, None, [(0.0 - 1.5*w, (8, 8)), (1.0 - 1.5*w, (8, 8))]),
        ("Claude-Opus-5.5", C_CLAUDE, None, [(0.0 - 0.5*w, cl_s0), (1.0 - 0.5*w, cl_s2), (2.0 - 0.55*w, cl_sh)]),
        ("Gemini-4-Neon", C_GEMINI, None, [(0.0 + 0.5*w, ge_s0), (1.0 + 0.5*w, ge_s2), (2.0 + 0.55*w, ge_sh)]),
        ("Best Seq-Free (Burial)", "#8D99AE", "//", [(0.0 + 1.5*w, (6, 8)), (1.0 + 1.5*w, (3, 8))]),
    ]
    for lbl, col, hatch, pts in series_spec:
        bxs, ps, lo_e, hi_e, kns = [], [], [], [], []
        for bx, (k, n) in pts:
            p, lo, hi = wilson_ci(k, n)
            bxs.append(bx); ps.append(100*p); lo_e.append(100*(p-lo)); hi_e.append(100*(hi-p)); kns.append((k, n))
        bar = ax1.bar(
            bxs, ps, width=w*0.90, color=col, alpha=0.92,
            hatch=hatch, edgecolor="#333333" if hatch else "white", linewidth=0.6, label=lbl, zorder=3
        )
        handles_all.append(bar[0]); labels_all.append(lbl)
        ax1.errorbar(bxs, ps, yerr=[lo_e, hi_e], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.3, zorder=4)
        for bx, (k, n), pv, he in zip(bxs, kns, ps, hi_e):
            y_txt = min(pv + he + 2.2, 103.5) if pv < 99.5 else 103.5
            ax1.text(bx, y_txt, f"{k}/{n}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#222222")

    ax1.axvspan(1.52, 2.48, color="#FEF2F2", alpha=0.65, zorder=1)
    ax1.axhline(25.0, color=C_GRAY, linestyle="--", linewidth=1.1, zorder=2)
    ax1.text(
        1.00, 12.0, "4-way random chance (25%)", ha="center", fontsize=7.5, color="#444444",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88), zorder=5
    )
    ax1.text(
        2.00, 82.0, "Shuffled Seq\nControl (σ₀):\nDrops to 4/16\n(exact 25%)\nGe McNemar\np = 0.031",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#F87171", lw=0.85),
        zorder=6
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([
        "Crystal\n($\\sigma_0$ = 0.0 Å)",
        "Perturbed\n($\\sigma_2 \\approx$ 2.0 Å)",
        "Shuffled Seq\n($\\sigma_0$ Control)"
    ], fontsize=8.3)
    ax1.set_xlim(-0.50, 2.48)
    ax1.set_ylim(0, 117)
    ax1.set_ylabel("4-Way Recognition Accuracy (%)")
    ax1.set_title("A. Natural 2026 Folds vs. Decoys & Controls (N=8)")
    clean_axes(ax1)

    # --- Panel B: Exp 2b Synthetic 3-Helix Topological Isomers ---
    s_levels = ["sigma0", "sigma1", "sigma2"]
    sx = np.array([0.0, 1.0, 2.0])
    mpnn_sub = s1a[s1a["model"] == "claude-opus-5-5"]
    curves = [
        ("ProteinMPNN (Oracle)", C_ORACLE, "s", "--", -0.055, [
            (int(mpnn_sub[mpnn_sub["sigma"]==s]["mpnn_correct"].sum()), len(mpnn_sub[mpnn_sub["sigma"]==s]))
            for s in s_levels
        ]),
        ("Claude-Opus-5.5", C_CLAUDE, "^", "-", +0.055, [
            (int(s1a[(s1a["model"]=="claude-opus-5-5")&(s1a["sigma"]==s)]["llm_correct"].sum()), 16)
            for s in s_levels
        ]),
        ("Gemini-4-Neon", C_GEMINI, "o", "-", 0.0, [
            (int(s1a[(s1a["model"]=="gemini-4-neon")&(s1a["sigma"]==s)]["llm_correct"].sum()), 16)
            for s in s_levels
        ]),
    ]
    for lbl, col, mk, ls, jit, kns in curves:
        ps, lo_e, hi_e = [], [], []
        for k, n in kns:
            p, lo, hi = wilson_ci(k, n)
            ps.append(100 * p); lo_e.append(100 * (p - lo)); hi_e.append(100 * (hi - p))
        ax2.errorbar(
            sx + jit, ps, yerr=[lo_e, hi_e], color=col, marker=mk, linestyle=ls,
            linewidth=2.0, markersize=6.2, capsize=3.0, zorder=4
        )
        for idx_pt, (xv, pv) in enumerate(zip(sx + jit, ps)):
            if lbl.startswith("ProteinMPNN"):
                if idx_pt < 2:
                    continue
                ax2.text(xv - 0.14, pv + 4.8, "88%", ha="right", va="bottom", fontsize=7.8, fontweight="bold", color=col)
            elif lbl == "Gemini-4-Neon":
                if idx_pt < 2:
                    ax2.text(xv, pv + 3.8, "100%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=col)
                else:
                    ax2.text(xv + 0.11, pv - 6.8, "75%", ha="left", va="center", fontsize=7.9, fontweight="bold", color=col)
            else:
                if idx_pt == 0:
                    ax2.text(xv + 0.10, pv - 4.5, f"{pv:.0f}%", ha="left", va="center", fontsize=7.8, fontweight="bold", color=col)
                elif idx_pt == 1:
                    ax2.text(xv + 0.11, pv + 2.5, f"{pv:.0f}%", ha="left", va="center", fontsize=7.8, fontweight="bold", color=col)
                else:
                    ax2.text(xv + 0.11, pv + 1.5, f"{pv:.0f}%", ha="left", va="center", fontsize=7.8, fontweight="bold", color=col)

    ax2.annotate(
        "Gemini at σ₂ (~2 Å):\n16/16 → 12/16 (75%)\nPaired McNemar p = 0.125",
        xy=(1.97, 74.5), xytext=(0.48, 56.5),
        fontsize=7.5, fontweight="bold", color="#9C3D00",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF4ED", edgecolor=C_GEMINI, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_GEMINI, lw=1.1),
        zorder=6
    )
    ax2.axhline(50.0, color=C_GRAY, linestyle="--", linewidth=1.1, zorder=2)
    ax2.text(-0.24, 46.5, "2-way mirror chance (50%)", fontsize=7.6, color="#444444")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(["$\\sigma_0$ (0.0 Å)", "$\\sigma_1$ (~1.0 Å)", "$\\sigma_2$ (~2.0 Å)"], fontsize=8.5)
    ax2.set_xlim(-0.32, 2.38)
    ax2.set_ylim(42, 112)
    ax2.set_ylabel("2-Way Handedness Accuracy (%)")
    ax2.set_title("B. Synthetic 3-Helix Topological Isomers (N=16/σ)")
    clean_axes(ax2)

    fig.legend(
        handles_all, labels_all, loc="upper center", ncol=4,
        bbox_to_anchor=(0.5, 0.99), frameon=True, fontsize=8.1, columnspacing=1.0
    )

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_funnel_robustness.{ext}")
    plt.close(fig)
    print("Saved fig2_funnel_robustness.{pdf,png}")


# =============================================================================
# FIGURE 3: Study 1B — The Proposal-Basin Chasm & Verifier Regret
# =============================================================================
def make_fig3():
    st = json.loads((V3_ROOT / "results/stats_studies_1_2_3b.json").read_text())
    cand = pd.DataFrame(st["study1b_cand_anatomy"])
    sel_df = pd.read_csv(V3_ROOT / "results/study1_funnel/exp3_pool_selectors_comparison.csv")

    def boot_ci(vals, n_boot=4000, seed=42):
        rng = np.random.default_rng(seed)
        arr = np.asarray(vals, dtype=float)
        bs = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
        return float(arr.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.35), gridspec_kw={"width_ratios": [1.12, 1.25]}
    )
    plt.subplots_adjust(wspace=0.25)

    # --- Panel A: Same-Pool Selector Ladder (Random -> LLM Self-Verify -> External CA-MPNN -> Oracle Best) ---
    stages = [
        ("rand_tm", "Random\nPool Mean"),
        ("sel_tm", "LLM Self-\nVerify"),
        ("mpnn_tm", "External\nCA-MPNN"),
        ("oracle_tm", "Oracle Best\nin Pool"),
    ]
    x = np.arange(len(stages))
    w = 0.35
    for idx, (mkey, mlabel, col) in enumerate([
        ("claude-opus-5-5", "Claude-Opus-5.5 (n=12)", C_CLAUDE),
        ("gemini-4-neon", "Gemini-4-Neon (n=11)", C_GEMINI),
    ]):
        sub = sel_df[sel_df["model"] == mkey]
        means, lo_e, hi_e = [], [], []
        for ck, _ in stages:
            m, lo, hi = boot_ci(sub[ck].values)
            means.append(m); lo_e.append(m - lo); hi_e.append(hi - m)
        off = -w / 2 if idx == 0 else w / 2
        ax1.bar(x + off, means, width=w, color=col, alpha=0.92, edgecolor="white", label=mlabel, zorder=3)
        ax1.errorbar(x + off, means, yerr=[lo_e, hi_e], fmt="none", ecolor="#222222", elinewidth=0.95, capsize=2.5, zorder=4)
        for bx, mv, eh in zip(x + off, means, hi_e):
            ax1.text(bx, mv + eh + 0.016, f"{mv:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#222222")

    ax1.annotate(
        "Same 222 candidates:\nCA-MPNN hits 23/23 hand\n(+0.109 Cl, +0.082 Ge;\np = 0.014, 0.039 vs. LLM)",
        xy=(2.0, 0.82), xytext=(-0.44, 0.90),
        fontsize=7.3, fontweight="bold", color="#115E59",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F0FDFA", edgecolor="#2A9D8F", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.05, connectionstyle="arc3,rad=-0.16"),
    )
    ax1.axhline(0.50, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in stages], fontsize=8.1)
    ax1.set_xlim(-0.52, 3.52)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_ylabel("Mean TM-score (95% Bootstrap CI)")
    ax1.set_title("A. Same-Pool Verification: Random vs. LLM vs. CA-MPNN")
    ax1.legend(loc="lower right", fontsize=7.6)
    clean_axes(ax1)

    # --- Panel B: Candidate Basin RMSD vs. Selected TM Scatter ---
    ax2.axvspan(0.85, 2.30, color="#E8F8F5", alpha=0.75, zorder=1)
    ax2.axvspan(2.30, 4.35, color="#FDF2F2", alpha=0.55, zorder=1)
    ax2.axvline(2.30, color="#555555", linestyle="--", linewidth=1.2, zorder=2)

    in_all = cand[cand["oracle_rmsd"] <= 2.30]
    out_all = cand[cand["oracle_rmsd"] > 2.30]
    in_w = int(in_all["hand_ok"].sum())
    in_n = len(in_all)
    out_w = int(out_all["hand_ok"].sum())
    out_n = len(out_all)
    ax2.text(
        1.63, 1.048,
        f"Exploratory ≤2.3 Å Split\n({in_w}/{in_n} correct hand; p=0.41)",
        ha="center", va="top", fontsize=7.0, fontweight="bold", color="#115E59"
    )
    ax2.text(
        3.28, 1.048,
        f"Farther Proposals (>2.3 Å)\n({out_w}/{out_n} = {100*out_w/out_n:.0f}% correct hand)",
        ha="center", va="top", fontsize=7.2, fontweight="bold", color="#991B1B"
    )

    for mkey, mshort, col in [
        ("claude-opus-5-5", "Claude", C_CLAUDE),
        ("gemini-4-neon", "Gemini", C_GEMINI),
    ]:
        sub = cand[cand["model"] == mkey]
        won = sub[sub["hand_ok"] == True]
        lost = sub[sub["hand_ok"] == False]
        ax2.scatter(
            won["oracle_rmsd"], won["sel_tm"], s=58, color=col, marker="o",
            edgecolors="white", linewidth=0.8, alpha=0.95, zorder=4,
            label=f"{mshort}: Correct Hand"
        )
        ax2.scatter(
            lost["oracle_rmsd"], lost["sel_tm"], s=66, color=col, marker="X",
            edgecolors="#111111", linewidth=0.7, alpha=0.92, zorder=5,
            label=f"{mshort}: Wrong Hand (Regret)"
        )
        for _, r in lost.iterrows():
            ax2.plot([r["oracle_rmsd"], r["oracle_rmsd"]], [r["sel_tm"], r["oracle_tm"]],
                     color=col, linestyle=":", linewidth=1.0, alpha=0.65, zorder=3)
            ax2.scatter([r["oracle_rmsd"]], [r["oracle_tm"]], s=20, facecolors="none",
                        edgecolors=col, linewidth=0.9, zorder=3)

    ax2.annotate(
        "P10− (0.894 TM)",
        xy=(1.374, 0.894), xytext=(1.00, 0.72),
        fontsize=7.3, color="#8A3700", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#F0B27A", lw=0.6, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#8A3700", lw=0.85),
    )
    ax2.annotate(
        "P08+ (1.30 Å)\n0.88 → 0.44",
        xy=(1.303, 0.455), xytext=(1.02, 0.34),
        fontsize=7.1, color="#7F1D1D", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#F87171", lw=0.65, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#7F1D1D", lw=0.85),
    )
    ax2.annotate(
        "P02+ (1.89 Å)\n0.76 → 0.43",
        xy=(1.889, 0.450), xytext=(1.55, 0.56),
        fontsize=7.1, color="#1F4E78", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#60A5FA", lw=0.65, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#1F4E78", lw=0.85),
    )

    ax2.axhline(0.50, color=C_GRAY, linestyle=":", linewidth=1.0, zorder=2)
    ax2.set_xlim(0.95, 4.25)
    ax2.set_ylim(0.18, 1.07)
    ax2.set_xlabel("Best Generated Candidate RMSD to Native (Å)")
    ax2.set_ylabel("Final Selected Structure TM-score")
    ax2.set_title("B. Joint Proposal–Verification Failure (Hollow = Discarded Oracle)")
    ax2.legend(loc="lower center", ncol=2, fontsize=7.3, columnspacing=0.8, handletextpad=0.3)
    clean_axes(ax2)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_proposal_basin_chasm.{ext}")
    plt.close(fig)
    print("Saved fig3_proposal_basin_chasm.{pdf,png}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
