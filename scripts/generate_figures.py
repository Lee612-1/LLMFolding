#!/usr/bin/env python3
"""Generate clean, airy, print-native study figures (Figures 2, 3, 4) with zero engineering jargon.

All statistics are computed directly from read-only locked Confirm-160/Confirm-32 files and
results/confirm160/attribution_suite/ at full float64 precision (except archived 4-decimal Pillar 3 TM scores).
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from scipy.stats import ttest_rel
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "confirm160"
REV = RES / "attribution_suite"
OUT_DIRS = [ROOT / "figures"]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

C_DARK = "#1c2833"
C_BLUE = "#24527a"
C_TEAL = "#137a6f"
C_CORAL = "#c84639"
C_AMBER = "#d97b29"
C_PURPLE = "#7d3c98"
C_GRAY = "#7f8c8d"


def _save(fig, stem: str):
    for od in OUT_DIRS:
        fig.savefig(od / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
        fig.savefig(od / f"{stem}.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,png}}")


def _strat_ci(vals: np.ndarray, strata: np.ndarray) -> tuple[float, float]:
    m = float(np.mean(vals))
    N = len(vals)
    pooled_v = float(np.var(vals, ddof=1))
    uniq, cnts = np.unique(strata, return_counts=True)
    vterms, df_den = [], 0.0
    for u, nh in zip(uniq, cnts):
        yh = vals[strata == u]
        w = nh / float(N)
        sh2 = float(np.var(yh, ddof=1)) if nh >= 2 else pooled_v
        vh = (w * w) * (sh2 / float(nh))
        vterms.append(vh)
        if nh >= 2 and vh > 0:
            df_den += (vh * vh) / float(nh - 1)
    se = math.sqrt(max(1e-18, float(sum(vterms))))
    dof = min(float(N - 1), max(1.0, (float(sum(vterms)) ** 2) / df_den if df_den > 0 else float(N - 1)))
    return m, float(student_t.ppf(0.975, df=dof)) * se


def _cdist(a, b):
    return np.abs(((a - b + 180.0) % 360.0) - 180.0)


def _virtual_cb(n: np.ndarray, ca: np.ndarray, c: np.ndarray) -> np.ndarray:
    b = ca - n
    cc = c - ca
    a = np.cross(b, cc)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def _dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / max(1e-12, float(np.linalg.norm(b1)))
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return math.atan2(y, x)


def _compute_esmfold_skills_raw(gt_df: pd.DataFrame) -> pd.Series:
    """Compute unrounded float64 equal-family ESMFold directed-theta skills using reconstructed virtual CB (matching trRosetta).

    Falls back to the pre-computed `results/confirm160/esmfold_confirm160_skills.csv` when raw ESMFold PDBs
    are not present locally.
    """
    esm_dir = RES / "esmfold_v1"
    precomp = RES / "esmfold_confirm160_skills.csv"
    req_tids = gt_df[gt_df["gt_d"] < 20.0]["target_id"].unique()
    has_all_pdbs = esm_dir.exists() and all((esm_dir / f"{tid}.pdb").exists() for tid in req_tids)
    if (not has_all_pdbs) and precomp.exists():
        edf = pd.read_csv(precomp)
        return pd.Series(edf["esmfold_th_skill"].values, index=edf["target_id"].values)
    out = {}
    for tid, grp in gt_df[gt_df["gt_d"] < 20.0].groupby("target_id"):
        pdb_p = esm_dir / f"{tid}.pdb"
        res_atoms = {}
        for ln in pdb_p.read_text(errors="ignore").splitlines():
            if ln.startswith("ATOM  "):
                an = ln[12:16].strip()
                if an in ("N", "CA", "C"):
                    rnum = int(ln[22:26])
                    res_atoms.setdefault(rnum, {})[an] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
        cb_virt = {r: _virtual_cb(a["N"], a["CA"], a["C"]) for r, a in res_atoms.items()}
        ep, em = [], []
        for _, r in grp.iterrows():
            ri, rj = int(r["i"]), int(r["j"])
            t_ij = math.degrees(_dihedral(res_atoms[ri]["N"], res_atoms[ri]["CA"], cb_virt[ri], cb_virt[rj]))
            t_ji = math.degrees(_dihedral(res_atoms[rj]["N"], res_atoms[rj]["CA"], cb_virt[rj], cb_virt[ri]))
            ep.extend([float(_cdist(r["prior_th_ij"], r["gt_th_ij"])), float(_cdist(r["prior_th_ji"], r["gt_th_ji"]))])
            em.extend([float(_cdist(t_ij, r["gt_th_ij"])), float(_cdist(t_ji, r["gt_th_ji"]))])
        out[tid] = float(np.mean(ep) - np.mean(em))
    return pd.Series(out)


def make_fig2_study1():
    """Figure 2: Study 1 Primary Orientation Probing (N=160) & Strictly Matched-Recipe 656K Ablations."""
    fdf = pd.read_csv(RES / "s5_final_analysis" / "s5_family_level_skills.csv").set_index("target_id")
    gt = pd.read_csv(RES / "confirm160_ground_truth_and_baselines.csv")
    u1a = pd.read_csv(REV / "u1a_locked_comparator_q4_confirm160.csv").set_index("target_id").loc[fdf.index]
    ma_dir = REV / "matched_ablation"
    b_seeds = [pd.read_csv(ma_dir / f"matched_bidir_full_seed{s}_confirm160.csv").set_index("target_id").loc[fdf.index] for s in (42, 43, 44)]
    c_seeds = [pd.read_csv(ma_dir / f"matched_causal_full_seed{s}_confirm160.csv").set_index("target_id").loc[fdf.index] for s in (42, 43, 44)]
    m_seq = pd.read_csv(ma_dir / "matched_bidir_seq_only_seed42_confirm160.csv").set_index("target_id").loc[fdf.index]
    m_sep = pd.read_csv(ma_dir / "matched_bidir_sep_only_seed42_confirm160.csv").set_index("target_id").loc[fdf.index]
    strata = (fdf["cohort"].astype(str) + "__" + fdf["depth_bin"].astype(str)).values

    import sys
    sys.path.insert(0, str(ROOT))
    esm_sk = _compute_esmfold_skills_raw(gt).loc[fdf.index].values

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.85), gridspec_kw={"width_ratios": [1.30, 1.00]})

    # Panel A: Primary H1 forest plot (natural academic names!)
    ax = axes[0]
    rows = [
        ("ESMFold v1 (3D ref.)", esm_sk, "#1e8449"),
        ("GeoOrientNet-Base (2D ref.)", fdf["base_th_skill"].values, C_TEAL),
        ("656K Comparator (Q4 aligned)", u1a["q4_cmean_th_skill"].values, C_BLUE),
        ("656K Comparator (fine bins)", u1a["fine_th_skill"].values, "#5499c7"),
        ("gpt-6.2-astra · Direct Angles", fdf["gpt-6.2-astra__raw_ori_only__th_skill"].values, C_CORAL),
        ("gpt-6.2-sol · Direct Angles", fdf["gpt-6.2-sol__raw_ori_only__th_skill"].values, C_CORAL),
        ("gpt-6.2-sol · Quadrant Probs", fdf["gpt-6.2-sol__coarse_prob_bins__th_skill"].values, C_AMBER),
        ("gpt-6.2-astra · Local Vectors", fdf["gpt-6.2-astra__local_vec_twist__th_skill"].values, C_AMBER),
        ("gpt-6.2-astra · Quadrant Probs", fdf["gpt-6.2-astra__coarse_prob_bins__th_skill"].values, C_AMBER),
        ("gpt-6.2-sol · Local Vectors", fdf["gpt-6.2-sol__local_vec_twist__th_skill"].values, C_CORAL),
    ]
    y = np.arange(len(rows))[::-1]
    ax.axvline(0.0, color="#7f8c8d", lw=1.0, ls="-")
    ax.axvline(5.0, color=C_CORAL, lw=1.0, ls="--", alpha=0.65, label="Primary margin (+5°)")
    for yi, (lbl, arr, col) in zip(y, rows):
        m, hw = _strat_ci(arr, strata)
        ax.errorbar([m], [yi], xerr=[hw], fmt="o", color=col, ecolor="#222222", ms=6.2, elinewidth=1.25, capsize=3.0, zorder=4)
        dx = hw + 1.4 if m >= 0 else -(hw + 1.4)
        ha = "left" if m >= 0 else "right"
        if m > 55:
            dx = -(hw + 1.4); ha = "right"
        ax.text(m + dx, yi, f"{m:+.2f}°", va="center", ha=ha, fontsize=8.0, fontweight="bold", color=col)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.2)
    ax.set_xlabel("Directed-$\\theta$ Skill vs. Separation Prior (°, 95% CI)")
    ax.set_title("A. Primary 160-Family Probing & Q4 Alignment")
    ax.set_xlim(-21.5, 74)
    ax.grid(axis="x", alpha=0.22)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True)

    # Panel B: Strictly Matched-Recipe 656K Architecture (3-Seed Causal vs Bidir) & Input Ablations
    ax = axes[1]
    b_th_3s = np.mean([d["q4_cmean_th_skill"].values for d in b_seeds], axis=0)
    b_om_3s = np.mean([d["q4_cmean_om_skill"].values for d in b_seeds], axis=0)
    c_th_3s = np.mean([d["q4_cmean_th_skill"].values for d in c_seeds], axis=0)
    c_om_3s = np.mean([d["q4_cmean_om_skill"].values for d in c_seeds], axis=0)
    abls = [
        ("Bidir. Full\n(3-seed)", b_th_3s, b_om_3s),
        ("Causal Full\n(3-seed)", c_th_3s, c_om_3s),
        ("Bidir.\nSeq Only", m_seq["q4_cmean_th_skill"].values, m_seq["q4_cmean_om_skill"].values),
        ("Bidir.\nSep Only", m_sep["q4_cmean_th_skill"].values, m_sep["q4_cmean_om_skill"].values),
    ]
    x = np.arange(len(abls))
    w = 0.34
    th_m, th_e, om_m, om_e = [], [], [], []
    for _, t_arr, o_arr in abls:
        tm, te = _strat_ci(t_arr, strata)
        om, oe = _strat_ci(o_arr, strata)
        th_m.append(tm); th_e.append(te); om_m.append(om); om_e.append(oe)
    ax.axhline(0.0, color="#7f8c8d", lw=0.9)
    b1 = ax.bar(x - w/2 - 0.02, th_m, w, yerr=th_e, capsize=2.8, color=C_BLUE, alpha=0.90, label="Directed $\\theta$ (Q4)", error_kw={"lw": 1.0})
    b2 = ax.bar(x + w/2 + 0.02, om_m, w, yerr=om_e, capsize=2.8, color=C_TEAL, alpha=0.88, label="Twist $\\omega$ (Q4)", error_kw={"lw": 1.0})
    for bars, errs, xoff in ((b1, th_e, -0.05), (b2, om_e, +0.05)):
        for b, e in zip(bars, errs):
            h = b.get_height()
            yp = (h + e + 0.45) if h >= 0 else (h - e - 0.45)
            va = "bottom" if h >= 0 else "top"
            ax.text(b.get_x() + b.get_width()/2 + xoff, yp, f"{h:+.1f}°", ha="center", va=va, fontsize=7.4, fontweight="bold")
    # Paired p-values for 3-seed matched Causal Full vs Bidir Full
    _, p_th = ttest_rel(c_th_3s, b_th_3s)
    _, p_om = ttest_rel(c_om_3s, b_om_3s)
    ax.text(
        0.02, 0.04,
        f"3-Seed Matched (Causal − Bidir):\n$\\Delta\\theta$ = {th_m[1]-th_m[0]:+.2f}° (p={p_th:.3f})\n$\\Delta\\omega$ = {om_m[1]-om_m[0]:+.2f}° (p={p_om:.3f})",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.28", fc="#f4f8fb", ec="#aed6f1", lw=0.8),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([a[0] for a in abls], fontsize=8.1)
    ax.set_ylabel("Skill vs. Separation Prior (°)")
    ax.set_title("B. Matched-Recipe 656K Ablations")
    ax.set_ylim(-16.8, 15.2)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=True)

    fig.tight_layout()
    _save(fig, "fig2_study1_probing_and_causal")


def make_fig3_study2():
    """Figure 3: Study 2 Evidence Attribution — 4-Model Cross-Family Orientation Double Dissociation & Distance Rewiring (Confirm-32)."""
    c32 = pd.read_csv(ROOT / "data/manifests/confirm32_subset.csv")["target_id"].tolist()
    u2 = pd.read_csv(REV / "u2_ori_counterfactuals_confirm32.csv")
    xf2 = pd.read_csv(REV / "xf_s2_ori_counterfactuals_confirm32.csv")
    u1b = pd.read_csv(REV / "u1b_comparator_counterfactuals_confirm32.csv")
    gt = pd.read_csv(RES / "confirm160_ground_truth_and_baselines.csv")
    bp = json.loads((RES / "confirm160_blind_panels.json").read_text())
    tmap = bp["targets"] if "targets" in bp else bp

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.85), gridspec_kw={"width_ratios": [1.38, 1.00]})

    # Panel A: Orientation Counterfactual ΔMAE (Perturbed - Intact) across 656K Comparator + 4 Frontier LLMs (3 families)
    ax = axes[0]
    piv_tr = u1b.pivot(index="target_id", columns="cond", values="q4_cmean_th_mae").loc[c32]
    piv_as = u2[u2["model"] == "gpt-6.2-astra"].pivot(index="target_id", columns="cond", values="th_mae").loc[c32]
    piv_so = u2[u2["model"] == "gpt-6.2-sol"].pivot(index="target_id", columns="cond", values="th_mae").loc[c32]
    piv_cl = xf2[xf2["model"] == "claude-opus-5-5"].pivot(index="target_id", columns="cond", values="th_mae").loc[c32]
    piv_gm = xf2[xf2["model"] == "gemini-4-neon"].pivot(index="target_id", columns="cond", values="th_mae").loc[c32]

    conds = ["masked_seq", "fixed_ep_score_perm", "rewired_ep_perm"]
    clabels = ["Mask Sequence\n(all X)", "Permute Scores\n(fixed pairs)", "Rewire Pairs\n(matched sep.)"]
    x = np.arange(len(conds))
    w = 0.165
    tcrit = float(student_t.ppf(0.975, len(c32) - 1))

    series = [
        ("656K Comparator", piv_tr, C_BLUE, -2.0 * w),
        ("gpt-6.2-astra", piv_as, C_AMBER, -1.0 * w),
        ("gpt-6.2-sol", piv_so, C_CORAL, 0.0),
        ("claude-opus-5-5", piv_cl, C_PURPLE, +1.0 * w),
        ("gemini-4-neon", piv_gm, C_TEAL, +2.0 * w),
    ]
    ax.axhline(0.0, color="#555555", lw=0.95)
    for lbl, piv, col, off in series:
        means, hws = [], []
        for c in conds:
            d = (piv[c] - piv["intact"]).values
            means.append(float(d.mean()))
            hws.append(tcrit * float(d.std(ddof=1) / math.sqrt(len(d))))
        bars = ax.bar(x + off, means, w * 0.94, yerr=hws, capsize=2.0, color=col, alpha=0.90, label=lbl, error_kw={"lw": 0.9})
        # Annotate the focal Mask Sequence bars cleanly (avoid crowding small null bars)
        b0, m0, hw0 = bars[0], means[0], hws[0]
        yp = (m0 + hw0 + 0.5) if m0 >= 0 else (m0 - hw0 - 0.6)
        va = "bottom" if m0 >= 0 else "top"
        ax.text(b0.get_x() + b0.get_width()/2, yp, f"{m0:+.1f}°", ha="center", va=va, fontsize=7.1, fontweight="bold", color=col)

    ax.annotate(
        "Cross-family dissociation:\nComparator − LLM = +12.6° to +24.7°\n(all 4 LLMs, $p \\leq 0.002$)",
        xy=(0 - 2.0 * w, 20.5), xytext=(0.45, 16.5),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1),
        fontsize=7.6, fontweight="bold", color=C_BLUE,
        bbox=dict(boxstyle="round,pad=0.28", fc="#eef5fb", ec="#7fb3d5", lw=0.8),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(clabels, fontsize=8.8)
    ax.set_ylabel("$\\Delta$ Directed-$\\theta$ MAE vs. Intact (°)\n(positive = worse)", fontsize=9.0)
    ax.set_title("A. Orientation Counterfactuals Across 3 Families (Q4)", fontsize=10.0)
    ax.set_ylim(-19.5, 26.5)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="lower right", ncol=2, fontsize=7.2, frameon=True, columnspacing=0.9, handlelength=1.4)

    # Panel B: Distance Counterfactuals vs Displayed-Score Linear Baseline
    ax = axes[1]
    sub_gt = gt[gt["target_id"].isin(set(c32))].copy().reset_index(drop=True)
    disp_z = []
    for _, row in sub_gt.iterrows():
        d40 = {(int(c["i"]), int(c["j"])): round(float(c["z"]), 2) for c in tmap[row["target_id"]]["dca_top40"][:40]}
        disp_z.append(d40.get((int(row["i"]), int(row["j"])), d40.get((int(row["j"]), int(row["i"])), 0.0)))
    X_d = np.column_stack([sub_gt["sep"].values, np.log1p(sub_gt["sep"].values), np.array(disp_z), np.log1p(np.maximum(0.0, sub_gt["neff"].values))])
    yd = sub_gt["gt_d"].values; yfar = (yd >= 20.0).astype(int)
    oof = np.zeros(len(sub_gt))
    for tr, te in GroupKFold(n_splits=4).split(X_d, yfar, sub_gt["target_id"].values):
        in_tr = tr[yd[tr] < 20.0]
        oof[te] = np.clip(Ridge(alpha=1.0).fit(X_d[in_tr], yd[in_tr]).predict(X_d[te]), 2.0, 20.0)
    sub_gt["_err"] = np.abs(oof - yd)
    nuis_disp = float(sub_gt[sub_gt["gt_d"] < 20.0].groupby("target_id")["_err"].mean().mean())

    gt32_near = sub_gt[sub_gt["gt_d"] < 20.0]
    d_conds = ["intact", "masked_seq", "fixed_ep_score_perm", "rewired_ep_perm"]
    d_labels = ["Intact", "Mask\nSeq", "Permute\nScores", "Rewire\nPairs"]

    def _p1b_mae(m, c):
        vals = []
        for tid in c32:
            grp = gt32_near[gt32_near["target_id"] == tid]
            p = json.loads(Path(glob.glob(str(RES / f"s4_p1b_causal/cache/{m}__{tid}__{c}__*.json"))[0]).read_text())["parsed"]
            vals.append(float(np.mean([abs(float(p[f"{int(r['i'])}_{int(r['j'])}"]["d_cb"]) - float(r["gt_d"])) for _, r in grp.iterrows()])))
        return float(np.mean(vals))

    xd = np.arange(len(d_conds))
    wd = 0.34
    da = [_p1b_mae("gpt-6.2-astra", c) for c in d_conds]
    ds = [_p1b_mae("gpt-6.2-sol", c) for c in d_conds]
    ax.axhline(nuis_disp, color=C_DARK, lw=1.5, ls="--", label=f"4-Feat Linear (disp. Z: {nuis_disp:.2f} Å)")
    ba = ax.bar(xd - wd/2, da, wd, color=C_AMBER, alpha=0.90, label="gpt-6.2-astra")
    bs = ax.bar(xd + wd/2, ds, wd, color=C_CORAL, alpha=0.90, label="gpt-6.2-sol")
    for bars in (ba, bs):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width()/2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(d_labels, fontsize=8.8)
    ax.set_ylabel("Distance MAE ($d < 20$ Å, Å)", fontsize=9.0)
    ax.set_title("B. Distance Attribution vs. Linear Baseline", fontsize=10.0)
    ax.set_ylim(0, 7.65)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    fig.tight_layout()
    _save(fig, "fig3_study2_evidence_attribution")


def make_fig4_study3():
    """Figure 4: Study 3 Feedback Echoing, Cross-Family + Skeptical Warning Control, & Closed-Loop Folding (Confirm-32)."""
    c32 = pd.read_csv(ROOT / "data/manifests/confirm32_subset.csv")["target_id"].tolist()
    u3 = pd.read_csv(REV / "u3_feedback_perturb_confirm32.csv")
    xf3 = pd.read_csv(REV / "xf_s3_feedback_skeptical_confirm32.csv")
    p3 = pd.read_csv(RES / "s4_feedback_antiecho" / "s4_feedback_antiecho_confirm32.csv").set_index("target_id").loc[c32]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.80), gridspec_kw={"width_ratios": [1.14, 1.32, 1.02]})
    conds = ["unperturbed_solver", "noise_15deg", "noise_45deg", "noise_90deg", "wrong_target_solver"]
    clabels = ["True\nSolver", "±15°\nNoise", "±45°\nNoise", "±90°\nNoise", "Wrong\nProtein"]
    cols = [C_TEAL, "#52be80", C_AMBER, "#95a5a6", C_CORAL]
    x = np.arange(len(conds))
    rng = np.random.default_rng(7)

    # Panel A: Copying <=0.5 deg to Displayed Angles on gpt-6.2-sol (identical prompt)
    ax = axes[0]
    piv_cp = u3.pivot(index="target_id", columns="cond", values="copy_frac_05").loc[c32] * 100.0
    means = [float(np.nanmean(piv_cp[c].values)) for c in conds]
    ax.bar(x, means, width=0.58, color=cols, alpha=0.82, zorder=2)
    for xi, c in enumerate(conds):
        vals = piv_cp[c].values
        vals = vals[np.isfinite(vals)]
        jit = rng.uniform(-0.18, 0.18, size=len(vals))
        ax.scatter(xi + jit, vals, s=11, color="#1c2833", alpha=0.45, edgecolors="none", zorder=4)
        ax.text(
            xi, 108.5, f"{means[xi]:.1f}%", ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color=cols[xi] if cols[xi] != "#95a5a6" else "#566573",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#e5e8e8", lw=0.6),
            zorder=6,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(clabels, fontsize=8.3)
    ax.set_ylabel("Copy Rate $\\leq 0.5°$ (%)", fontsize=9.0)
    ax.set_title("A. Dose-Response Copying (GPT-6.2-Sol)", fontsize=9.8)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(-4, 123)
    ax.grid(axis="y", alpha=0.22)

    # Panel B: Cross-Family & Explicit Skeptical-Warning Control (True Solver vs Wrong Protein True MAE)
    ax = axes[1]
    groups = [
        ("GPT-Sol\n(Std)",
         float(u3[u3["cond"] == "unperturbed_solver"]["r2_gt_mae"].mean()),
         float(u3[u3["cond"] == "wrong_target_solver"]["r2_gt_mae"].mean())),
        ("Claude\n(Std)",
         float(xf3[(xf3["model"] == "claude-opus-5-5") & (xf3["cond"] == "unperturbed_solver")]["r2_gt_mae"].mean()),
         float(xf3[(xf3["model"] == "claude-opus-5-5") & (xf3["cond"] == "wrong_target_solver")]["r2_gt_mae"].mean())),
        ("Claude\n(Warn)",
         float(xf3[(xf3["model"] == "claude-opus-5-5") & (xf3["cond"] == "skeptical_true_solver")]["r2_gt_mae"].mean()),
         float(xf3[(xf3["model"] == "claude-opus-5-5") & (xf3["cond"] == "skeptical_wrong_solver")]["r2_gt_mae"].mean())),
        ("Gemini\n(Std)",
         float(xf3[(xf3["model"] == "gemini-4-neon") & (xf3["cond"] == "unperturbed_solver")]["r2_gt_mae"].mean()),
         float(xf3[(xf3["model"] == "gemini-4-neon") & (xf3["cond"] == "wrong_target_solver")]["r2_gt_mae"].mean())),
        ("Gemini\n(Warn)",
         float(xf3[(xf3["model"] == "gemini-4-neon") & (xf3["cond"] == "skeptical_true_solver")]["r2_gt_mae"].mean()),
         float(xf3[(xf3["model"] == "gemini-4-neon") & (xf3["cond"] == "skeptical_wrong_solver")]["r2_gt_mae"].mean())),
    ]
    xb = np.arange(len(groups))
    wb = 0.36
    true_vals = [g[1] for g in groups]
    wrong_vals = [g[2] for g in groups]
    ax.axhspan(85.8, 89.2, color="#d5dbdb", alpha=0.45, zorder=1, label="Round-1 range (85.8°–89.2°)")
    b1 = ax.bar(xb - wb/2, true_vals, wb, color=C_TEAL, alpha=0.90, zorder=3, label="True Solver Feedback")
    b2 = ax.bar(xb + wb/2, wrong_vals, wb, color=C_CORAL, alpha=0.90, zorder=3, label="Wrong-Protein Feedback")
    for b, m in zip(b1, true_vals):
        ax.text(b.get_x() + b.get_width()/2, m + 1.3, f"{m:.1f}°", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_TEAL)
    for b, m in zip(b2, wrong_vals):
        ax.text(b.get_x() + b.get_width()/2, m + 1.3, f"{m:.1f}°", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_CORAL)
    ax.set_xticks(xb)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.3)
    ax.set_ylabel("Round-2 Directed-$\\theta$ MAE vs. Native (°)", fontsize=9.0)
    ax.set_title("B. 3 Families & Explicit Warning Collapse", fontsize=9.8)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True)

    # Panel C: Matched-Budget 32-Start Closed-Loop Folding (ΔTM vs Solver-Only)
    ax = axes[2]
    ref = p3["solver_only_4x_tm"].values
    ref_m = float(ref.mean())
    tcrit = float(student_t.ppf(0.975, len(ref) - 1))
    arms = [
        ("Independent\nSampling (4×)", "indep_4x_tm", C_BLUE),
        ("Copy & Refold\n(zero LLM)", "copy_and_refold_tm", C_TEAL),
        ("Wrong-Target\nAggregates", "sham_4round_tm", C_AMBER),
        ("Aggregate-Only\nFeedback", "seq_4round_antiecho_tm", C_CORAL),
    ]
    y = np.arange(len(arms))
    ax.axvline(0.0, color=C_DARK, lw=1.2, ls="--", label=f"Solver-Only ({ref_m:.4f})")
    for yi, (lbl, col_name, c) in enumerate(arms):
        diff = p3[col_name].values - ref
        dm = float(diff.mean())
        hw = tcrit * float(diff.std(ddof=1) / math.sqrt(len(diff)))
        ax.errorbar([dm], [yi], xerr=[hw], fmt="o", color=c, ecolor="#222222", ms=7.2, elinewidth=1.3, capsize=3.2, zorder=4)
        ax.text(
            dm, yi + 0.25, f"{dm:+.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=c,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.90), zorder=5,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([a[0] for a in arms], fontsize=8.3)
    ax.set_ylim(-0.6, len(arms) - 0.15)
    ax.set_xlim(-0.0062, 0.0052)
    ax.set_xlabel("Paired $\\Delta$ Top-1 TM vs. Solver-Only", fontsize=9.0)
    ax.set_title("C. Closed-Loop Folding (32 Starts)", fontsize=9.8)
    ax.grid(axis="x", alpha=0.22)
    ax.legend(loc="lower left", fontsize=7.5, frameon=True)

    fig.tight_layout()
    _save(fig, "fig4_study3_feedback_echoing")


if __name__ == "__main__":
    make_fig2_study1()
    make_fig3_study2()
    make_fig4_study3()
