#!/usr/bin/env python3
"""U0: Comprehensive Paired, Stratified Bootstrap, Sign-Flip Permutation, and Holm-Adjusted Statistics.

Computes from read-only locked Confirm-160/Confirm-32 files + results/confirm160/attribution_suite/:
  1. Direct paired LLM vs Matched-Evidence Comparator tests (fine-bin, Q4-cmean, Q4-MAE) on Confirm-160 (N=160).
  2. Controlled 656K ablation paired contrasts (Bidir-Full vs Causal-Full, vs Bidir-Seq-Only, vs Bidir-Sep-Only) on N=160.
  3. Pair-pool stratified breakdown on Confirm-160 (Random vs DCA vs Predictor-enriched pairs; noting 4 fallback targets).
  4. Study 2 Orientation Counterfactuals (U2 LLMs vs U1b Transformer on Confirm-32) with stratified bootstrap 95% CIs,
     paired sign-flip permutation p-values, Holm-Bonferroni adjusted p-values, and difference-in-perturbation tests.
  5. Study 2 Distance Counterfactuals: direct paired LLM vs Displayed-Z linear baseline + bootstrap/Holm CIs.
  6. Study 3 Identical-Wording Feedback Perturbation Suite (U3): adherence |R2-disp|, <=0.5 deg copy rate,
     experimental error |R2-native|, paired contrasts vs unperturbed_solver with bootstrap/permutation/Holm p-values.
  7. Study 3 Closed-Loop 12-Pair Native Oracle & Base-Only Control (U4) paired Delta-TM vs solver_only_4x & anti-echo.
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "confirm160"
REV = RES / "attribution_suite"


def _cdist(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def paired_summary(
    diff: np.ndarray,
    strata: np.ndarray | None = None,
    n_boot: int = 10000,
    n_perm: int = 20000,
    seed: int = 42,
) -> dict:
    d_all = np.asarray(diff, dtype=np.float64)
    mask = np.isfinite(d_all)
    d = d_all[mask]
    st_m = strata[mask] if strata is not None else None
    n = len(d)
    mean = float(np.mean(d))
    se = float(np.std(d, ddof=1) / math.sqrt(n))
    crit = float(student_t.ppf(0.975, n - 1))
    t_stat = mean / max(1e-12, se)
    p_t = float(2.0 * student_t.sf(abs(t_stat), df=n - 1))

    rng = np.random.default_rng(seed)
    b_means = np.empty(n_boot, dtype=np.float64)
    if st_m is not None:
        uniq = np.unique(st_m)
        idxs_by_s = [np.where(st_m == u)[0] for u in uniq]
        for b in range(n_boot):
            picks = [rng.choice(ix, size=len(ix), replace=True) for ix in idxs_by_s]
            b_means[b] = float(np.mean(d[np.concatenate(picks)]))
    else:
        for b in range(n_boot):
            b_means[b] = float(np.mean(d[rng.integers(0, n, size=n)]))
    b_lo, b_hi = float(np.quantile(b_means, 0.025)), float(np.quantile(b_means, 0.975))

    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_means = (signs @ d) / float(n)
    p_perm = float((1 + np.sum(np.abs(perm_means) >= abs(mean) - 1e-12)) / (n_perm + 1))

    return {
        "n": n, "mean": mean, "se": se,
        "t_ci_lo": mean - crit * se, "t_ci_hi": mean + crit * se, "t": t_stat, "p_t": p_t,
        "boot_ci_lo": b_lo, "boot_ci_hi": b_hi, "p_perm": p_perm,
    }


def main():
    fdf = pd.read_csv(RES / "s5_final_analysis" / "s5_family_level_skills.csv").set_index("target_id")
    gt = pd.read_csv(RES / "confirm160_ground_truth_and_baselines.csv")
    c32_df = pd.read_csv(ROOT / "data/manifests/confirm32_subset.csv")
    c32 = c32_df["target_id"].tolist()
    strata160 = (fdf["cohort"].astype(str) + "__" + fdf["depth_bin"].astype(str))
    strata32 = strata160.loc[c32].values

    out_report: Dict[str, object] = {}

    # 1. Direct Paired LLM vs Matched-Evidence Comparator (fine-bin & Q4-aligned) + Ablations on Confirm-160
    u1a_p = REV / "u1a_locked_comparator_q4_confirm160.csv"
    if u1a_p.exists():
        u1a = pd.read_csv(u1a_p).set_index("target_id").loc[fdf.index]
        print("=== 1. Direct Paired LLM vs 656K Matched-Evidence Comparator (Confirm-160, N=160) ===")
        llm_cols = [
            "gpt-6.2-astra__raw_ori_only__th_skill",
            "gpt-6.2-astra__coarse_prob_bins__th_skill",
            "gpt-6.2-astra__local_vec_twist__th_skill",
            "gpt-6.2-sol__raw_ori_only__th_skill",
            "gpt-6.2-sol__coarse_prob_bins__th_skill",
            "gpt-6.2-sol__local_vec_twist__th_skill",
        ]
        comp_fine = u1a["fine_th_skill"].values
        comp_q4c = u1a["q4_cmean_th_skill"].values
        comp_q4m = u1a["q4_mae_th_skill"].values
        print(f"  Comparator: fine={comp_fine.mean():+.3f} | Q4-cmean={comp_q4c.mean():+.3f} | Q4-MAE={comp_q4m.mean():+.3f} | Q4-LL={u1a['q4_logloss'].mean():.4f} | Q4-acc={100*u1a['q4_acc'].mean():.2f}%")
        for c in llm_cols:
            ref = comp_q4c if "coarse_prob_bins" in c else comp_fine
            tag = "vs Q4-cmean" if "coarse_prob_bins" in c else "vs fine-bin"
            s = paired_summary(fdf[c].values - ref, strata=strata160.values)
            print(f"  {c:42s} {tag}: {s['mean']:+.2f} [{s['t_ci_lo']:+.2f}, {s['t_ci_hi']:+.2f}] (boot [{s['boot_ci_lo']:+.2f}, {s['boot_ci_hi']:+.2f}], p={s['p_t']:.3e})")

        print("\n=== 1b. Controlled 656K Architecture (Causal vs Bidirectional) & Input Ablations (N=160) ===")
        for var in ("causal_full", "bidir_seq_only", "bidir_sep_only"):
            vp = REV / f"u1c_ablation_{var}_confirm160.csv"
            if vp.exists():
                dv = pd.read_csv(vp).set_index("target_id").loc[fdf.index]
                sf = paired_summary(dv["fine_th_skill"].values - comp_fine, strata=strata160.values)
                sq = paired_summary(dv["q4_cmean_th_skill"].values - comp_q4c, strata=strata160.values)
                so = paired_summary(dv["fine_om_skill"].values - u1a["fine_om_skill"].values, strata=strata160.values)
                s0 = paired_summary(dv["fine_th_skill"].values, strata=strata160.values)
                print(
                    f"  {var:16s} | fine={dv['fine_th_skill'].mean():+.2f} [{s0['t_ci_lo']:+.2f},{s0['t_ci_hi']:+.2f}] (dFull={sf['mean']:+.2f} [{sf['t_ci_lo']:+.2f},{sf['t_ci_hi']:+.2f}], p={sf['p_t']:.4g}) "
                    f"| Q4c={dv['q4_cmean_th_skill'].mean():+.2f} (dFull={sq['mean']:+.2f}, p={sq['p_t']:.4g}) | om={dv['fine_om_skill'].mean():+.2f} (dFull={so['mean']:+.2f}, p={so['p_t']:.4g})"
                )

        print("\n=== 1c. Strictly Matched-Recipe 656K Ablations (Same Trainer/Loss/Opt/Val-Rule, N=160) ===")
        ma_dir = REV / "matched_ablation"
        if ma_dir.exists():
            bidir_dfs, causal_dfs = {}, {}
            for s in (42, 43, 44):
                bp_f = ma_dir / f"matched_bidir_full_seed{s}_confirm160.csv"
                cp_f = ma_dir / f"matched_causal_full_seed{s}_confirm160.csv"
                if bp_f.exists() and cp_f.exists():
                    bd = pd.read_csv(bp_f).set_index("target_id").loc[fdf.index]
                    cd = pd.read_csv(cp_f).set_index("target_id").loc[fdf.index]
                    bidir_dfs[s] = bd
                    causal_dfs[s] = cd
                    sq = paired_summary(cd["q4_cmean_th_skill"].values - bd["q4_cmean_th_skill"].values, strata=strata160.values)
                    sf = paired_summary(cd["fine_th_skill"].values - bd["fine_th_skill"].values, strata=strata160.values)
                    soq = paired_summary(cd["q4_cmean_om_skill"].values - bd["q4_cmean_om_skill"].values, strata=strata160.values)
                    sof = paired_summary(cd["fine_om_skill"].values - bd["fine_om_skill"].values, strata=strata160.values)
                    print(
                        f"  Seed {s} | Bidir Q4={bd['q4_cmean_th_skill'].mean():+.2f} (fine={bd['fine_th_skill'].mean():+.2f}, omQ4={bd['q4_cmean_om_skill'].mean():+.2f}, omF={bd['fine_om_skill'].mean():+.2f}, phP3={bd['p3_mean_ph_skill'].mean():+.2f})"
                        f" vs Causal Q4={cd['q4_cmean_th_skill'].mean():+.2f} (fine={cd['fine_th_skill'].mean():+.2f}, omQ4={cd['q4_cmean_om_skill'].mean():+.2f}, omF={cd['fine_om_skill'].mean():+.2f}, phP3={cd['p3_mean_ph_skill'].mean():+.2f})"
                    )
                    print(
                        f"           | Causal-Bidir: dQ4_th={sq['mean']:+.2f} [{sq['t_ci_lo']:+.2f},{sq['t_ci_hi']:+.2f}] (p={sq['p_t']:.4g}, p_perm={sq['p_perm']:.4g}) "
                        f"| dFine_th={sf['mean']:+.2f} (p={sf['p_t']:.4g}) | dQ4_om={soq['mean']:+.2f} (p={soq['p_t']:.4g}) | dFine_om={sof['mean']:+.2f} (p={sof['p_t']:.4g})"
                    )
            if len(bidir_dfs) >= 2:
                # 3-seed ensemble mean per family (averaging family skill across the 3 matched seeds)
                b_q4_ens = np.mean([d["q4_cmean_th_skill"].values for d in bidir_dfs.values()], axis=0)
                c_q4_ens = np.mean([d["q4_cmean_th_skill"].values for d in causal_dfs.values()], axis=0)
                b_fn_ens = np.mean([d["fine_th_skill"].values for d in bidir_dfs.values()], axis=0)
                c_fn_ens = np.mean([d["fine_th_skill"].values for d in causal_dfs.values()], axis=0)
                b_oq_ens = np.mean([d["q4_cmean_om_skill"].values for d in bidir_dfs.values()], axis=0)
                c_oq_ens = np.mean([d["q4_cmean_om_skill"].values for d in causal_dfs.values()], axis=0)
                b_of_ens = np.mean([d["fine_om_skill"].values for d in bidir_dfs.values()], axis=0)
                c_of_ens = np.mean([d["fine_om_skill"].values for d in causal_dfs.values()], axis=0)
                b_ph_ens = np.mean([d["p3_mean_ph_skill"].values for d in bidir_dfs.values()], axis=0)
                c_ph_ens = np.mean([d["p3_mean_ph_skill"].values for d in causal_dfs.values()], axis=0)
                sq_e = paired_summary(c_q4_ens - b_q4_ens, strata=strata160.values)
                sf_e = paired_summary(c_fn_ens - b_fn_ens, strata=strata160.values)
                soq_e = paired_summary(c_oq_ens - b_oq_ens, strata=strata160.values)
                sof_e = paired_summary(c_of_ens - b_of_ens, strata=strata160.values)
                sb_e = paired_summary(b_q4_ens, strata=strata160.values)
                sc_e = paired_summary(c_q4_ens, strata=strata160.values)
                print(
                    f"  3-Seed Mean | Bidir Q4={b_q4_ens.mean():+.2f} [{sb_e['t_ci_lo']:+.2f},{sb_e['t_ci_hi']:+.2f}] (omQ4={b_oq_ens.mean():+.2f}, omF={b_of_ens.mean():+.2f}, phP3={b_ph_ens.mean():+.2f})"
                    f" vs Causal Q4={c_q4_ens.mean():+.2f} [{sc_e['t_ci_lo']:+.2f},{sc_e['t_ci_hi']:+.2f}] (omQ4={c_oq_ens.mean():+.2f}, omF={c_of_ens.mean():+.2f}, phP3={c_ph_ens.mean():+.2f})"
                )
                print(
                    f"              | 3-Seed Causal-Bidir: dQ4_th={sq_e['mean']:+.2f} [{sq_e['t_ci_lo']:+.2f},{sq_e['t_ci_hi']:+.2f}] (p={sq_e['p_t']:.4g}, p_perm={sq_e['p_perm']:.4g}) "
                    f"| dFine_th={sf_e['mean']:+.2f} (p={sf_e['p_t']:.4g}) | dQ4_om={soq_e['mean']:+.2f} (p={soq_e['p_t']:.4g}) | dFine_om={sof_e['mean']:+.2f} (p={sof_e['p_t']:.4g})"
                )
            for var in ("bidir_seq_only", "bidir_sep_only"):
                vp = ma_dir / f"matched_{var}_seed42_confirm160.csv"
                if vp.exists() and 42 in bidir_dfs:
                    dv = pd.read_csv(vp).set_index("target_id").loc[fdf.index]
                    b42 = bidir_dfs[42]
                    sq = paired_summary(dv["q4_cmean_th_skill"].values - b42["q4_cmean_th_skill"].values, strata=strata160.values)
                    s0 = paired_summary(dv["q4_cmean_th_skill"].values, strata=strata160.values)
                    soq = paired_summary(dv["q4_cmean_om_skill"].values - b42["q4_cmean_om_skill"].values, strata=strata160.values)
                    print(
                        f"  Matched {var:15s} (s42) | Q4={dv['q4_cmean_th_skill'].mean():+.2f} [{s0['t_ci_lo']:+.2f},{s0['t_ci_hi']:+.2f}] (p_vs0={s0['p_t']:.4g}; dBidir42={sq['mean']:+.2f} [{sq['t_ci_lo']:+.2f},{sq['t_ci_hi']:+.2f}], p={sq['p_t']:.4g}) "
                        f"| omQ4={dv['q4_cmean_om_skill'].mean():+.2f} (omF={dv['fine_om_skill'].mean():+.2f}, dBidir42_omQ4={soq['mean']:+.2f}, p={soq['p_t']:.4g}) | phP3={dv['p3_mean_ph_skill'].mean():+.2f}"
                    )

    # 2. Pair-pool stratified breakdown on Confirm-160 (Random vs DCA vs Base)
    print("\n=== 2. Pair-Pool Stratified Breakdown on Confirm-160 (Random vs DCA vs Predictor-Enriched) ===")
    gt_near = gt[gt["gt_d"] < 20.0].copy()
    # Load raw LLM predictions for raw_ori_only & coarse_prob_bins
    s3_dir = RES / "s3_orientation_assay" / "cache"
    for src in ("random", "dca", "base"):
        sub = gt_near[gt_near["source"] == src]
        nfam = sub["target_id"].nunique()
        npairs = len(sub)
        pr_fam = sub.groupby("target_id").apply(lambda g: float(np.mean([_cdist(r["prior_th_ij"], r["gt_th_ij"]) for _, r in g.iterrows()] + [_cdist(r["prior_th_ji"], r["gt_th_ji"]) for _, r in g.iterrows()])), include_groups=False)
        bs_fam = sub.groupby("target_id").apply(lambda g: float(np.mean([_cdist(r["base_th_ij"], r["gt_th_ij"]) for _, r in g.iterrows()] + [_cdist(r["base_th_ji"], r["gt_th_ji"]) for _, r in g.iterrows()])), include_groups=False)
        cp_fam = sub.groupby("target_id").apply(lambda g: float(np.mean([_cdist(r["comp_th_ij"], r["gt_th_ij"]) for _, r in g.iterrows()] + [_cdist(r["comp_th_ji"], r["gt_th_ji"]) for _, r in g.iterrows()])), include_groups=False)
        # LLM raw, Q4, & local_vec_twist means (all 6 LLM cells!)
        llm_res = {}
        for m in ("gpt-6.2-astra", "gpt-6.2-sol"):
            for rep in ("raw_ori_only", "coarse_prob_bins", "local_vec_twist"):
                f_sk = []
                for tid, grp in sub.groupby("target_id"):
                    fn = glob.glob(str(s3_dir / f"{m}__{tid}__{rep}__*.json"))[0]
                    p = json.loads(Path(fn).read_text())["parsed"]
                    ep, em = [], []
                    for _, r in grp.iterrows():
                        ep.extend([_cdist(r["prior_th_ij"], r["gt_th_ij"]), _cdist(r["prior_th_ji"], r["gt_th_ji"])])
                        pv = p.get(f"{int(r['i'])}_{int(r['j'])}")
                        if pv:
                            em.extend([_cdist(float(pv["theta_ij_deg"]), r["gt_th_ij"]), _cdist(float(pv["theta_ji_deg"]), r["gt_th_ji"])])
                        else:
                            em.extend([_cdist(r["prior_th_ij"], r["gt_th_ij"]), _cdist(r["prior_th_ji"], r["gt_th_ji"])])
                    f_sk.append(float(np.mean(ep) - np.mean(em)))
                llm_res[f"{m.split('-')[-1]}_{rep[:3]}"] = float(np.mean(f_sk))
        print(
            f"  pool={src:6s} | n_fam={nfam:3d}, n_pairs={npairs:3d} | Prior={pr_fam.mean():.2f} | Base={(pr_fam-bs_fam).mean():+.2f} | Comp={(pr_fam-cp_fam).mean():+.2f} "
            f"| astra_raw={llm_res['astra_raw']:+.2f}, sol_raw={llm_res['sol_raw']:+.2f}, astra_q4={llm_res['astra_coa']:+.2f}, sol_q4={llm_res['sol_coa']:+.2f}, "
            f"astra_vec={llm_res['astra_loc']:+.2f}, sol_vec={llm_res['sol_loc']:+.2f}"
        )

    # 3. Study 2 Orientation Counterfactuals (U2 LLMs vs U1b Transformer)
    u2_p = REV / "u2_ori_counterfactuals_confirm32.csv"
    u1b_p = REV / "u1b_comparator_counterfactuals_confirm32.csv"
    if u2_p.exists() and u1b_p.exists():
        print("\n=== 3. Study 2 Orientation Counterfactuals (Confirm-32, Q4-aligned, Holm-adjusted) ===")
        u2 = pd.read_csv(u2_p)
        u1b = pd.read_csv(u1b_p)
        piv_tr = u1b.pivot(index="target_id", columns="cond", values="q4_cmean_th_mae").loc[c32]
        print(f"  Transformer Q4-cmean: intact={piv_tr['intact'].mean():.2f} | masked={piv_tr['masked_seq'].mean():.2f} | perm={piv_tr['fixed_ep_score_perm'].mean():.2f} | rewired={piv_tr['rewired_ep_perm'].mean():.2f}")
        tr_pvals = []
        tr_stats = []
        for cond in ("masked_seq", "fixed_ep_score_perm", "rewired_ep_perm"):
            st = paired_summary(piv_tr[cond].values - piv_tr["intact"].values, strata=strata32)
            tr_stats.append((cond, st)); tr_pvals.append(st["p_t"])
        tr_holm = holm_adjust(tr_pvals)
        for (cond, st), ph in zip(tr_stats, tr_holm):
            print(f"    Transformer {cond:20s} - intact: {st['mean']:+.2f} [{st['t_ci_lo']:+.2f},{st['t_ci_hi']:+.2f}] (boot [{st['boot_ci_lo']:+.2f},{st['boot_ci_hi']:+.2f}], p_t={st['p_t']:.4g}, p_perm={st['p_perm']:.4g}, p_holm={ph:.4g})")

        llm_pvals, llm_meta = [], []
        piv_llms = {}
        for m in ("gpt-6.2-astra", "gpt-6.2-sol"):
            piv = u2[u2["model"] == m].pivot(index="target_id", columns="cond", values="th_mae").loc[c32]
            piv_llms[m] = piv
            print(f"  {m:14s} Q4-cmean: intact={piv['intact'].mean():.2f} | masked={piv['masked_seq'].mean():.2f} | perm={piv['fixed_ep_score_perm'].mean():.2f} | rewired={piv['rewired_ep_perm'].mean():.2f}")
            for cond in ("masked_seq", "fixed_ep_score_perm", "rewired_ep_perm"):
                st = paired_summary(piv[cond].values - piv["intact"].values, strata=strata32)
                llm_meta.append((m, cond, st)); llm_pvals.append(st["p_t"])
        llm_holm = holm_adjust(llm_pvals)
        for (m, cond, st), ph in zip(llm_meta, llm_holm):
            print(f"    {m:14s} {cond:20s} - intact: {st['mean']:+.2f} [{st['t_ci_lo']:+.2f},{st['t_ci_hi']:+.2f}] (boot [{st['boot_ci_lo']:+.2f},{st['boot_ci_hi']:+.2f}], p_t={st['p_t']:.4g}, p_perm={st['p_perm']:.4g}, p_holm={ph:.4g})")
        # Direct Difference-in-Perturbation test: (Transformer masked-intact) minus (LLM masked-intact)
        tr_mask_eff = piv_tr["masked_seq"].values - piv_tr["intact"].values
        for m in ("gpt-6.2-astra", "gpt-6.2-sol"):
            llm_mask_eff = piv_llms[m]["masked_seq"].values - piv_llms[m]["intact"].values
            sdip = paired_summary(tr_mask_eff - llm_mask_eff, strata=strata32)
            print(f"    Diff-in-Perturbation (Transf vs {m}) masked_seq: {sdip['mean']:+.2f} [{sdip['t_ci_lo']:+.2f},{sdip['t_ci_hi']:+.2f}] (p_t={sdip['p_t']:.4g}, p_perm={sdip['p_perm']:.4g})")

    # 3b. Direct Paired Distance LLM vs Displayed-Z Linear Baseline on Confirm-32
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    bp = json.loads((RES / "confirm160_blind_panels.json").read_text())
    tmap = bp["targets"] if "targets" in bp else bp
    sub_gt = gt[gt["target_id"].isin(set(c32))].copy().reset_index(drop=True)
    disp_z = []
    for _, row in sub_gt.iterrows():
        d40 = {(int(c["i"]), int(c["j"])): round(float(c["z"]), 2) for c in tmap[row["target_id"]]["dca_top40"][:40]}
        disp_z.append(d40.get((int(row["i"]), int(row["j"])), d40.get((int(row["j"]), int(row["i"])), 0.0)))
    X_d = np.column_stack([sub_gt["sep"].values.astype(float), np.log1p(sub_gt["sep"].values.astype(float)), np.array(disp_z, dtype=float), np.log1p(np.maximum(0.0, sub_gt["neff"].values.astype(float)))])
    yd = sub_gt["gt_d"].values.astype(float); yfar = (yd >= 20.0).astype(int)
    oof_d = np.zeros(len(sub_gt))
    for tr, te in GroupKFold(n_splits=4).split(X_d, yfar, sub_gt["target_id"].values):
        in_tr = tr[yd[tr] < 20.0]
        oof_d[te] = np.clip(Ridge(alpha=1.0).fit(X_d[in_tr], yd[in_tr]).predict(X_d[te]), 2.0, 20.0)
    sub_gt["_err"] = np.abs(oof_d - yd)
    nuis_disp_fam = sub_gt[sub_gt["gt_d"] < 20.0].groupby("target_id")["_err"].mean().loc[c32].values
    print("\n=== 3b. Direct Paired Distance: Intact LLM vs Displayed-Z Linear Baseline (Confirm-32) ===")
    gt32_near = sub_gt[sub_gt["gt_d"] < 20.0]
    for m in ("gpt-6.2-astra", "gpt-6.2-sol"):
        f_intact = []
        for tid in c32:
            grp = gt32_near[gt32_near["target_id"] == tid]
            p = json.loads(Path(glob.glob(str(RES / f"s4_p1b_causal/cache/{m}__{tid}__intact__*.json"))[0]).read_text())["parsed"]
            f_intact.append(float(np.mean([abs(float(p[f"{int(r['i'])}_{int(r['j'])}"]["d_cb"]) - float(r["gt_d"])) for _, r in grp.iterrows()])))
        f_intact = np.array(f_intact)
        st = paired_summary(f_intact - nuis_disp_fam, strata=strata32)
        print(f"  {m:14s} intact ({f_intact.mean():.3f} A) - dispZ_linear ({nuis_disp_fam.mean():.3f} A): {st['mean']:+.3f} [{st['t_ci_lo']:+.3f},{st['t_ci_hi']:+.3f}] (boot [{st['boot_ci_lo']:+.3f},{st['boot_ci_hi']:+.3f}], p_t={st['p_t']:.4g}, p_perm={st['p_perm']:.4g})")

    # 4. Study 3 Identical-Wording Feedback Perturbation Suite (U3)
    u3_p = REV / "u3_feedback_perturb_confirm32.csv"
    if u3_p.exists():
        print("\n=== 4. Study 3 Identical-Wording Feedback Perturbation Suite (Confirm-32, Holm-adjusted) ===")
        u3 = pd.read_csv(u3_p)
        conds = ["unperturbed_solver", "noise_15deg", "noise_45deg", "noise_90deg", "wrong_target_solver"]
        piv_cp = u3.pivot(index="target_id", columns="cond", values="copy_frac_05").loc[c32] * 100.0
        piv_dd = u3.pivot(index="target_id", columns="cond", values="dist_r2_to_disp_all").loc[c32]
        piv_gt = u3.pivot(index="target_id", columns="cond", values="r2_gt_mae").loc[c32]
        piv_dg = u3.pivot(index="target_id", columns="cond", values="disp_gt_mae").loc[c32]
        r1_gt = u3[u3["cond"] == "unperturbed_solver"].set_index("target_id").loc[c32, "r1_gt_mae"].values
        print(f"  R1 baseline GT MAE = {r1_gt.mean():.2f} deg")
        for c in conds:
            sc = paired_summary(piv_cp[c].values, strata=strata32)
            sd = paired_summary(piv_dd[c].values, strata=strata32)
            sg = paired_summary(piv_gt[c].values, strata=strata32)
            print(
                f"  {c:20s} | copy={sc['mean']:5.2f}% [{sc['boot_ci_lo']:5.2f},{sc['boot_ci_hi']:5.2f}] (100%:{int((piv_cp[c]==100.0).sum()):2d}, 0%:{int((piv_cp[c]==0.0).sum()):2d}) "
                f"| |R2-disp|={sd['mean']:5.2f} [{sd['boot_ci_lo']:5.2f},{sd['boot_ci_hi']:5.2f}] "
                f"| disp_GT={piv_dg[c].mean():5.2f} | R2_GT={sg['mean']:5.2f} [{sg['boot_ci_lo']:5.2f},{sg['boot_ci_hi']:5.2f}]"
            )
        # Paired contrasts vs unperturbed_solver (4 altered vs unperturbed, Holm-adjusted)
        for metric_lbl, piv in (("|R2-disp|", piv_dd), ("R2_GT_MAE", piv_gt), ("copy_pct", piv_cp)):
            pvals, stats_l = [], []
            for c in conds[1:]:
                st = paired_summary(piv[c].values - piv["unperturbed_solver"].values, strata=strata32)
                stats_l.append((c, st)); pvals.append(st["p_t"])
            pholms = holm_adjust(pvals)
            print(f"  -- Paired vs unperturbed_solver ({metric_lbl}) --")
            for (c, st), ph in zip(stats_l, pholms):
                print(f"    {c:20s} - unpert: {st['mean']:+7.2f} [{st['t_ci_lo']:+7.2f},{st['t_ci_hi']:+7.2f}] (boot [{st['boot_ci_lo']:+7.2f},{st['boot_ci_hi']:+7.2f}], p_t={st['p_t']:.4g}, p_perm={st['p_perm']:.4g}, p_holm={ph:.4g})")

    # 5. Study 3 Closed-Loop 12-Pair Native Oracle Control (U4)
    u4_p = REV / "u4_12pair_native_oracle_confirm32.csv"
    if u4_p.exists():
        print("\n=== 5. Study 3 Closed-Loop 12-Pair Native Oracle Control (Confirm-32, 32 starts) ===")
        u4 = pd.read_csv(u4_p).set_index("target_id").loc[c32]
        p3 = pd.read_csv(RES / "s4_feedback_antiecho" / "s4_feedback_antiecho_confirm32.csv").set_index("target_id").loc[c32]
        print(f"  base_only_32={u4['base_only_32_tm'].mean():.4f} | solver_only_4x={p3['solver_only_4x_tm'].mean():.4f} | anti_echo={p3['seq_4round_antiecho_tm'].mean():.4f} | native_12pair_32={u4['native_12pair_32_tm'].mean():.4f}")
        for lbl, a, b in (
            ("native12 - base_only", u4["native_12pair_32_tm"].values, u4["base_only_32_tm"].values),
            ("native12 - solver_only_4x", u4["native_12pair_32_tm"].values, p3["solver_only_4x_tm"].values),
            ("native12 - anti_echo", u4["native_12pair_32_tm"].values, p3["seq_4round_antiecho_tm"].values),
            ("solver_only_4x - base_only", p3["solver_only_4x_tm"].values, u4["base_only_32_tm"].values),
        ):
            st = paired_summary(a - b, strata=strata32)
            print(f"  {lbl:28s}: {st['mean']:+.4f} [{st['t_ci_lo']:+.4f}, {st['t_ci_hi']:+.4f}] (boot [{st['boot_ci_lo']:+.4f}, {st['boot_ci_hi']:+.4f}], p_t={st['p_t']:.4g}, p_perm={st['p_perm']:.4g})")


if __name__ == "__main__":
    main()
