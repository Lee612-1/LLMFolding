"""Comprehensive statistical analysis & candidate-basin diagnostics for Studies 1A, 1B, 2, and 3B.

Computes exact bootstrap 95% CIs (10,000 resamples), paired Wilcoxon / exact binomial / McNemar p-values,
and measures exact C-alpha RMSDs of Study 1B's archived candidates (`candidates/*.npy`) to link Study 1A
(sigma = 0, 1, 2 A) directly to Study 1B's self-verification regret!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.metrics import bundle_handedness_3h, kabsch_align, parse_backbone_pdb, tm_score_fixed_order

V3_ROOT = Path(__file__).resolve().parents[1]


def boot_ci(vals, n_boot: int = 10000, seed: int = 42):
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(arr.mean()), 4), round(float(lo), 4), round(float(hi), 4)


def main():
    report = {}

    # =========================================================================
    # STUDY 1A: Energy-Funnel Fragility Curve (Symmetric 3-Helix Isomers)
    # =========================================================================
    s1a = pd.read_csv(V3_ROOT / "results/study1_funnel/study1a_fragility_summary.csv")
    print("=== STUDY 1A: Symmetric 3-Helix Topological Isomers (N=16/sigma, 8A/8B balanced) ===")
    s1a_stats = {}
    for model in ("claude-opus-5-5", "gemini-4-neon"):
        s1a_stats[model] = {}
        for sigma in ("sigma0", "sigma1", "sigma2"):
            sub = s1a[(s1a["model"] == model) & (s1a["sigma"] == sigma)]
            k = int(sub["llm_correct"].sum())
            n = len(sub)
            pval = float(stats.binomtest(k, n, 0.5, alternative="greater").pvalue)
            s1a_stats[model][sigma] = {"k": k, "n": n, "acc": round(k / n, 4), "binom_p_vs_50pct": round(pval, 6)}
            print(f"  {model:16s} | {sigma}: {k:2d}/{n} ({100*k/n:5.1f}%) | exact binom p vs 50% = {pval:.5f}")
        # Pooled across all 3 sigmas (N=48)
        sub_all = s1a[s1a["model"] == model]
        k_all = int(sub_all["llm_correct"].sum())
        p_all = float(stats.binomtest(k_all, len(sub_all), 0.5, alternative="greater").pvalue)
        print(f"  {model:16s} | POOLED: {k_all:2d}/{len(sub_all)} ({100*k_all/len(sub_all):5.1f}%) | p = {p_all:.2e}")
        # Fisher exact test sigma0+1 vs sigma2 for Gemini
        s01 = s1a[(s1a["model"] == model) & (s1a["sigma"].isin(["sigma0", "sigma1"]))]
        s2 = s1a[(s1a["model"] == model) & (s1a["sigma"] == "sigma2")]
        _, p_drop = stats.fisher_exact([[int(s01["llm_correct"].sum()), int((~s01["llm_correct"]).sum())],
                                        [int(s2["llm_correct"].sum()), int((~s2["llm_correct"]).sum())]])
        s1a_stats[model]["fisher_p_s01_vs_s2"] = round(float(p_drop), 5)
        print(f"  {model:16s} | Fisher exact (s0+s1 vs s2): p = {p_drop:.5f}")
    report["study1a"] = s1a_stats

    # =========================================================================
    # STUDY 1B: Blind Folding vs Generate-and-Verify + Candidate RMSD Anatomy
    # =========================================================================
    s1b = pd.read_csv(V3_ROOT / "results/study1_funnel/study1b_gen_verify_summary.csv")
    bb_dir = V3_ROOT / "results/study1_funnel/backbones/sigma0"
    print("\n=== STUDY 1B: Blind Folding vs Generate-and-Verify + Candidate Basin RMSD ===")
    s1b_stats = {}
    cand_anatomy = []
    for model in ("claude-opus-5-5", "gemini-4-neon"):
        s1b_stats[model] = {}
        for arm in ("baseline_blind", "gen_verify_search"):
            sub = s1b[(s1b["model"] == model) & (s1b["arm"] == arm)]
            valid = sub[sub["ok"] == True]
            m_tm, lo_tm, hi_tm = boot_ci(valid["tm"])
            m_ld, lo_ld, hi_ld = boot_ci(valid["lddt"])
            hk = int(valid["hand_ok"].sum())
            d = {
                "n_valid": len(valid), "n_total": len(sub),
                "tm_mean_ci": [m_tm, lo_tm, hi_tm], "lddt_mean_ci": [m_ld, lo_ld, hi_ld],
                "hand_ok": f"{hk}/{len(valid)}",
            }
            if arm == "gen_verify_search":
                mo, loo, hio = boot_ci(valid["oracle_best_cand_tm"])
                mr, lor, hir = boot_ci(valid["verifier_regret_tm"])
                # Paired Wilcoxon: oracle_best_cand_tm vs selected tm (one-sided)
                diffs = (valid["oracle_best_cand_tm"] - valid["tm"]).values
                nz = diffs[diffs > 1e-6]
                w_p = float(stats.wilcoxon(nz, alternative="greater").pvalue) if len(nz) >= 3 else np.nan
                d["oracle_tm_ci"] = [mo, loo, hio]
                d["regret_tm_ci"] = [mr, lor, hir]
                d["n_positive_regret"] = int(np.sum(diffs > 0.01))
                d["n_wrong_hand_regret"] = int(np.sum((~valid["hand_ok"]) & (valid["oracle_hand_ok"] == True)))
                d["wilcoxon_regret_p"] = round(w_p, 5) if np.isfinite(w_p) else None

                # Compute exact RMSD of best right-hand candidate vs selected wrong-hand candidate!
                for _, r in valid.iterrows():
                    cid = r["case_id"]
                    _, ref_ca, _ = parse_backbone_pdb(bb_dir / f"{cid}.pdb")
                    th = bundle_handedness_3h(ref_ca)
                    cdir = V3_ROOT / "results/study1_funnel/study1b_runs" / model / cid / "gen_verify_search" / "candidates"
                    best_rmsd = 999.0; best_tm = 0.0
                    for cf in sorted(cdir.glob("*.npy")):
                        arr = np.load(cf)
                        if arr.shape == ref_ca.shape and np.all(np.isfinite(arr)):
                            _, rm = kabsch_align(arr, ref_ca)
                            tm = tm_score_fixed_order(arr, ref_ca)
                            if tm > best_tm:
                                best_tm = tm; best_rmsd = rm
                    cand_anatomy.append({
                        "model": model, "case_id": cid, "hand_ok": bool(r["hand_ok"]),
                        "sel_tm": float(r["tm"]), "sel_rmsd": float(r["rmsd"]),
                        "oracle_tm": round(best_tm, 4), "oracle_rmsd": round(best_rmsd, 3),
                        "regret_tm": round(best_tm - float(r["tm"]), 4),
                    })
            s1b_stats[model][arm] = d
            print(f"  {model:16s} | {arm:17s} (n={len(valid)}/{len(sub)}): TM={m_tm:.3f} [{lo_tm:.3f},{hi_tm:.3f}] | hand={hk}/{len(valid)}" +
                  (f" | oracleTM={d['oracle_tm_ci'][0]:.3f} [{d['oracle_tm_ci'][1]:.3f},{d['oracle_tm_ci'][2]:.3f}] | regret={d['regret_tm_ci'][0]:.3f}" if arm == "gen_verify_search" else ""))

    ca_df = pd.DataFrame(cand_anatomy)
    print("\n=== Study 1B Candidate Basin RMSD Anatomy (Why Verifier Succeeds vs Fails!) ===")
    for model, g in ca_df.groupby("model"):
        ok_g = g[g["hand_ok"] == True]
        bad_g = g[g["hand_ok"] == False]
        print(f"  {model:16s}: ALL oracle_RMSD mean={g['oracle_rmsd'].mean():.2f}A (median={g['oracle_rmsd'].median():.2f}A) | "
              f"When verifier WON (n={len(ok_g)}): oracle_RMSD={ok_g['oracle_rmsd'].mean():.2f}A, sel_TM={ok_g['sel_tm'].mean():.3f} | "
              f"When verifier LOST (n={len(bad_g)}): oracle_RMSD={bad_g['oracle_rmsd'].mean():.2f}A, oracle_TM={bad_g['oracle_tm'].mean():.3f} -> sel_TM={bad_g['sel_tm'].mean():.3f}")
    report["study1b"] = s1b_stats
    report["study1b_cand_anatomy"] = cand_anatomy

    # =========================================================================
    # STUDY 2: Anchoring & Zero-Coordinate Contact Decoupling (N=12 x 2 models)
    # =========================================================================
    s2 = pd.read_csv(V3_ROOT / "results/study2_anchoring/study2_anchoring_summary.csv")
    esm = pd.read_csv(str(Path(__file__).resolve().parents[1] / "data/confirm160_esmfold_summary.csv")).set_index("target_id")
    tids = sorted(s2["target_id"].unique())
    print(f"\n=== STUDY 2: Anchoring & Contact Decoupling (N=12 2026-novel, ESMFold mean TM = {esm.loc[tids, 'tm_score'].mean():.4f}) ===")
    s2_stats = {"esmfold_mean_tm": round(float(esm.loc[tids, "tm_score"].mean()), 4)}
    for model in ("claude-opus-5-5", "gemini-4-neon"):
        s2_stats[model] = {}
        for cond in ("C0_seq_only", "C1_gap12_anchored", "C2_gap30_anchored", "C3_sparse20_anchors", "C4_oracle_binary_contact", "C5_oracle_dist_contact"):
            sub = s2[(s2["model"] == model) & (s2["cond"] == cond) & (s2["ok"] == True)]
            m_tm, lo_tm, hi_tm = boot_ci(sub["tm"])
            m_bh, lo_bh, hi_bh = boot_ci(sub["tm_best_hand"])
            m_ld, lo_ld, hi_ld = boot_ci(sub["lddt"])
            m_f1, _, _ = boot_ci(sub["lr_contact_f1"])
            rec = {
                "n_valid": len(sub),
                "tm_ci": [m_tm, lo_tm, hi_tm], "tm_best_hand_ci": [m_bh, lo_bh, hi_bh],
                "lddt_ci": [m_ld, lo_ld, hi_ld], "lr_f1_mean": m_f1,
                "n_mirror_flipped": int(sub["mirror_flipped"].sum()),
            }
            if cond in ("C1_gap12_anchored", "C2_gap30_anchored"):
                mg, log, hig = boot_ci(sub["gap_rmsd_anchor_frame"])
                rec["gap_rmsd_ci"] = [mg, log, hig]
            s2_stats[model][cond] = rec
            extra = f" | gapRMSD={rec['gap_rmsd_ci'][0]:.2f}A" if "gap_rmsd_ci" in rec else ""
            print(f"  {model:16s} | {cond:24s} (n={len(sub):2d}): TM={m_tm:.3f} [{lo_tm:.3f},{hi_tm:.3f}] | bestH={m_bh:.3f} | lDDT={m_ld:.3f} | LR-F1={m_f1:.3f}{extra}")
        # Paired Wilcoxon C4 vs C0 and C5 vs C0
        c0 = s2[(s2["model"] == model) & (s2["cond"] == "C0_seq_only") & (s2["ok"] == True)].set_index("target_id")["tm"]
        for cmp_c in ("C4_oracle_binary_contact", "C5_oracle_dist_contact"):
            cc = s2[(s2["model"] == model) & (s2["cond"] == cmp_c) & (s2["ok"] == True)].set_index("target_id")["tm"]
            common = c0.index.intersection(cc.index)
            diff = (cc.loc[common] - c0.loc[common]).values
            p = float(stats.wilcoxon(diff, alternative="greater").pvalue)
            s2_stats[model][f"delta_{cmp_c}_vs_C0"] = {"n": len(common), "mean_delta": round(float(diff.mean()), 4), "wilcoxon_p": round(p, 6)}
            print(f"  {model:16s} | Paired {cmp_c} - C0 (n={len(common)}): delta = +{diff.mean():.3f} TM | Wilcoxon p = {p:.6f}")
    report["study2"] = s2_stats

    # =========================================================================
    # STUDY 3B: Zero-Shortcut Natural 2026 Fold Recognition (sigma0 vs sigma2)
    # =========================================================================
    s3b = pd.read_csv(V3_ROOT / "results/study3b_natural_funnel/study3b_natural_funnel_summary.csv")
    print("\n=== STUDY 3B: Zero-Shortcut Natural 2026 Fold Recognition (N=8/sigma, 4-way chance=25%) ===")
    s3b_stats = {}
    for model in ("claude-opus-5-5", "gemini-4-neon"):
        s3b_stats[model] = {}
        for sigma in ("sigma0", "sigma2"):
            sub = s3b[(s3b["model"] == model) & (s3b["sigma"] == sigma)]
            val = sub[sub["ok"] == True]
            k = int(val["llm_correct"].sum())
            n = len(val)
            p = float(stats.binomtest(k, n, 0.25, alternative="greater").pvalue)
            s3b_stats[model][sigma] = {"k": k, "n_valid": n, "n_all": len(sub), "acc_valid": round(k / n, 4), "binom_p_vs_25pct": round(p, 7)}
            print(f"  {model:16s} | {sigma}: {k}/{n} valid ({100*k/n:.1f}%) | exact binom p vs 25% = {p:.2e}")
    all_val = s3b[s3b["ok"] == True]
    k_tot, n_tot = int(all_val["llm_correct"].sum()), len(all_val)
    p_tot = float(stats.binomtest(k_tot, n_tot, 0.25, alternative="greater").pvalue)
    s3b_stats["pooled_valid"] = {"k": k_tot, "n": n_tot, "acc": round(k_tot / n_tot, 4), "binom_p": p_tot}
    print(f"  POOLED BOTH MODELS (valid): {k_tot}/{n_tot} ({100*k_tot/n_tot:.1f}%) | exact binom p = {p_tot:.2e}")
    report["study3b"] = s3b_stats

    out_p = V3_ROOT / "results" / "stats_studies_1_2_3b.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved complete stats report to {out_p}")


if __name__ == "__main__":
    main()
