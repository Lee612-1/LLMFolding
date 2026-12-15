#!/usr/bin/env python3
"""Zero-cost forensic re-analysis requested by coauthor:
1. Claude & Gemini Stage 3 multi-threshold copying curves (<=0.5, <=2, <=5, <=10, <=15, <=25 deg)
   explaining Claude's Std (1.3% exact / high <=10-25 deg nudging echo) -> Warn (63.3%/58.2% binary adopt).
2. Forensic predictor analysis of the 9/32 wrong-protein targets Gemini rejected under Warn.
3. Complete Fallback-Free Stage 2 MAE + Q4 Log-Loss comparison across all 4 frontier LLMs.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_rel, wilcoxon

ROOT = Path(os.environ.get("LLMFOLD_ROOT", Path(__file__).resolve().parent.parent))
RES = ROOT / "results" / "confirm160"
REV = RES / "acl_revision"
OUT = RES / "coauthor_revision"
OUT.mkdir(parents=True, exist_ok=True)

tids = pd.read_csv(ROOT / "data/manifests/confirm32_subset.csv")["target_id"].tolist()
panels = json.loads((RES / "confirm160_blind_panels.json").read_text())
gt = pd.read_csv(RES / "confirm160_ground_truth_and_baselines.csv")
gt32 = gt[(gt["target_id"].isin(set(tids))) & (gt["gt_d"] < 20.0)].copy()


def cdist(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def run_stage3_threshold_curves():
    print("=== 1. STAGE 3 MULTI-THRESHOLD COPYING CURVES (<=0.5, <=2, <=5, <=10, <=15, <=25 deg) ===")
    thresholds = [0.5, 2.0, 5.0, 10.0, 15.0, 25.0]
    rows = []

    # Include gpt-6.2-sol from u3_feedback_perturb_cache + claude & gemini from crossfamily_cache
    for model, conds, cache_dir, prefix in [
        ("gpt-6.2-sol", ["unperturbed_solver", "wrong_target_solver"], REV / "u3_feedback_perturb_cache", ""),
        ("claude-opus-5-5", ["unperturbed_solver", "wrong_target_solver", "skeptical_true_solver", "skeptical_wrong_solver"], REV / "crossfamily_cache", "s3__claude-opus-5-5__"),
        ("gemini-4-neon", ["unperturbed_solver", "wrong_target_solver", "skeptical_true_solver", "skeptical_wrong_solver"], REV / "crossfamily_cache", "s3__gemini-4-neon__"),
    ]:
        for cond in conds:
            per_fam = {th: [] for th in thresholds}
            all_diffs = []
            for tid in tids:
                pat = f"{prefix}{cond}__{tid}__*.json"
                matches = sorted(cache_dir.glob(pat))
                assert matches, f"Missing {pat} in {cache_dir}"
                rec = json.loads(matches[0].read_text())
                disp = rec["displayed_angles"]
                pred = rec["parsed"]
                diffs = []
                for pk, dv in disp.items():
                    pv = pred.get(pk)
                    if not pv:
                        continue
                    for ch in ("theta_ij_deg", "theta_ji_deg"):
                        diffs.append(cdist(float(pv[ch]), float(dv[ch])))
                all_diffs.extend(diffs)
                arr = np.array(diffs)
                for th in thresholds:
                    per_fam[th].append(float(np.mean(arr <= th)) * 100.0)
            row = {
                "model": model, "cond": cond,
                "median_diff_deg": round(float(np.median(all_diffs)), 2),
                "mean_diff_deg": round(float(np.mean(all_diffs)), 2),
            }
            for th in thresholds:
                row[f"copy_le_{th:g}deg_pct"] = round(float(np.mean(per_fam[th])), 1)
            rows.append(row)
            print(
                f"  {model:16s} | {cond:22s} | med={row['median_diff_deg']:5.1f} | "
                + " ".join(f"<={th:g}:{row[f'copy_le_{th:g}deg_pct']:5.1f}%" for th in thresholds)
            )
    pd.DataFrame(rows).to_csv(OUT / "forensic_s3_copy_threshold_curves.csv", index=False)


def run_gemini_rejection_forensics():
    print("\n=== 2. GEMINI WARN WRONG-PROTEIN 9/32 REJECTION FORENSICS ===")
    s3 = pd.read_csv(REV / "xf_s3_feedback_skeptical_confirm32.csv")
    gw = s3[(s3["model"] == "gemini-4-neon") & (s3["cond"] == "skeptical_wrong_solver")].set_index("target_id").loc[tids]
    gt_sk = s3[(s3["model"] == "gemini-4-neon") & (s3["cond"] == "skeptical_true_solver")].set_index("target_id").loc[tids]

    # Compute structural / display features for each target's displayed wrong-protein panel
    feat_rows = []
    for tid in tids:
        rec_w = json.loads(sorted((REV / "crossfamily_cache").glob(f"s3__gemini-4-neon__skeptical_wrong_solver__{tid}__*.json"))[0].read_text())
        disp = rec_w["displayed_angles"]
        item = panels[tid]
        dca_set = {(min(int(c["i"]), int(c["j"])), max(int(c["i"]), int(c["j"]))) for c in item["dca_top40"][:40]}
        phis = [0.5 * (float(v["phi_ij_deg"]) + float(v["phi_ji_deg"])) for v in disp.values()]
        # Check how often extreme phi (<35 or >145) or high-Z DCA pairs got unusual phi
        dca_phis, non_dca_phis = [], []
        for p in item["pairs_12"]:
            pk = f"{p['i']}_{p['j']}"
            ph = 0.5 * (float(disp[pk]["phi_ij_deg"]) + float(disp[pk]["phi_ji_deg"]))
            if (min(p["i"], p["j"]), max(p["i"], p["j"])) in dca_set:
                dca_phis.append(ph)
            else:
                non_dca_phis.append(ph)
        rejected = int(gw.loc[tid, "copy_frac_05"] < 0.5)
        feat_rows.append({
            "target_id": tid,
            "rejected_wrong": rejected,
            "rejected_true": int(gt_sk.loc[tid, "copy_frac_05"] < 0.5),
            "L": int(item["L"]),
            "neff": float(item["neff"]),
            "dist_r1_to_disp": float(gw.loc[tid, "dist_r1_to_disp_all"]),
            "disp_gt_mae": float(gw.loc[tid, "disp_gt_mae"]),
            "r1_gt_mae": float(gw.loc[tid, "r1_gt_mae"]),
            "mean_phi": float(np.mean(phis)),
            "std_phi": float(np.std(phis)),
            "min_phi": float(np.min(phis)),
            "max_phi": float(np.max(phis)),
            "dca_mean_phi": float(np.mean(dca_phis)) if dca_phis else float("nan"),
        })
    fdf = pd.DataFrame(feat_rows)
    fdf.to_csv(OUT / "forensic_gemini_warn_rejections.csv", index=False)
    rej = fdf[fdf["rejected_wrong"] == 1]
    acc = fdf[fdf["rejected_wrong"] == 0]
    print(f"  Rejected wrong ({len(rej)}/32): {rej['target_id'].tolist()}")
    print(f"  Rejected true  ({int(fdf['rejected_true'].sum())}/32): {fdf[fdf['rejected_true']==1]['target_id'].tolist()}")
    for col in ["L", "neff", "dist_r1_to_disp", "disp_gt_mae", "r1_gt_mae", "mean_phi", "std_phi", "min_phi", "max_phi", "dca_mean_phi"]:
        a = rej[col].dropna().values
        b = acc[col].dropna().values
        p = float(mannwhitneyu(a, b).pvalue)
        print(f"    {col:18s}: rejected={a.mean():7.2f} vs copied={b.mean():7.2f} (MWU p={p:.4f})")


def run_stage2_fallback_free_table():
    print("\n=== 3. STAGE 2 FALLBACK-FREE MAE & Q4 LOG-LOSS SUMMARY (ALL 4 FRONTIER LLMs) ===")
    # Recompute fallback-free MAE and Q4 NLL directly from raw cache JSONs for GPT-6.2-astra, GPT-6.2-sol, Claude, Gemini!
    def q4_idx(deg):
        w = ((deg + 180.0) % 360.0) - 180.0
        return 0 if w < -90.0 else (1 if w < 0.0 else (2 if w < 90.0 else 3))

    rows = []
    for model, cache_dir, pat_tpl in [
        ("gpt-6.2-astra", REV / "u2_ori_cf_cache", "gpt-6.2-astra__{tid}__{cond}__*.json"),
        ("gpt-6.2-sol", REV / "u2_ori_cf_cache", "gpt-6.2-sol__{tid}__{cond}__*.json"),
        ("claude-opus-5-5", REV / "crossfamily_cache", "s2__claude-opus-5-5__{tid}__{cond}__*.json"),
        ("gemini-4-neon", REV / "crossfamily_cache", "s2__gemini-4-neon__{tid}__{cond}__*.json"),
    ]:
        for cond in ["intact", "masked_seq", "fixed_ep_score_perm", "rewired_ep_perm"]:
            for tid in tids:
                matches = sorted(cache_dir.glob(pat_tpl.format(tid=tid, cond=cond)))
                rec = json.loads(matches[0].read_text())
                p = rec["parsed"]
                grp = gt32[gt32["target_id"] == tid]
                std_e, fbf_e, nlls = [], [], []
                n_abs = n_ang = 0
                for _, g in grp.iterrows():
                    pk = f"{int(g['i'])}_{int(g['j'])}"
                    pv = p.get(pk)
                    for ch_d, ch_a, ch_q, gtv, prv in (
                        ("theta_ij_deg", "theta_ij_abstained", "theta_ij_q4", float(g["gt_th_ij"]), float(g["prior_th_ij"])),
                        ("theta_ji_deg", "theta_ji_abstained", "theta_ji_q4", float(g["gt_th_ji"]), float(g["prior_th_ji"])),
                    ):
                        n_ang += 1
                        if pv:
                            std_e.append(cdist(float(pv[ch_d]), gtv))
                            if bool(pv.get(ch_a, False)):
                                n_abs += 1
                                fbf_e.append(90.0)
                            else:
                                fbf_e.append(cdist(float(pv[ch_d]), gtv))
                            q = np.clip(np.asarray(pv[ch_q], dtype=float), 1e-6, 1.0)
                            q /= q.sum()
                            nlls.append(-math.log(float(q[q4_idx(gtv)])))
                        else:
                            std_e.append(cdist(prv, gtv))
                            n_abs += 1
                            fbf_e.append(90.0)
                            nlls.append(-math.log(0.25))
                rows.append({
                    "model": model, "cond": cond, "target_id": tid,
                    "std_mae": float(np.mean(std_e)),
                    "fb_free_mae": float(np.mean(fbf_e)),
                    "q4_logloss": float(np.mean(nlls)),
                    "n_abstain": n_abs, "n_angles": n_ang,
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "forensic_s2_fallback_free_all4.csv", index=False)
    for m in ["gpt-6.2-astra", "gpt-6.2-sol", "claude-opus-5-5", "gemini-4-neon"]:
        gi = df[(df["model"] == m) & (df["cond"] == "intact")].set_index("target_id").loc[tids]
        gm = df[(df["model"] == m) & (df["cond"] == "masked_seq")].set_index("target_id").loc[tids]
        d_std = (gm["std_mae"] - gi["std_mae"]).mean()
        d_fbf = (gm["fb_free_mae"] - gi["fb_free_mae"]).mean()
        p_fbf = ttest_rel(gm["fb_free_mae"], gi["fb_free_mae"]).pvalue
        d_ll = (gm["q4_logloss"] - gi["q4_logloss"]).mean()
        p_ll = ttest_rel(gm["q4_logloss"], gi["q4_logloss"]).pvalue
        print(
            f"  {m:16s} | Intact: fbf={gi['fb_free_mae'].mean():.2f}, LL={gi['q4_logloss'].mean():.4f} "
            f"| Mask-Intact: std={d_std:+6.2f}, fbf={d_fbf:+6.2f} (p={p_fbf:.3f}), dLL={d_ll:+.4f} (p={p_ll:.3f})"
        )


if __name__ == "__main__":
    run_stage3_threshold_curves()
    run_gemini_rejection_forensics()
    run_stage2_fallback_free_table()
