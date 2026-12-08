"""Unified statistical analysis across all four v3 formal studies (1A, 1B, 2, 3A, 3B).

Saves `v3_formal/results/stats_all_studies.json` combining the audited `stats_studies_1_2_3b.json`
with exact Study 3A statistics (Mann-Whitney U fold-complexity separation, paired Wilcoxon round-trip
drop, bootstrap 95% CIs, and per-model/per-class breakdowns).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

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
    base = json.loads((V3_ROOT / "results/stats_studies_1_2_3b.json").read_text())

    des = pd.read_csv(V3_ROOT / "results/study3a_design/study3a_designability_summary.csv")
    ref = pd.read_csv(V3_ROOT / "results/study3a_design/study3a_roundtrip_summary.csv")
    best_mpnn = (
        des[des["seq_source"].str.startswith("mpnn")]
        .sort_values("sc_tm", ascending=False)
        .groupby(["model", "design_id"], as_index=False)
        .first()
    )
    inv_only = des[des["seq_source"] == "llm_invfold"].copy()

    # Fold-complexity wall: all_alpha (n=6) vs alpha_beta + all_beta (n=12)
    alpha_vals = best_mpnn[best_mpnn["fold_class"] == "all_alpha"]["sc_tm"].values
    non_alpha_vals = best_mpnn[best_mpnn["fold_class"] != "all_alpha"]["sc_tm"].values
    u_stat, mw_p = stats.mannwhitneyu(alpha_vals, non_alpha_vals, alternative="greater")
    auroc = float(u_stat / (len(alpha_vals) * len(non_alpha_vals)))

    s3a = {
        "n_designs_total": len(best_mpnn),
        "n_refold_total": len(ref),
        "designability_best_mpnn_by_model_class": {},
        "designability_llminv_by_model_class": {},
        "complexity_wall_alpha_vs_nonalpha": {
            "all_alpha_n": int(len(alpha_vals)),
            "all_alpha_sc_tm_ci": list(boot_ci(alpha_vals)),
            "all_alpha_min_max": [round(float(alpha_vals.min()), 4), round(float(alpha_vals.max()), 4)],
            "non_alpha_n": int(len(non_alpha_vals)),
            "non_alpha_sc_tm_ci": list(boot_ci(non_alpha_vals)),
            "non_alpha_min_max": [round(float(non_alpha_vals.min()), 4), round(float(non_alpha_vals.max()), 4)],
            "delta_mean": round(float(alpha_vals.mean() - non_alpha_vals.mean()), 4),
            "mannwhitney_u": float(u_stat),
            "auroc": round(auroc, 4),
            "mannwhitney_p_one_sided": float(mw_p),
        },
        "roundtrip_all_18": {},
        "roundtrip_mpnn_all_alpha_6": {},
        "roundtrip_by_model_class": {},
    }

    for (m, fc), g in best_mpnn.groupby(["model", "fold_class"]):
        s3a["designability_best_mpnn_by_model_class"].setdefault(m, {})[fc] = {
            "n": len(g),
            "sc_tm_mean": round(float(g["sc_tm"].mean()), 4),
            "sc_rmsd_mean": round(float(g["sc_rmsd"].mean()), 3),
            "plddt_mean": round(float(g["plddt"].mean()), 3),
        }
    for (m, fc), g in inv_only.groupby(["model", "fold_class"]):
        s3a["designability_llminv_by_model_class"].setdefault(m, {})[fc] = {
            "n": len(g),
            "sc_tm_mean": round(float(g["sc_tm"].mean()), 4),
            "sc_rmsd_mean": round(float(g["sc_rmsd"].mean()), 3),
            "plddt_mean": round(float(g["plddt"].mean()), 3),
        }

    # Roundtrip all 18
    drops_esm = (ref["sc_tm"] - ref["tm_vs_esm"]).values
    drops_des = (ref["sc_tm"] - ref["tm_vs_design"]).values
    w_esm = float(stats.wilcoxon(drops_esm, alternative="greater").pvalue)
    w_des = float(stats.wilcoxon(drops_des, alternative="greater").pvalue)
    s3a["roundtrip_all_18"] = {
        "n": len(ref),
        "n_dropped_vs_esm": int(np.sum(drops_esm > 0)),
        "sc_tm_ci": list(boot_ci(ref["sc_tm"])),
        "tm_vs_esm_ci": list(boot_ci(ref["tm_vs_esm"])),
        "tm_vs_design_ci": list(boot_ci(ref["tm_vs_design"])),
        "lddt_vs_esm_ci": list(boot_ci(ref["lddt_vs_esm"])),
        "mean_drop_vs_esm": round(float(drops_esm.mean()), 4),
        "wilcoxon_p_vs_esm": w_esm,
        "mean_drop_vs_design": round(float(drops_des.mean()), 4),
        "wilcoxon_p_vs_design": w_des,
    }

    # Roundtrip best MPNN all_alpha (n=6)
    aa_mpnn = ref[(ref["fold_class"] == "all_alpha") & (ref["seq_source"].str.startswith("mpnn"))]
    d_aa = (aa_mpnn["sc_tm"] - aa_mpnn["tm_vs_esm"]).values
    s3a["roundtrip_mpnn_all_alpha_6"] = {
        "n": len(aa_mpnn),
        "sc_tm_mean": round(float(aa_mpnn["sc_tm"].mean()), 4),
        "tm_vs_esm_mean": round(float(aa_mpnn["tm_vs_esm"].mean()), 4),
        "tm_vs_design_mean": round(float(aa_mpnn["tm_vs_design"].mean()), 4),
        "mean_drop_vs_esm": round(float(d_aa.mean()), 4),
        "wilcoxon_p": float(stats.wilcoxon(d_aa, alternative="greater").pvalue),
    }

    for (m, fc), g in ref.groupby(["model", "fold_class"]):
        s3a["roundtrip_by_model_class"].setdefault(m, {})[fc] = {
            "n": len(g),
            "sc_tm_mean": round(float(g["sc_tm"].mean()), 4),
            "tm_vs_design_mean": round(float(g["tm_vs_design"].mean()), 4),
            "tm_vs_esm_mean": round(float(g["tm_vs_esm"].mean()), 4),
            "lddt_vs_esm_mean": round(float(g["lddt_vs_esm"].mean()), 4),
        }

    base["study3a"] = s3a
    out_p = V3_ROOT / "results/stats_all_studies.json"
    out_p.write_text(json.dumps(base, indent=2))
    print(json.dumps(s3a, indent=2))
    print(f"\nSaved unified stats to {out_p}")


if __name__ == "__main__":
    main()
