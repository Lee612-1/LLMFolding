#!/usr/bin/env python3
"""Analyze completed Pillar 4 dual-solver CSV + supplementary sensitivities for Appendix E & Section 7."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parent.parent
P4_DIR = ROOT / "results" / "confirm160" / "s4_oracle1L_sensitivity"


def _paired(a: np.ndarray, b: np.ndarray) -> str:
    d = a - b
    m = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(len(d)))
    crit = float(student_t.ppf(0.975, len(d) - 1))
    _, p = ttest_rel(a, b)
    return f"{m:+.4f} [{m-crit*se:+.4f}, {m+crit*se:+.4f}] (p={p:.4g})"


def main():
    main_csv = P4_DIR / "s4_oracle1L_dual_solver_confirm32.csv"
    extra_csv = P4_DIR / "s4_oracle1L_extra_sensitivities.csv"
    df = pd.read_csv(main_csv)
    print(f"Loaded {len(df)} rows ({len(df)*2} solver outcomes, {len(df)*12} total starts); unique targets={df['target_id'].nunique()}")
    print(f"Failures: FG failed_starts={df['fg_failed_starts'].sum()}/{len(df)*8} (all_fail={df['fg_all_failed'].sum()}/{len(df)}), "
          f"Tor failed_starts={df['tor_failed_starts'].sum()}/{len(df)*4} (all_fail={df['tor_all_failed'].sum()}/{len(df)}) | "
          f"Total: {df['fg_failed_starts'].sum()+df['tor_failed_starts'].sum()}/{len(df)*12} failed starts, "
          f"{df['fg_all_failed'].sum()+df['tor_all_failed'].sum()}/{len(df)*2} all-failed")

    order = ["native", "noise_15deg", "noise_30deg", "noise_45deg", "noise_60deg", "noise_75deg", "noise_90deg", "base", "flat", "actual_sol"]
    for dm in ("exact", "noisy_2A"):
        print(f"\n=== Distance Mode: {dm} ===")
        sub = df[df["dist_mode"] == dm]
        piv_fg = sub.pivot(index="target_id", columns="ori_mode", values="fg_top1_tm_raw" if "fg_top1_tm_raw" in sub.columns else "fg_top1_tm")
        piv_tr = sub.pivot(index="target_id", columns="ori_mode", values="tor_top1_tm_raw" if "tor_top1_tm_raw" in sub.columns else "tor_top1_tm")
        for om in order:
            if om in piv_fg.columns:
                fgm, fgse = piv_fg[om].mean(), piv_fg[om].sem()
                trm, trse = piv_tr[om].mean(), piv_tr[om].sem()
                print(f"  {om:12s} | FG: {fgm:.4f} +/- {fgse:.4f} | Tor: {trm:.4f} +/- {trse:.4f} | FG-Tor: {(piv_fg[om]-piv_tr[om]).mean():+.4f}")
        print("  -- Paired contrasts (All 32) --")
        for s_lbl, piv in (("FrameGas", piv_fg), ("Torsion ", piv_tr)):
            print(f"    {s_lbl} native - flat    : {_paired(piv['native'].values, piv['flat'].values)}")
            print(f"    {s_lbl} actual_sol - flat: {_paired(piv['actual_sol'].values, piv['flat'].values)}")
            print(f"    {s_lbl} actual_sol - base: {_paired(piv['actual_sol'].values, piv['base'].values)}")
        print(f"    Direct solver-disagreement (FG_nat-flat minus Tor_nat-flat): {_paired(piv_fg['native'].values - piv_fg['flat'].values, piv_tr['native'].values - piv_tr['flat'].values)}")
        print(f"    Per-target actual_sol > flat: FG {int((piv_fg['actual_sol'] > piv_fg['flat']).sum())}/32, Tor {int((piv_tr['actual_sol'] > piv_tr['flat']).sum())}/32")
        print("  -- Excl. 9SI4_A (n=31) --")
        for s_lbl, piv in (("FrameGas", piv_fg.drop(index="9SI4_A")), ("Torsion ", piv_tr.drop(index="9SI4_A"))):
            print(f"    {s_lbl} actual_sol - flat: {_paired(piv['actual_sol'].values, piv['flat'].values)}")

        if extra_csv.exists():
            ex = pd.read_csv(extra_csv)
            # 1. keep526 sensitivity
            ex_k = ex[(ex["sensitivity"] == "keep526") & (ex["dist_mode"] == dm)].set_index("target_id")
            if len(ex_k) > 0:
                fg_k = piv_fg["actual_sol"].copy(); tr_k = piv_tr["actual_sol"].copy()
                for tid, r in ex_k.iterrows():
                    fg_k.loc[tid] = r["fg_top1_tm"]; tr_k.loc[tid] = r["tor_top1_tm"]
                print("  -- keep526 sensitivity (orig 526 preserved) --")
                print(f"    FrameGas keep526={fg_k.mean():.4f} | keep526 - flat: {_paired(fg_k.values, piv_fg['flat'].values)}")
                print(f"    Torsion  keep526={tr_k.mean():.4f} | keep526 - flat: {_paired(tr_k.values, piv_tr['flat'].values)}")
            # 2. common mask on 9SI4_A
            ex_m = ex[(ex["sensitivity"] == "common_mask_9SI4") & (ex["dist_mode"] == dm)].set_index("ori_mode")
            if len(ex_m) > 0:
                fg_cm_nat = piv_fg["native"].copy(); fg_cm_nat.loc["9SI4_A"] = ex_m.loc["native", "fg_top1_tm"]
                fg_cm_flt = piv_fg["flat"].copy();   fg_cm_flt.loc["9SI4_A"] = ex_m.loc["flat", "fg_top1_tm"]
                tr_cm_nat = piv_tr["native"].copy(); tr_cm_nat.loc["9SI4_A"] = ex_m.loc["native", "tor_top1_tm"]
                tr_cm_flt = piv_tr["flat"].copy();   tr_cm_flt.loc["9SI4_A"] = ex_m.loc["flat", "tor_top1_tm"]
                print("  -- Common orientation-mask sensitivity (9SI4_A 20 edges masked) --")
                print(f"    FrameGas sol - flat_cm: {_paired(piv_fg['actual_sol'].values, fg_cm_flt.values)} | nat_cm - flat_cm: {_paired(fg_cm_nat.values, fg_cm_flt.values)}")
                print(f"    Torsion  sol - flat_cm: {_paired(piv_tr['actual_sol'].values, tr_cm_flt.values)} | nat_cm - flat_cm: {_paired(tr_cm_nat.values, tr_cm_flt.values)}")


if __name__ == "__main__":
    main()
