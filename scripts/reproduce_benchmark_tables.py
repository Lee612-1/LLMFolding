#!/usr/bin/env python3
"""Standalone read-only reporting script reproducing ALL paper statistics from raw artifacts
without modifying any locked v6 script or manifest.

Reproduces:
  1. Primary H1 stratified paired-family one-sided t-tests with stable scipy.stats.t.sf tails & exploratory <0 deg conjunction
  2. Precision-aware (0.001 A PDB 3-decimal match) mmCIF construct-tag audit (54/156 PDB chains: 153 expression-tag, 4 cloning-artifact)
     and post-hoc sensitivities: n=159 (excl. T1299) and n=105 (excl. T1299 + 54 tagged PDB chains)
  3. Pillar 2 4-fold family-held-out linear nuisance baselines (full-Z and displayed-Z-only) & paired Sol/Astra rewiring CIs
  4. Pillar 3 unrounded <=0.5 deg copying fractions directly from raw R2 caches & R1 folded JSON (equal-family 21.11% vs 0.39%,
     pooled 162/766=21.15% vs 3/768=0.39%, paired +20.71 pp [+6.39, +35.04] pp)
  5. Worked end-to-end scoring example (10UV_A, raw gpt-6.2-astra, pair 57_72 = +5.159 deg) AND independent 10-pair family average (-19.942 deg)
  6. Pillar 4 dual-solver oracle_1.0L orientation sensitivity (640 rows = 1,280 solver outcomes, 7,680 starts; float64
     statistics on 4-decimal archived per-target TM scores from evaluate_prediction): all 10 regimes (mean +/- SEM, FG-Tor),
     all 12 paired contrasts, direct solver-disagreement interaction, per-target Sol>Flat counts, plus 9SI4_A exclusion,
     keep526 (original 526 preserved), and 9SI4_A common orientation-mask sensitivities (including nat_cm - flat_cm)
"""
from __future__ import annotations

import glob
import json
import math
import shlex
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from scipy.stats import ttest_rel
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "confirm160"
CIF_DIR = ROOT / "data" / "confirm160" / "cifs"
PDB_DIR = ROOT / "data" / "confirm160" / "pdbs"


def _cdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(((a - b + 180.0) % 360.0) - 180.0)


def _strat_ttest(values: np.ndarray, strata: np.ndarray, threshold: float, direction: str) -> dict:
    mask = np.isfinite(values)
    v = values[mask]
    s = strata[mask]
    y = (threshold - v) if direction == "less" else (v - threshold)
    N = len(y)
    mean = float(np.mean(v))
    margin = float(np.mean(y))
    pooled_var = float(np.var(y, ddof=1))
    uniq, cnts = np.unique(s, return_counts=True)
    vterms = []
    df_den = 0.0
    for u, nh in zip(uniq, cnts):
        yh = y[s == u]
        w = nh / float(N)
        sh2 = float(np.var(yh, ddof=1)) if nh >= 2 else pooled_var
        vh = (w * w) * (sh2 / float(nh))
        vterms.append(vh)
        if nh >= 2 and vh > 0:
            df_den += (vh * vh) / float(nh - 1)
    se = math.sqrt(max(1e-18, float(sum(vterms))))
    dof = min(float(N - 1), max(1.0, (float(sum(vterms)) ** 2) / df_den if df_den > 0 else float(N - 1)))
    t_stat = margin / se
    p_sf = float(student_t.sf(t_stat, df=dof))
    crit = float(student_t.ppf(0.975, df=dof))
    return {"n": N, "mean": mean, "ci_lo": mean - crit * se, "ci_hi": mean + crit * se, "t": t_stat, "df": dof, "p_sf": p_sf}


def _parse_cif_loop(lines: list[str], prefix: str) -> tuple[list[str], list[list[str]]]:
    cols, rows = [], []
    i = 0
    n = len(lines)
    while i < n:
        if lines[i].strip() == "loop_":
            j = i + 1
            c = []
            while j < n and lines[j].strip().startswith("_"):
                c.append(lines[j].strip())
                j += 1
            if c and any(x.startswith(prefix) for x in c):
                cols = c
                buf = []
                while j < n:
                    s = lines[j].strip()
                    if not s or s.startswith("#") or s.startswith("loop_") or s.startswith("_"):
                        break
                    if s.startswith(";"):
                        # multiline text field
                        val = [s[1:]]
                        j += 1
                        while j < n and not lines[j].startswith(";"):
                            val.append(lines[j].rstrip("\n"))
                            j += 1
                        buf.append(" ".join(val))
                        j += 1
                        continue
                    buf.extend(shlex.split(s, posix=True))
                    while len(buf) >= len(cols):
                        rows.append(buf[: len(cols)])
                        buf = buf[len(cols) :]
                    j += 1
                return cols, rows
            i = j
        else:
            i += 1
    return cols, rows


def audit_retained_construct_tags(man_df: pd.DataFrame) -> tuple[set[str], int, int, int]:
    """Match deposited _struct_ref_seq_dif expression-tag/cloning-artifact residues to cleaned PDB CA coordinates at 3-decimal PDB precision.

    Falls back to the pre-audited `confirm160_construct_tag_audit.json` (or `has_construct_tag` column
    in `confirm160_with_depth.csv`) when raw mmCIF/PDB archives are not present locally.
    """
    if (not CIF_DIR.exists() or not PDB_DIR.exists()):
        audit_json = ROOT / "data" / "manifests" / "confirm160_construct_tag_audit.json"
        if audit_json.exists():
            obj = json.loads(audit_json.read_text())
            return (
                set(obj["tagged_chains"]),
                int(obj["n_expr_tag_residues"]),
                int(obj["n_cloning_artifact_residues"]),
                int(obj["n_tagged_in_2026"]),
            )
        if "has_construct_tag" in man_df.columns:
            tagged = set(man_df.loc[man_df["has_construct_tag"] == 1, "target_id"].astype(str))
            n_2026 = int(((man_df["has_construct_tag"] == 1) & (man_df["cohort"].astype(str) == "temporal_2026")).sum())
            return tagged, 0, 0, n_2026
    tagged_chains: set[str] = set()
    n_expr = 0
    n_clone = 0
    n_2026 = 0
    for _, r in man_df.iterrows():
        tid = str(r["target_id"])
        if str(r["cohort"]) == "casp16":
            continue
        pdb_id = tid.split("_")[0]
        chain_id = tid.split("_")[1]
        cif_p = CIF_DIR / f"{pdb_id}.cif"
        pdb_p = PDB_DIR / f"{tid}.pdb"
        if not cif_p.exists() or not pdb_p.exists():
            continue
        # Assayed PDB CA residues: (resname, rounded 3-decimal xyz)
        pdb_cas = set()
        for ln in pdb_p.read_text(errors="ignore").splitlines():
            if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA":
                rname = ln[17:20].strip()
                xyz = (round(float(ln[30:38]), 3), round(float(ln[38:46]), 3), round(float(ln[46:54]), 3))
                pdb_cas.add((rname, xyz))

        cif_lines = cif_p.read_text(errors="ignore").splitlines()
        d_cols, d_rows = _parse_cif_loop(cif_lines, "_struct_ref_seq_dif.")
        if not d_cols:
            # Handle single-record non-loop _struct_ref_seq_dif
            kv = {}
            for ln in cif_lines:
                s = ln.strip()
                if s.startswith("_struct_ref_seq_dif."):
                    parts = shlex.split(s, posix=True)
                    if len(parts) >= 2:
                        kv[parts[0]] = parts[1]
            if kv:
                d_cols = list(kv.keys())
                d_rows = [[kv[c] for c in d_cols]]
        if not d_cols:
            continue
        cidx = {c: i for i, c in enumerate(d_cols)}
        tag_keys = {}  # (chain, seq_num, mon_id) -> detail
        for row in d_rows:
            det = row[cidx["_struct_ref_seq_dif.details"]].lower() if "_struct_ref_seq_dif.details" in cidx else ""
            if "expression tag" not in det and "cloning artifact" not in det:
                continue
            ch = row[cidx["_struct_ref_seq_dif.pdbx_pdb_strand_id"]] if "_struct_ref_seq_dif.pdbx_pdb_strand_id" in cidx else ""
            if ch != chain_id:
                continue
            snum = row[cidx["_struct_ref_seq_dif.seq_num"]] if "_struct_ref_seq_dif.seq_num" in cidx else ""
            mon = row[cidx["_struct_ref_seq_dif.mon_id"]] if "_struct_ref_seq_dif.mon_id" in cidx else ""
            tag_keys[(ch, snum, mon)] = det
        if not tag_keys:
            continue

        # Locate deposited CA coords for those exact (auth_asym_id, label_seq_id, label_comp_id)
        a_cols, a_rows = _parse_cif_loop(cif_lines, "_atom_site.")
        aidx = {c: i for i, c in enumerate(a_cols)}
        matched_this = set()
        for row in a_rows:
            if row[aidx["_atom_site.group_PDB"]] != "ATOM":
                continue
            if row[aidx["_atom_site.label_atom_id"]] != "CA":
                continue
            ch = row[aidx["_atom_site.auth_asym_id"]]
            snum = row[aidx["_atom_site.label_seq_id"]]
            mon = row[aidx["_atom_site.label_comp_id"]]
            key = (ch, snum, mon)
            if key in tag_keys and key not in matched_this:
                xyz = (
                    round(float(row[aidx["_atom_site.Cartn_x"]]), 3),
                    round(float(row[aidx["_atom_site.Cartn_y"]]), 3),
                    round(float(row[aidx["_atom_site.Cartn_z"]]), 3),
                )
                if (mon, xyz) in pdb_cas:
                    matched_this.add(key)
                    if "expression tag" in tag_keys[key]:
                        n_expr += 1
                    else:
                        n_clone += 1
        if matched_this:
            tagged_chains.add(tid)
            if str(r["cohort"]) == "temporal_2026":
                n_2026 += 1
    return tagged_chains, n_expr, n_clone, n_2026


def main():
    df = pd.read_csv(RES / "s5_final_analysis" / "s5_family_level_skills.csv")
    man = pd.read_csv(ROOT / "data" / "manifests" / "confirm160_with_depth.csv")
    strata = (df["cohort"].astype(str) + "__" + df["depth_bin"].astype(str)).values
    llm_cols = [
        "gpt-6.2-astra__raw_ori_only__th_skill",
        "gpt-6.2-astra__coarse_prob_bins__th_skill",
        "gpt-6.2-astra__local_vec_twist__th_skill",
        "gpt-6.2-sol__raw_ori_only__th_skill",
        "gpt-6.2-sol__coarse_prob_bins__th_skill",
        "gpt-6.2-sol__local_vec_twist__th_skill",
    ]

    print("=== 1. Stable t.sf H1 & Exploratory <0 Conjunction (N=160) ===")
    p_lt5, p_lt0 = [], []
    for c in llm_cols:
        r5 = _strat_ttest(df[c].values, strata, 5.0, "less")
        r0 = _strat_ttest(df[c].values, strata, 0.0, "less")
        p_lt5.append(r5["p_sf"]); p_lt0.append(r0["p_sf"])
        print(f"  {c:42s} {r5['mean']:+6.2f} [{r5['ci_lo']:+6.2f},{r5['ci_hi']:+6.2f}] p(<5)={r5['p_sf']:.3e} p(<0)={r0['p_sf']:.6f}")
    r_base = _strat_ttest(df["base_th_skill"].values, strata, 10.0, "greater")
    r_comp = _strat_ttest(df["comp_th_skill"].values, strata, 0.0, "greater")
    print(f"  {'GeoOrientNet-Base (> +10)':42s} {r_base['mean']:+6.2f} [{r_base['ci_lo']:+6.2f},{r_base['ci_hi']:+6.2f}] p(>10)={r_base['p_sf']:.3e}")
    print(f"  {'Matched-Evidence (> 0)':42s} {r_comp['mean']:+6.2f} [{r_comp['ci_lo']:+6.2f},{r_comp['ci_hi']:+6.2f}] p(>0)={r_comp['p_sf']:.6f}")
    print(f"  H1 conjunction max p = {max(p_lt5 + [r_base['p_sf']]):.6e} | Exploratory <0 max p = {max(p_lt0):.6f}")

    # 2. Precision-aware construct-tag audit & sensitivities (n=159, n=105)
    df159 = df[df["target_id"] != "T1299"]
    s159 = (df159["cohort"].astype(str) + "__" + df159["depth_bin"].astype(str)).values
    p159 = [_strat_ttest(df159[c].values, s159, 5.0, "less")["p_sf"] for c in llm_cols]
    print(f"\n=== 2. Post-hoc Cohort Sensitivities ===")
    print(f"  excl. T1299 (n={len(df159)}): {max(df159[c].mean() for c in llm_cols):+.2f} to {min(df159[c].mean() for c in llm_cols):+.2f} | max p(<5)={max(p159):.3e}")

    tagged, n_expr, n_clone, n_2026 = audit_retained_construct_tags(man)
    df105 = df[(df["target_id"] != "T1299") & (~df["target_id"].isin(tagged))]
    s105 = (df105["cohort"].astype(str) + "__" + df105["depth_bin"].astype(str)).values
    p105 = [_strat_ttest(df105[c].values, s105, 5.0, "less")["p_sf"] for c in llm_cols]
    rc105 = _strat_ttest(df105["comp_th_skill"].values, s105, 0.0, "greater")
    print(f"  Precision-aware tags: {len(tagged)}/156 PDB chains ({n_2026} in 2026; {n_expr} expression-tag, {n_clone} cloning-artifact residues)")
    print(f"  excl. T1299 + {len(tagged)} tagged (n={len(df105)}): {max(df105[c].mean() for c in llm_cols):+.2f} to {min(df105[c].mean() for c in llm_cols):+.2f} | max p(<5)={max(p105):.3e} | Comp {rc105['mean']:+.2f} (p={rc105['p_sf']:.4f})")

    # 2b. Pillar 2: 4-fold linear nuisance baselines (full-Z & displayed-Z-only) + paired Sol/Astra rewiring CIs
    c32 = pd.read_csv(ROOT / "data" / "manifests" / "confirm32_subset.csv")["target_id"].tolist()
    gt = pd.read_csv(RES / "confirm160_ground_truth_and_baselines.csv")
    bp = json.loads((RES / "confirm160_blind_panels.json").read_text())
    tmap = bp["targets"] if "targets" in bp else bp
    sub_gt = gt[gt["target_id"].isin(set(c32))].copy().reset_index(drop=True)
    disp_z = []
    for _, row in sub_gt.iterrows():
        d40 = {(int(c["i"]), int(c["j"])): round(float(c["z"]), 2) for c in tmap[row["target_id"]]["dca_top40"][:40]}
        disp_z.append(d40.get((int(row["i"]), int(row["j"])), d40.get((int(row["j"]), int(row["i"])), 0.0)))
    y_d = sub_gt["gt_d"].values.astype(float)
    y_far = (y_d >= 20.0).astype(int)
    groups = sub_gt["target_id"].values
    print("\n=== 2b. Pillar 2 Nuisance Baselines & Rewiring Contrasts (Confirm-32) ===")
    for label, z_vec in (("Full-Z 4-feat nuisance", sub_gt["dca_z_full"].values.astype(float)), ("Displayed-Z-only 4-feat nuisance", np.array(disp_z, dtype=float))):
        X = np.column_stack([sub_gt["sep"].values.astype(float), np.log1p(sub_gt["sep"].values.astype(float)), z_vec, np.log1p(np.maximum(0.0, sub_gt["neff"].values.astype(float)))])
        nd = np.zeros(len(sub_gt)); npf = np.zeros(len(sub_gt))
        for tr, te in GroupKFold(n_splits=4).split(X, y_far, groups):
            in_tr = tr[y_d[tr] < 20.0]
            nd[te] = np.clip(Ridge(alpha=1.0).fit(X[in_tr], y_d[in_tr]).predict(X[te]), 2.0, 20.0)
            npf[te] = LogisticRegression(C=1.0, max_iter=500).fit(X[tr], y_far[tr]).predict_proba(X[te])[:, 1]
        sub_gt["_nd"] = np.abs(nd - y_d); sub_gt["_nb"] = (npf - y_far) ** 2
        mae_n = float(sub_gt[sub_gt["gt_d"] < 20.0].groupby("target_id")["_nd"].mean().mean())
        br_n = float(sub_gt.groupby("target_id")["_nb"].mean().mean())
        print(f"  {label:34s}: MAE={mae_n:.5f} A, Far-Brier={br_n:.5f}")
    gt32_near = sub_gt[sub_gt["gt_d"] < 20.0]
    crit31 = float(student_t.ppf(0.975, len(c32) - 1))
    for model in ("gpt-6.2-astra", "gpt-6.2-sol"):
        arm_fams = {}
        for cond in ("intact", "masked_seq", "fixed_ep_score_perm", "rewired_ep_perm"):
            vals = []
            for tid in c32:
                grp = gt32_near[gt32_near["target_id"] == tid]
                p = json.loads(Path(glob.glob(str(RES / f"s4_p1b_causal/cache/{model}__{tid}__{cond}__*.json"))[0]).read_text())["parsed"]
                vals.append(float(np.mean([abs(float(p[f"{int(r['i'])}_{int(r['j'])}"]["d_cb"]) - float(r["gt_d"])) for _, r in grp.iterrows()])))
            arm_fams[cond] = np.array(vals)
        d_rw = arm_fams["rewired_ep_perm"] - arm_fams["intact"]
        dm = float(d_rw.mean()); se = float(d_rw.std(ddof=1) / math.sqrt(len(d_rw)))
        trw, prw = ttest_rel(arm_fams["rewired_ep_perm"], arm_fams["intact"])
        d_fp = arm_fams["fixed_ep_score_perm"] - arm_fams["intact"]
        _, pfp = ttest_rel(arm_fams["fixed_ep_score_perm"], arm_fams["intact"])
        print(f"  {model:14s}: intact={arm_fams['intact'].mean():.4f} A | fixed_ep_perm={d_fp.mean():+.4f} A (p={pfp:.4f}) | rewired={dm:+.4f} A 95% CI [{dm-crit31*se:+.4f}, {dm+crit31*se:+.4f}] (t={trw:.3f}, p={prw:.6f})")

    # 3. Pillar 3 unrounded copy fractions directly from raw R2 caches & R1 folded angles
    r1_fold_list = json.loads((RES / "s4_feedback_antiecho" / "fold_out_init_r1_and_solver4x.json").read_text())
    r1_fold_map = {x["target_id"]: x["folded_angles_for_echo_controls"] for x in r1_fold_list if x["job_id"].endswith("__r1")}
    ec_fracs, ac_fracs = [], []
    ec_num = ec_den = ac_num = ac_den = 0
    for tid in c32:
        f_r1 = r1_fold_map[tid]
        for arm, flist, is_ec in (("echo", ec_fracs, True), ("antiecho", ac_fracs, False)):
            rec = json.loads((RES / f"s4_feedback_antiecho/cache/{arm}__{tid}__r2.json").read_text())["parsed"]
            hits = tot = 0
            for pk, fv in f_r1.items():
                pv = rec.get(pk)
                if not pv:
                    continue
                for k in ("theta_ij_deg", "theta_ji_deg"):
                    if pv.get(k) is not None and fv.get(k) is not None:
                        tot += 1
                        if float(_cdist(float(pv[k]), float(fv[k]))) <= 0.5:
                            hits += 1
            flist.append(hits / float(tot) if tot else 0.0)
            if is_ec:
                ec_num += hits; ec_den += tot
            else:
                ac_num += hits; ac_den += tot
    ec_arr = 100.0 * np.array(ec_fracs)
    ac_arr = 100.0 * np.array(ac_fracs)
    diff = ec_arr - ac_arr
    dm = float(diff.mean()); se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
    crit = float(student_t.ppf(0.975, len(diff) - 1))
    t_cp, p_cp = ttest_rel(ec_arr, ac_arr)
    print(f"\n=== 3. Pillar 3 Raw Unrounded Copying Audit (Confirm-32) ===")
    print(f"  Equal-family: echo={ec_arr.mean():.5f}%, anti={ac_arr.mean():.5f}%")
    print(f"  Pooled: echo={ec_num}/{ec_den} ({100*ec_num/ec_den:.2f}%), anti={ac_num}/{ac_den} ({100*ac_num/ac_den:.2f}%)")
    print(f"  Paired diff: +{dm:.6f} pp (prints +{dm:.2f} pp), 95% CI [+{dm-crit*se:.2f}, +{dm+crit*se:.2f}] pp, t={t_cp:.3f}, p={p_cp:.6f}")

    # 4. Worked scoring example: 10UV_A, raw gpt-6.2-astra, pair (57,72) AND independent 10-pair family average!
    sub10 = gt[(gt["target_id"] == "10UV_A") & (gt["gt_d"] < 20.0)].copy()
    rec = json.loads(Path(glob.glob(str(RES / "s3_orientation_assay/cache/gpt-6.2-astra__10UV_A__raw_ori_only__*.json"))[0]).read_text())["parsed"]
    row57 = sub10[(sub10["i"] == 57) & (sub10["j"] == 72)].iloc[0]
    pv57 = rec["57_72"]
    pe1, pe2 = float(_cdist(row57["prior_th_ij"], row57["gt_th_ij"])), float(_cdist(row57["prior_th_ji"], row57["gt_th_ji"]))
    me1, me2 = float(_cdist(float(pv57["theta_ij_deg"]), row57["gt_th_ij"])), float(_cdist(float(pv57["theta_ji_deg"]), row57["gt_th_ji"]))
    psk = 0.5 * (pe1 + pe2) - 0.5 * (me1 + me2)
    p_errs, m_errs = [], []
    for _, r in sub10.iterrows():
        pk = f"{int(r['i'])}_{int(r['j'])}"
        p_errs.extend([float(_cdist(r["prior_th_ij"], r["gt_th_ij"])), float(_cdist(r["prior_th_ji"], r["gt_th_ji"]))])
        pv = rec.get(pk)
        m_errs.extend([float(_cdist(float(pv["theta_ij_deg"]), r["gt_th_ij"])), float(_cdist(float(pv["theta_ji_deg"]), r["gt_th_ji"]))])
    fsk_indep = float(np.mean(p_errs) - np.mean(m_errs))
    print(f"\n=== 4. Worked Scoring Example: 10UV_A, raw gpt-6.2-astra ===")
    print(f"  Pair (57,72) prior errs: {pe1:.3f} / {pe2:.3f} deg | model errs: {me1:.3f} / {me2:.3f} deg | pair skill: {psk:+.3f} deg")
    print(f"  Independent family avg across {len(sub10)} in-range pairs: {fsk_indep:+.3f} deg")

    # 5. Pillar 4: Dual-solver oracle_1.0L sensitivity (640 rows = 1,280 outcomes) + 3 sensitivity analyses
    p4_csv = RES / "s4_oracle1L_sensitivity" / "s4_oracle1L_dual_solver_confirm32.csv"
    ex_csv = RES / "s4_oracle1L_sensitivity" / "s4_oracle1L_extra_sensitivities.csv"
    if p4_csv.exists():
        p4 = pd.read_csv(p4_csv)
        ex = pd.read_csv(ex_csv) if ex_csv.exists() else pd.DataFrame()
        fg_c = "fg_top1_tm_raw" if "fg_top1_tm_raw" in p4.columns else "fg_top1_tm"
        tr_c = "tor_top1_tm_raw" if "tor_top1_tm_raw" in p4.columns else "tor_top1_tm"

        def _p4_paired(a: np.ndarray, b: np.ndarray) -> str:
            d = a - b
            m = float(d.mean())
            se = float(d.std(ddof=1) / math.sqrt(len(d)))
            crit_d = float(student_t.ppf(0.975, len(d) - 1))
            _, pv = ttest_rel(a, b)
            return f"{m:+.4f} [{m-crit_d*se:+.4f}, {m+crit_d*se:+.4f}] (p={pv:.4g})"

        total_starts = len(p4) * (8 + 4)
        print(f"\n=== 5. Pillar 4 Dual-Solver oracle_1.0L Sensitivity ({len(p4)} rows = {2*len(p4)} outcomes, {total_starts} starts) ===")
        print(f"  Failures: FG={int(p4['fg_failed_starts'].sum())}/{len(p4)*8} starts (all_fail={int(p4['fg_all_failed'].sum())}/{len(p4)}), "
              f"Tor={int(p4['tor_failed_starts'].sum())}/{len(p4)*4} starts (all_fail={int(p4['tor_all_failed'].sum())}/{len(p4)}) | "
              f"Total: {int(p4['fg_failed_starts'].sum()+p4['tor_failed_starts'].sum())}/{total_starts} failed starts, "
              f"{int(p4['fg_all_failed'].sum()+p4['tor_all_failed'].sum())}/{2*len(p4)} all-failed")
        p4_order = ["native", "noise_15deg", "noise_30deg", "noise_45deg", "noise_60deg", "noise_75deg", "noise_90deg", "base", "flat", "actual_sol"]
        for dm in ("exact", "noisy_2A"):
            sub4 = p4[p4["dist_mode"] == dm]
            pfg = sub4.pivot(index="target_id", columns="ori_mode", values=fg_c)
            ptr = sub4.pivot(index="target_id", columns="ori_mode", values=tr_c)
            print(f"  --- Distance Mode: {dm} ---")
            for om in p4_order:
                print(f"    {om:12s} | FG: {pfg[om].mean():.4f} +/- {pfg[om].sem():.4f} | Tor: {ptr[om].mean():.4f} +/- {ptr[om].sem():.4f} | FG-Tor: {(pfg[om]-ptr[om]).mean():+.4f}")
            print(f"    FG  nat-flat: {_p4_paired(pfg['native'].values, pfg['flat'].values)} | sol-flat: {_p4_paired(pfg['actual_sol'].values, pfg['flat'].values)} | sol-base: {_p4_paired(pfg['actual_sol'].values, pfg['base'].values)}")
            print(f"    Tor nat-flat: {_p4_paired(ptr['native'].values, ptr['flat'].values)} | sol-flat: {_p4_paired(ptr['actual_sol'].values, ptr['flat'].values)} | sol-base: {_p4_paired(ptr['actual_sol'].values, ptr['base'].values)}")
            fg_gain = pfg["native"].values - pfg["flat"].values
            tr_gain = ptr["native"].values - ptr["flat"].values
            print(f"    Direct solver-disagreement (FG_nat-flat minus Tor_nat-flat): {_p4_paired(fg_gain, tr_gain)}")
            fg_wins = int(np.sum(pfg["actual_sol"].values > pfg["flat"].values))
            tr_wins = int(np.sum(ptr["actual_sol"].values > ptr["flat"].values))
            print(f"    Per-target actual_sol > flat: FG {fg_wins}/32, Tor {tr_wins}/32")
            print(f"    excl 9SI4_A (n=31): FG sol-flat {_p4_paired(pfg.drop(index='9SI4_A')['actual_sol'].values, pfg.drop(index='9SI4_A')['flat'].values)} | Tor sol-flat {_p4_paired(ptr.drop(index='9SI4_A')['actual_sol'].values, ptr.drop(index='9SI4_A')['flat'].values)}")
            if len(ex) > 0:
                ex_k = ex[(ex["sensitivity"] == "keep526") & (ex["dist_mode"] == dm)].set_index("target_id")
                fg_k = pfg["actual_sol"].copy(); tr_k = ptr["actual_sol"].copy()
                for tid, rr in ex_k.iterrows():
                    fg_k.loc[tid] = rr["fg_top1_tm"]; tr_k.loc[tid] = rr["tor_top1_tm"]
                ex_m = ex[(ex["sensitivity"] == "common_mask_9SI4") & (ex["dist_mode"] == dm)].set_index("ori_mode")
                fg_cm_n = pfg["native"].copy(); fg_cm_n.loc["9SI4_A"] = ex_m.loc["native", "fg_top1_tm"]
                fg_cm_f = pfg["flat"].copy();   fg_cm_f.loc["9SI4_A"] = ex_m.loc["flat", "fg_top1_tm"]
                tr_cm_n = ptr["native"].copy(); tr_cm_n.loc["9SI4_A"] = ex_m.loc["native", "tor_top1_tm"]
                tr_cm_f = ptr["flat"].copy();   tr_cm_f.loc["9SI4_A"] = ex_m.loc["flat", "tor_top1_tm"]
                print(f"    keep526: FG {fg_k.mean():.4f} ({_p4_paired(fg_k.values, pfg['flat'].values)}) | Tor {tr_k.mean():.4f} ({_p4_paired(tr_k.values, ptr['flat'].values)})")
                print(f"    common-mask 9SI4: FG sol-flat_cm {_p4_paired(pfg['actual_sol'].values, fg_cm_f.values)} | nat_cm-flat_cm {_p4_paired(fg_cm_n.values, fg_cm_f.values)}")
                print(f"    common-mask 9SI4: Tor sol-flat_cm {_p4_paired(ptr['actual_sol'].values, tr_cm_f.values)} | nat_cm-flat_cm {_p4_paired(tr_cm_n.values, tr_cm_f.values)}")


if __name__ == "__main__":
    main()
