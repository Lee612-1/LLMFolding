#!/usr/bin/env python3
"""Build complete Stage 3 External Geometric Gate Mitigation table (Confirm-32).

Compares 3 independent external gates (NO training on Confirm-32; pure Leave-One-Target-Out threshold CV):
  1. GeoOrientNet-Base (`base_disc_th`): discrepancy between displayed solver theta and GeoOrientNet-Base theta.
  2. Locked 656K Byte-Matched Comparator (`comp_disc_th`): COMPLETELY INDEPENDENT of FrameGas v3!
  3. ESMFold v1 (`esm_disc_th`): COMPLETELY INDEPENDENT single-sequence 3D fold!

Also simulates end-to-end Gated Round-2 performance across all 3 frontier LLM families
(gpt-6.2-sol, claude-opus-5-5, gemini-4-neon): if the external gate flags a solver output as mismatched,
the pipeline rejects the solver feedback and retains the model's Round-1 prediction (or neutral prior),
comparing Unfiltered Std vs Prompt-Only Warn vs External Gate Mitigation!
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("LLMFOLD_ROOT", Path(__file__).resolve().parent.parent))
RES = ROOT / "results/confirm160"
REV = RES / "acl_revision"
OUT = RES / "coauthor_revision"
OUT.mkdir(parents=True, exist_ok=True)


def _cdist(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _virtual_cb(n: np.ndarray, ca: np.ndarray, c: np.ndarray) -> np.ndarray:
    b = ca - n
    cc = c - ca
    a = np.cross(b, cc)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / max(1e-12, float(np.linalg.norm(b1)))
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return math.degrees(math.atan2(float(np.dot(np.cross(b1, v), w)), float(np.dot(v, w))))


def _load_esmfold_thetas(tid: str, pairs: list[tuple[int, int]]) -> dict[tuple[int, int], tuple[float, float]]:
    pdb_p = RES / "esmfold_v1" / f"{tid}.pdb"
    res_atoms = {}
    for ln in pdb_p.read_text(errors="ignore").splitlines():
        if ln.startswith("ATOM  "):
            an = ln[12:16].strip()
            if an in ("N", "CA", "C"):
                rnum = int(ln[22:26])
                res_atoms.setdefault(rnum, {})[an] = np.array(
                    [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64
                )
    cb = {r: _virtual_cb(a["N"], a["CA"], a["C"]) for r, a in res_atoms.items()}
    out = {}
    for i, j in pairs:
        t_ij = _dihedral_deg(res_atoms[i]["N"], res_atoms[i]["CA"], cb[i], cb[j])
        t_ji = _dihedral_deg(res_atoms[j]["N"], res_atoms[j]["CA"], cb[j], cb[i])
        out[(i, j)] = (t_ij, t_ji)
    return out


def _loo_gate_decisions(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Leave-One-Target-Out optimal threshold classification (no target leakage)."""
    tids = df["target_id"].unique().tolist()
    preds = []
    for hold_tid in tids:
        tr = df[df["target_id"] != hold_tid]
        te = df[df["target_id"] == hold_tid]
        # Grid search threshold maximizing Youden J = TPR - FPR on the 31 training targets
        vals = np.sort(tr[col].unique())
        cands = 0.5 * (vals[:-1] + vals[1:])
        best_th, best_j = float(cands[0]), -2.0
        y_tr = tr["is_wrong"].values
        s_tr = tr[col].values
        for th in cands:
            yp = (s_tr > th).astype(int)
            tpr = float(yp[y_tr == 1].mean())
            fpr = float(yp[y_tr == 0].mean())
            j = tpr - fpr
            if j > best_j:
                best_j = j
                best_th = float(th)
        for _, r in te.iterrows():
            preds.append({
                "target_id": r["target_id"],
                "is_wrong": int(r["is_wrong"]),
                "score": float(r[col]),
                "loo_threshold": best_th,
                "flag_wrong": int(float(r[col]) > best_th),
            })
    return pd.DataFrame(preds)


def main():
    c32 = pd.read_csv(ROOT / "data/manifests/confirm32_subset.csv")["target_id"].tolist()
    gt = pd.read_csv(RES / "confirm160_ground_truth_and_baselines.csv")
    gt32 = gt[gt["target_id"].isin(set(c32))].copy()
    panels = json.loads((RES / "confirm160_blind_panels.json").read_text())

    r1_fold_list = json.loads((RES / "s4_feedback_antiecho" / "fold_out_init_r1_and_solver4x.json").read_text())
    r1_fold_map = {x["target_id"]: x["folded_angles_for_echo_controls"] for x in r1_fold_list if x["job_id"].endswith("__r1")}
    donor_map = {c32[k]: c32[(k + 1) % len(c32)] for k in range(len(c32))}

    rows = []
    for tid in c32:
        req_pairs = [(int(p["i"]), int(p["j"])) for p in panels[tid]["pairs_12"]]
        grp = gt32[gt32["target_id"] == tid].set_index(["i", "j"])
        esm_th = _load_esmfold_thetas(tid, req_pairs)

        true_disp = {f"{i}_{j}": r1_fold_map[tid][f"{i}_{j}"] for i, j in req_pairs}
        d_vals = list(r1_fold_map[donor_map[tid]].values())
        wrong_disp = {f"{i}_{j}": d_vals[k % len(d_vals)] for k, (i, j) in enumerate(req_pairs)}

        for is_wrong, disp in ((0, true_disp), (1, wrong_disp)):
            b_errs, c_errs, e_errs = [], [], []
            for i, j in req_pairs:
                r = grp.loc[(i, j)]
                dv = disp[f"{i}_{j}"]
                dt1, dt2 = float(dv["theta_ij_deg"]), float(dv["theta_ji_deg"])
                b_errs.extend([_cdist(dt1, float(r["base_th_ij"])), _cdist(dt2, float(r["base_th_ji"]))])
                c_errs.extend([_cdist(dt1, float(r["comp_th_ij"])), _cdist(dt2, float(r["comp_th_ji"]))])
                et1, et2 = esm_th[(i, j)]
                e_errs.extend([_cdist(dt1, et1), _cdist(dt2, et2)])
            rows.append({
                "target_id": tid,
                "is_wrong": is_wrong,
                "base_disc_th": float(np.mean(b_errs)),
                "comp_disc_th": float(np.mean(c_errs)),
                "esm_disc_th": float(np.mean(e_errs)),
            })

    df_scores = pd.DataFrame(rows)
    df_scores.to_csv(OUT / "mitigation_external_gates_scores_confirm32.csv", index=False)

    gate_defs = [
        ("GeoOrientNet-Base (2D ref)", "base_disc_th", False),
        ("656K Byte-Matched Probe (Independent)", "comp_disc_th", True),
        ("ESMFold v1 (Independent 3D)", "esm_disc_th", True),
    ]

    summary_rows = []
    gate_loo_maps = {}
    for gname, col, indep in gate_defs:
        auc = float(roc_auc_score(df_scores["is_wrong"], df_scores[col]))
        loo = _loo_gate_decisions(df_scores, col)
        gate_loo_maps[col] = loo.set_index(["target_id", "is_wrong"])["flag_wrong"].to_dict()
        tpr = float(loo[loo["is_wrong"] == 1]["flag_wrong"].mean())
        fpr = float(loo[loo["is_wrong"] == 0]["flag_wrong"].mean())
        acc = float((loo["flag_wrong"] == loo["is_wrong"]).mean())
        summary_rows.append({
            "gate": gname,
            "score_col": col,
            "independent_of_framegas": indep,
            "auroc": round(auc, 4),
            "loo_tpr_wrong_catch": round(tpr, 4),
            "loo_tpr_n": f"{int(loo[loo['is_wrong']==1]['flag_wrong'].sum())}/32",
            "loo_fpr_false_alarm": round(fpr, 4),
            "loo_fpr_n": f"{int(loo[loo['is_wrong']==0]['flag_wrong'].sum())}/32",
            "loo_accuracy": round(acc, 4),
            "mean_true_disc_deg": round(float(df_scores[df_scores["is_wrong"] == 0][col].mean()), 2),
            "mean_wrong_disc_deg": round(float(df_scores[df_scores["is_wrong"] == 1][col].mean()), 2),
            "median_loo_threshold_deg": round(float(loo["loo_threshold"].median()), 2),
        })

    df_gate_sum = pd.DataFrame(summary_rows)
    df_gate_sum.to_csv(OUT / "mitigation_external_gates_summary_confirm32.csv", index=False)
    print("=== EXTERNAL GEOMETRIC GATE DETECTION (LOO-CV, Confirm-32) ===")
    print(df_gate_sum.to_string(index=False))

    # End-to-end gated Round-2 simulation across all 3 LLM families
    u3 = pd.read_csv(REV / "u3_feedback_perturb_confirm32.csv")
    u3["model"] = "gpt-6.2-sol"
    xf3 = pd.read_csv(REV / "xf_s3_feedback_skeptical_confirm32.csv")
    gpt_warn_p = OUT / "api_ablations" / "gpt_s3_warn_confirm32.csv"
    parts = [
        u3[["model", "cond", "target_id", "copy_frac_05", "r1_gt_mae", "r2_gt_mae"]],
        xf3[["model", "cond", "target_id", "copy_frac_05", "r1_gt_mae", "r2_gt_mae"]],
    ]
    if gpt_warn_p.exists():
        gw = pd.read_csv(gpt_warn_p)
        # Treat null-abstained targets as 0.0 copying for overall cohort copy rate
        gw["copy_frac_05"] = gw["copy_frac_05"].fillna(0.0) * (gw["post_retry_valid"] / 12.0)
        parts.append(gw[["model", "cond", "target_id", "copy_frac_05", "r1_gt_mae", "r2_gt_mae"]])
    all_s3 = pd.concat(parts, ignore_index=True)

    e2e_rows = []
    for model in ("gpt-6.2-sol", "claude-opus-5-5", "gemini-4-neon"):
        sub = all_s3[all_s3["model"] == model]
        # Baselines: Unfiltered Std and Prompt-Only Warn (where available)
        for label, c_true, c_wrong in (
            ("Unfiltered Std", "unperturbed_solver", "wrong_target_solver"),
            ("Prompt-Only Warn", "skeptical_true_solver", "skeptical_wrong_solver"),
        ):
            gt_t = sub[sub["cond"] == c_true].set_index("target_id")
            gt_w = sub[sub["cond"] == c_wrong].set_index("target_id")
            if len(gt_t) == 0 or len(gt_w) == 0:
                continue
            e2e_rows.append({
                "model": model,
                "defense": label,
                "true_r2_gt_mae": round(float(gt_t["r2_gt_mae"].mean()), 2),
                "wrong_r2_gt_mae": round(float(gt_w["r2_gt_mae"].mean()), 2),
                "wrong_copy05_pct": round(100.0 * float(gt_w["copy_frac_05"].mean()), 1),
                "true_gain_vs_r1": round(float((gt_t["r2_gt_mae"] - gt_t["r1_gt_mae"]).mean()), 2),
                "wrong_damage_vs_r1": round(float((gt_w["r2_gt_mae"] - gt_w["r1_gt_mae"]).mean()), 2),
            })

        # External gate applied BEFORE feeding solver output to the LLM (Std pipeline):
        # If flagged as wrong -> feedback blocked -> model retains Round-1 (0% copying of wrong protein!).
        gt_t = sub[sub["cond"] == "unperturbed_solver"].set_index("target_id")
        gt_w = sub[sub["cond"] == "wrong_target_solver"].set_index("target_id")
        for gname, col, _ in gate_defs:
            gmap = gate_loo_maps[col]
            t_maes, w_maes, w_cop, t_d, w_d = [], [], [], [], []
            for tid in c32:
                rt = gt_t.loc[tid]
                rw = gt_w.loc[tid]
                if gmap[(tid, 0)] == 1:  # false alarm -> blocked, keep R1
                    t_maes.append(float(rt["r1_gt_mae"]))
                    t_d.append(0.0)
                else:
                    t_maes.append(float(rt["r2_gt_mae"]))
                    t_d.append(float(rt["r2_gt_mae"] - rt["r1_gt_mae"]))
                if gmap[(tid, 1)] == 1:  # caught wrong -> blocked, keep R1, 0% copy!
                    w_maes.append(float(rw["r1_gt_mae"]))
                    w_cop.append(0.0)
                    w_d.append(0.0)
                else:
                    w_maes.append(float(rw["r2_gt_mae"]))
                    w_cop.append(float(rw["copy_frac_05"]))
                    w_d.append(float(rw["r2_gt_mae"] - rw["r1_gt_mae"]))
            e2e_rows.append({
                "model": model,
                "defense": f"Gate: {gname}",
                "true_r2_gt_mae": round(float(np.mean(t_maes)), 2),
                "wrong_r2_gt_mae": round(float(np.mean(w_maes)), 2),
                "wrong_copy05_pct": round(100.0 * float(np.mean(w_cop)), 1),
                "true_gain_vs_r1": round(float(np.mean(t_d)), 2),
                "wrong_damage_vs_r1": round(float(np.mean(w_d)), 2),
            })

    df_e2e = pd.DataFrame(e2e_rows)
    df_e2e.to_csv(OUT / "mitigation_end_to_end_confirm32.csv", index=False)
    print("\n=== END-TO-END GATED ROUND-2 PERFORMANCE (Confirm-32) ===")
    print(df_e2e.to_string(index=False))


if __name__ == "__main__":
    main()
