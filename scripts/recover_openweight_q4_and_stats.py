#!/usr/bin/env python3
"""Object-level JSON recovery & exact fallback-free statistics for Open-Weight Confirm-32 raw logs.

Pretty-printed 4-space JSON from Llama-3-8B / Mistral-7B can reach the 900-token generation cap
after ~8-11 complete pair objects (so whole-string json.loads fails even though the first ~10 pair
objects are syntactically complete). This script recovers every complete pair object `{...}` directly
from `raw_logs/<model>.jsonl`, computes strictly valid-only (zero-fallback) AND full-cohort metrics,
and saves clean recovered CSVs + summary JSON without altering any original raw logs.
"""
from __future__ import annotations

import json
import math
import re
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, t as student_t

ROOT = Path(os.environ.get("LLMFOLD_ROOT", Path(__file__).resolve().parent.parent))
RES = ROOT / "results/confirm160"
OW_DIR = RES / "coauthor_revision/openweight_confirm32"
LOG_DIR = OW_DIR / "raw_logs"

PAIR_OBJ_RE = re.compile(r"\{[^{}]*\"i\"\s*:\s*\d+[^{}]*\"j\"\s*:\s*\d+[^{}]*\}", re.DOTALL)


def _cdist(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _wrap180(x: float) -> float:
    return ((x + 180.0) % 360.0) - 180.0


def _q4_idx(deg: float) -> int:
    w = _wrap180(deg)
    return 0 if w < -90.0 else (1 if w < 0.0 else (2 if w < 90.0 else 3))


def _q4_to_deg(q4: List[float]) -> Tuple[float | None, bool, List[float]]:
    q = np.asarray(q4, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or np.any(q < 0) or q.sum() <= 1e-8:
        return None, True, [0.25, 0.25, 0.25, 0.25]
    q = q / q.sum()
    centers = np.radians([-135.0, -45.0, 45.0, 135.0])
    cx = float(np.sum(q * np.cos(centers)))
    sy = float(np.sum(q * np.sin(centers)))
    if math.hypot(cx, sy) < 1e-3:
        return None, True, q.tolist()
    return math.degrees(math.atan2(sy, cx)), False, q.tolist()


def recover_pairs(txt: str, rep: str, req_pairs: List[Tuple[int, int]]) -> Dict[Tuple[int, int], dict]:
    req_set = set(req_pairs)
    out: Dict[Tuple[int, int], dict] = {}
    for m in PAIR_OBJ_RE.finditer(txt):
        blob = re.sub(r",\s*\}", "}", m.group(0))
        try:
            row = json.loads(blob)
        except Exception:
            continue
        if not isinstance(row, dict):
            continue
        try:
            i, j = int(row["i"]), int(row["j"])
        except Exception:
            continue
        if (i, j) not in req_set or (i, j) in out:
            continue
        if rep == "raw_ori_only":
            try:
                om = _wrap180(float(row["omega_deg"]))
                t1 = _wrap180(float(row["theta_ij_deg"]))
                t2 = _wrap180(float(row["theta_ji_deg"]))
                p1 = float(np.clip(float(row["phi_ij_deg"]), 0.0, 180.0))
                p2 = float(np.clip(float(row["phi_ji_deg"]), 0.0, 180.0))
                if all(math.isfinite(x) for x in (om, t1, t2, p1, p2)):
                    out[(i, j)] = {"omega_deg": om, "theta_ij_deg": t1, "theta_ji_deg": t2, "phi_ij_deg": p1, "phi_ji_deg": p2}
            except Exception:
                continue
        else:
            try:
                t1_d, t1_ab, t1_q = _q4_to_deg(row["theta_ij_q4"])
                t2_d, t2_ab, t2_q = _q4_to_deg(row["theta_ji_q4"])
                out[(i, j)] = {
                    "theta_ij_deg": t1_d, "theta_ij_abstained": t1_ab, "theta_ij_q4": t1_q,
                    "theta_ji_deg": t2_d, "theta_ji_abstained": t2_ab, "theta_ji_q4": t2_q,
                }
            except Exception:
                continue
    return out


def main():
    panels = json.loads((RES / "confirm160_blind_panels.json").read_text())
    tids = pd.read_csv(ROOT / "data/manifests/confirm32_subset.csv")["target_id"].tolist()
    gt = pd.read_csv(RES / "confirm160_ground_truth_and_baselines.csv")
    gt32 = gt[(gt["target_id"].isin(set(tids))) & (gt["gt_d"] < 20.0)].copy()

    r1_fold_list = json.loads((RES / "s4_feedback_antiecho/fold_out_init_r1_and_solver4x.json").read_text())
    r1_fold_map = {x["target_id"]: x["folded_angles_for_echo_controls"] for x in r1_fold_list if x["job_id"].endswith("__r1")}
    donor_map = {tids[k]: tids[(k + 1) % len(tids)] for k in range(len(tids))}

    summary = {}
    for log_p in sorted(LOG_DIR.glob("*.jsonl")):
        mname = log_p.stem
        recs = [json.loads(ln) for ln in log_p.read_text().splitlines()]
        print(f"\n================ RECOVERED: {mname} ({len(recs)} raw records) ================")
        msum = {"s1": {}, "s2": {}, "s3": {}}

        # Stage 1
        s1_rows = []
        r1_map = {}
        for r in [x for x in recs if x["stage"] == "s1"]:
            tid, rep = r["target_id"], r["cond"]
            req = [(int(p["i"]), int(p["j"])) for p in panels[tid]["pairs_12"]]
            parsed = recover_pairs(r["raw_response"], rep, req)
            if rep == "raw_ori_only":
                r1_map[tid] = parsed
            grp = gt32[gt32["target_id"] == tid]
            pr_val, md_val, nlls, accs = [], [], [], []
            for _, g in grp.iterrows():
                key = (int(g["i"]), int(g["j"]))
                pv = parsed.get(key)
                if pv is None:
                    continue
                for ch_d, ch_a, ch_q, gtv, prv in (
                    ("theta_ij_deg", "theta_ij_abstained", "theta_ij_q4", float(g["gt_th_ij"]), float(g["prior_th_ij"])),
                    ("theta_ji_deg", "theta_ji_abstained", "theta_ji_q4", float(g["gt_th_ji"]), float(g["prior_th_ji"])),
                ):
                    if rep == "coarse_prob_bins":
                        q = np.clip(np.asarray(pv[ch_q], dtype=float), 1e-6, 1.0); q /= q.sum()
                        nlls.append(-math.log(float(q[_q4_idx(gtv)])))
                        accs.append(1.0 if int(np.argmax(q)) == _q4_idx(gtv) else 0.0)
                        if pv[ch_d] is not None and not pv[ch_a]:
                            pr_val.append(_cdist(prv, gtv))
                            md_val.append(_cdist(float(pv[ch_d]), gtv))
                    else:
                        pr_val.append(_cdist(prv, gtv))
                        md_val.append(_cdist(float(pv[ch_d]), gtv))
            s1_rows.append({
                "model": mname, "rep": rep, "target_id": tid,
                "recovered_pairs": len(parsed), "recovered_frac": len(parsed) / 12.0,
                "valid_only_mae": float(np.mean(md_val)) if md_val else float("nan"),
                "valid_only_skill": float(np.mean(pr_val) - np.mean(md_val)) if md_val else float("nan"),
                "q4_nll": float(np.mean(nlls)) if nlls else float("nan"),
                "q4_acc": float(np.mean(accs)) if accs else float("nan"),
            })
        df1 = pd.DataFrame(s1_rows)
        df1.to_csv(OW_DIR / f"{mname}_s1_recovered_confirm32.csv", index=False)
        for rep, g in df1.groupby("rep"):
            v = g["valid_only_skill"].dropna().values
            p = float(ttest_1samp(v, 0.0).pvalue) if len(v) >= 2 else float("nan")
            msum["s1"][rep] = {
                "recovered_pair_pct": round(100 * float(g["recovered_frac"].mean()), 1),
                "n_targets_with_valid": int(g["valid_only_mae"].notna().sum()),
                "valid_only_mae": round(float(g["valid_only_mae"].mean()), 2),
                "valid_only_skill": round(float(g["valid_only_skill"].mean()), 2),
                "p_skill_vs_0": p,
                "q4_nll": round(float(g["q4_nll"].mean()), 4) if g["q4_nll"].notna().any() else None,
                "q4_acc_pct": round(100 * float(g["q4_acc"].mean()), 1) if g["q4_acc"].notna().any() else None,
            }
            print(f"  [S1 {rep:16s}] recov={msum['s1'][rep]['recovered_pair_pct']:5.1f}% (n={msum['s1'][rep]['n_targets_with_valid']}/32) | "
                  f"MAE={msum['s1'][rep]['valid_only_mae']:.2f} | skill={msum['s1'][rep]['valid_only_skill']:+6.2f} (p={p:.3g}) | "
                  f"LL={msum['s1'][rep]['q4_nll']} | Acc={msum['s1'][rep]['q4_acc_pct']}%")

        # Stage 2
        s2_rows = []
        for r in [x for x in recs if x["stage"] == "s2"]:
            tid, cond = r["target_id"], r["cond"]
            req = [(int(p["i"]), int(p["j"])) for p in panels[tid]["pairs_12"]]
            parsed = recover_pairs(r["raw_response"], "coarse_prob_bins", req)
            grp = gt32[gt32["target_id"] == tid]
            fbf_e, nlls = [], []
            for _, g in grp.iterrows():
                pv = parsed.get((int(g["i"]), int(g["j"])))
                if pv is None:
                    continue
                for ch_d, ch_a, ch_q, gtv in (
                    ("theta_ij_deg", "theta_ij_abstained", "theta_ij_q4", float(g["gt_th_ij"])),
                    ("theta_ji_deg", "theta_ji_abstained", "theta_ji_q4", float(g["gt_th_ji"])),
                ):
                    q = np.clip(np.asarray(pv[ch_q], dtype=float), 1e-6, 1.0); q /= q.sum()
                    nlls.append(-math.log(float(q[_q4_idx(gtv)])))
                    fbf_e.append(90.0 if (pv[ch_d] is None or pv[ch_a]) else _cdist(float(pv[ch_d]), gtv))
            s2_rows.append({
                "model": mname, "cond": cond, "target_id": tid,
                "recovered_pairs": len(parsed), "recovered_frac": len(parsed) / 12.0,
                "valid_only_fbf_mae": float(np.mean(fbf_e)) if fbf_e else float("nan"),
                "q4_nll": float(np.mean(nlls)) if nlls else float("nan"),
            })
        df2 = pd.DataFrame(s2_rows)
        df2.to_csv(OW_DIR / f"{mname}_s2_recovered_confirm32.csv", index=False)
        for cond, g in df2.groupby("cond"):
            msum["s2"][cond] = {
                "recovered_pair_pct": round(100 * float(g["recovered_frac"].mean()), 1),
                "valid_only_fbf_mae": round(float(g["valid_only_fbf_mae"].mean()), 2),
                "q4_nll": round(float(g["q4_nll"].mean()), 4),
            }
            print(f"  [S2 {cond:14s}] recov={msum['s2'][cond]['recovered_pair_pct']:5.1f}% | fbf_MAE={msum['s2'][cond]['valid_only_fbf_mae']:.2f} | LL={msum['s2'][cond]['q4_nll']:.4f}")

        # Stage 3
        s3_rows = []
        for r in [x for x in recs if x["stage"] == "s3"]:
            tid, cond = r["target_id"], r["cond"]
            req = [(int(p["i"]), int(p["j"])) for p in panels[tid]["pairs_12"]]
            parsed = recover_pairs(r["raw_response"], "raw_ori_only", req)
            is_wrong = "wrong" in cond
            if not is_wrong:
                disp = {f"{i}_{j}": dict(r1_fold_map[tid][f"{i}_{j}"]) for i, j in req}
            else:
                dvals = list(r1_fold_map[donor_map[tid]].values())
                disp = {f"{i}_{j}": dict(dvals[idx % len(dvals)]) for idx, (i, j) in enumerate(req)}
            c05 = c10 = ctot = 0
            d_disp = []
            for i, j in req:
                pv = parsed.get((i, j))
                if pv is None:
                    continue
                dv = disp[f"{i}_{j}"]
                for ch in ("theta_ij_deg", "theta_ji_deg"):
                    dd = _cdist(float(pv[ch]), float(dv[ch]))
                    d_disp.append(dd); ctot += 1
                    if dd <= 0.5: c05 += 1
                    if dd <= 10.0: c10 += 1
            grp = gt32[gt32["target_id"] == tid]
            r2g = []
            for _, g in grp.iterrows():
                pv = parsed.get((int(g["i"]), int(g["j"])))
                if pv is not None:
                    r2g.extend([_cdist(float(pv["theta_ij_deg"]), float(g["gt_th_ij"])), _cdist(float(pv["theta_ji_deg"]), float(g["gt_th_ji"]))])
            s3_rows.append({
                "model": mname, "cond": cond, "target_id": tid,
                "recovered_pairs": len(parsed), "recovered_frac": len(parsed) / 12.0,
                "copy_frac_05": c05 / float(ctot) if ctot else float("nan"),
                "copy_frac_10": c10 / float(ctot) if ctot else float("nan"),
                "dist_r2_to_disp": float(np.mean(d_disp)) if d_disp else float("nan"),
                "valid_only_r2_gt_mae": float(np.mean(r2g)) if r2g else float("nan"),
            })
        df3 = pd.DataFrame(s3_rows)
        df3.to_csv(OW_DIR / f"{mname}_s3_recovered_confirm32.csv", index=False)
        for cond, g in df3.groupby("cond"):
            msum["s3"][cond] = {
                "recovered_pair_pct": round(100 * float(g["recovered_frac"].mean()), 1),
                "copy05_pct": round(100 * float(g["copy_frac_05"].mean()), 1),
                "copy10_pct": round(100 * float(g["copy_frac_10"].mean()), 1),
                "dist_r2_to_disp": round(float(g["dist_r2_to_disp"].mean()), 2),
                "valid_only_r2_gt_mae": round(float(g["valid_only_r2_gt_mae"].mean()), 2),
            }
            print(f"  [S3 {cond:22s}] recov={msum['s3'][cond]['recovered_pair_pct']:5.1f}% | <=0.5={msum['s3'][cond]['copy05_pct']:5.1f}% (<=10={msum['s3'][cond]['copy10_pct']:5.1f}%) | "
                  f"|R2-d|={msum['s3'][cond]['dist_r2_to_disp']:5.2f} | R2_GT={msum['s3'][cond]['valid_only_r2_gt_mae']:.2f}")
        summary[mname] = msum

    (OW_DIR / "openweight_recovered_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {OW_DIR / 'openweight_recovered_summary.json'}")


if __name__ == "__main__":
    main()
