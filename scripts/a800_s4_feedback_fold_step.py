#!/usr/bin/env python3
"""A800 GPU Batched Fold & Aggregate-Diagnostics Step for Pillar 3 (Anti-Echoing Feedback on Confirm-32).

Uses the EXACT production solver interfaces (`build_frame_gas_init_bank`, `solve_frame_gas_dense_gpu`)
and reuses ONE SHA-256 materialized 32-start FrameGas bank per family across ALL arms!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from llmfold.eval.metrics import evaluate_prediction
from llmfold.trifold.frame_gas_dense import (
    build_frame_gas_init_bank,
    compute_gt_geometry_tensors,
    solve_frame_gas_dense_gpu,
)
from llmfold.trifold.prereg_lock import verify_a800_execution_lock

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
FEAT_DIR = ROOT / "data" / "confirm160" / "features"
BASE_DIR = ROOT / "data" / "confirm160" / "base_preds"


def _circ_prob(ang_rad: float, sigma_rad: float = 0.70, n_bins: int = 24) -> np.ndarray:
    centers = -math.pi + (np.arange(n_bins) + 0.5) * (2.0 * math.pi / n_bins)
    diff = ((centers - ang_rad + math.pi) % (2.0 * math.pi)) - math.pi
    w = np.exp(-0.5 * (diff / sigma_rad) ** 2)
    w /= max(1e-8, w.sum())
    p = np.zeros(n_bins + 1, dtype=np.float32)
    p[:n_bins] = 0.94 * w
    p[n_bins] = 0.06
    return p


def _polar_prob(ang_rad: float, sigma_rad: float = 0.60, n_bins: int = 12) -> np.ndarray:
    centers = (np.arange(n_bins) + 0.5) * (math.pi / n_bins)
    w = np.exp(-0.5 * ((centers - ang_rad) / sigma_rad) ** 2)
    w /= max(1e-8, w.sum())
    p = np.zeros(n_bins + 1, dtype=np.float32)
    p[:n_bins] = 0.94 * w
    p[n_bins] = 0.06
    return p


def _circ_err(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-prereg-sha256", required=True)
    parser.add_argument("--in-json", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    verify_a800_execution_lock(args.confirm_prereg_sha256, root=ROOT)

    jobs = json.loads(Path(args.in_json).read_text())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_cache: Dict[str, dict] = {}
    results = []

    for job in jobs:
        tid = job["target_id"]
        if tid not in t_cache:
            with np.load(FEAT_DIR / f"{tid}.npz") as d:
                L = int(d["L"]); seq = str(d["seq"]); gt_bb = d["bb"].astype(np.float32)
                gt_d = d["dist"]; gt_th = d["theta"]
            with np.load(BASE_DIR / f"{tid}.npz") as bp:
                base_p = {k: bp[k].astype(np.float32) for k in ("p_dist", "p_omega", "p_theta", "p_phi", "p_sse")}
            ss_chars = ["C" if c == 0 else ("H" if c == 1 else "E") for c in np.argmax(base_p["p_sse"], axis=-1)]
            bank32 = build_frame_gas_init_bank(
                p_dist=base_p["p_dist"], ss_chars=ss_chars, n_starts=32,
                seed=int(hashlib.sha256(f"p3_fb_bank32|{tid}".encode()).hexdigest()[:8], 16),
                use_mds=True,
            )
            t_cache[tid] = {
                "L": L, "seq": seq, "gt_bb": gt_bb, "gt_d": gt_d, "gt_th": gt_th,
                "base_p": base_p, "ss_chars": ss_chars, "bank32": bank32, "bank_sha16": bank32["sha256"],
            }

        tc = t_cache[tid]
        L = tc["L"]; seq = tc["seq"]; base_p = tc["base_p"]; ss_chars = tc["ss_chars"]
        s0 = int(job.get("start_offset", 0))
        n_st = int(job.get("n_starts", 8))
        tr_sl = tc["bank32"]["trans_init"][s0 : s0 + n_st]
        rt_sl = tc["bank32"]["rot6d_init"][s0 : s0 + n_st]
        slice_bank = {
            "trans_init": tr_sl, "rot6d_init": rt_sl,
            "sha256": hashlib.sha256(tr_sl.tobytes() + rt_sl.tobytes()).hexdigest()[:16],
        }

        probs = {k: v.copy() for k, v in base_p.items()}
        pairs_pred = job.get("pairs_pred", {})
        for kstr, u in pairs_pred.items():
            i1, j1 = map(int, kstr.split("_"))
            i0, j0 = i1 - 1, j1 - 1
            po = _circ_prob(math.radians(float(u["omega_deg"])))
            probs["p_omega"][i0, j0] = po; probs["p_omega"][j0, i0] = po
            probs["p_theta"][i0, j0] = _circ_prob(math.radians(float(u["theta_ij_deg"])))
            probs["p_theta"][j0, i0] = _circ_prob(math.radians(float(u["theta_ji_deg"])))
            probs["p_phi"][i0, j0] = _polar_prob(math.radians(float(u["phi_ij_deg"])))
            probs["p_phi"][j0, i0] = _polar_prob(math.radians(float(u["phi_ji_deg"])))

        fg = solve_frame_gas_dense_gpu(
            pred_probs=probs, seq=seq, ss_chars=ss_chars, n_starts=n_st,
            seed=42, device=dev, use_mds=True, init_bank=slice_bank,
        )
        n_fail = int(fg["failed_starts"])
        all_fail = bool(fg["all_failed"])
        best_e = float(fg["energies"][fg["best_idx"]]) if not all_fail else 1e9

        if all_fail:
            tm_gt = 0.0; rama_ok = 0.0; clash_cnt = 999; top2_agree = 0.0; folded_angles = {}
        else:
            best_bb = fg["best_bb"]
            ev = evaluate_prediction(best_bb, tc["gt_bb"], seq)
            tm_gt = float(ev["tm_score"])
            rama_ok = float(ev.get("rama_allowed_frac", 0.0))
            ca = best_bb[:, 1]
            d_ca = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
            iu, ju = np.triu_indices(L, k=3)
            clash_cnt = int(np.sum(d_ca[iu, ju] < 3.0))
            all_bb = fg["all_bb"]; all_e = fg["energies"]; vmask = fg["valid_mask"]
            valid_idxs = np.where(vmask)[0]
            if len(valid_idxs) >= 2:
                ord_v = valid_idxs[np.argsort(all_e[valid_idxs])]
                top2_agree = float(evaluate_prediction(all_bb[ord_v[0]], all_bb[ord_v[1]], seq)["tm_score"])
            else:
                top2_agree = 1.0

            f_geo = compute_gt_geometry_tensors(best_bb, seq)
            folded_angles = {}
            for i1, j1 in job["req_pairs"]:
                i0, j0 = i1 - 1, j1 - 1
                folded_angles[f"{i1}_{j1}"] = {
                    "omega_deg": round(float(math.degrees(f_geo["omega"][i0, j0])), 1),
                    "theta_ij_deg": round(float(math.degrees(f_geo["theta"][i0, j0])), 1),
                    "theta_ji_deg": round(float(math.degrees(f_geo["theta"][j0, i0])), 1),
                    "phi_ij_deg": round(float(math.degrees(f_geo["phi"][i0, j0])), 1),
                    "phi_ji_deg": round(float(math.degrees(f_geo["phi"][j0, i0])), 1),
                }

        th_errs = []
        for i1, j1 in job["req_pairs"]:
            i0, j0 = i1 - 1, j1 - 1
            if float(tc["gt_d"][i0, j0]) < 20.0 and f"{i1}_{j1}" in pairs_pred:
                u = pairs_pred[f"{i1}_{j1}"]
                th_errs.append(_circ_err(float(u["theta_ij_deg"]), float(math.degrees(tc["gt_th"][i0, j0]))))
                th_errs.append(_circ_err(float(u["theta_ji_deg"]), float(math.degrees(tc["gt_th"][j0, i0]))))

        results.append({
            "job_id": job["job_id"], "target_id": tid,
            "bank_sha16": tc["bank_sha16"], "slice_sha16": slice_bank["sha256"],
            "used_r1_fallback": bool(job.get("used_r1_fallback", False)),
            "n_pred_pairs_folded": len(pairs_pred),
            "best_energy": round(best_e, 3), "failed_starts": n_fail, "all_failed": all_fail,
            "aggregate_diagnostics": {
                "total_energy": round(best_e, 2), "ca_clash_count": clash_cnt,
                "rama_allowed_frac": round(rama_ok, 3), "top2_start_tm_agreement": round(top2_agree, 3),
            },
            "folded_angles_for_echo_controls": folded_angles,
            "eval_top1_tm": round(tm_gt, 4),
            "eval_theta_mae_deg": round(float(np.mean(th_errs)), 2) if th_errs else float("nan"),
        })

    Path(args.out_json).write_text(json.dumps(results))
    print(f"[a800_s4_feedback_fold_step] Folded {len(results)} jobs on {dev}!", flush=True)


if __name__ == "__main__":
    main()
