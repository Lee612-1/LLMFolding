#!/usr/bin/env python3
"""U4 (A800 GPU): Closed-Loop 12-Pair Native Oracle & Base-Only Control under Study 3 Protocol.

Uses the EXACT same SHA-256 32-start FrameGas v3 bank, dense GeoOrientNet-Base potentials, and orientation
restraint kernels as `a800_s4_feedback_fold_step.py`, testing two reference arms on Confirm-32:
  1. `base_only_32starts`: zero pairs overwritten (pure dense Base potentials, 32 starts).
  2. `native_12pair_32starts`: ONLY the 12 queried pairs overwritten with exact experimental ground-truth
     angles (omega, theta_ij, theta_ji, phi_ij, phi_ji from native crystal structure), 32 starts.
Zero locked v6 files are modified; output saved to results/confirm160/attribution_suite/u4_12pair_native_oracle_confirm32.csv.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from llmfold.eval.metrics import evaluate_prediction
from llmfold.trifold.frame_gas_dense import (
    build_frame_gas_init_bank,
    compute_gt_geometry_tensors,
    solve_frame_gas_dense_gpu,
)

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
RES_DIR = ROOT / "results" / "confirm160"
OUT_DIR = RES_DIR / "attribution_suite"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FEAT_DIR = ROOT / "data" / "confirm160" / "features"
BASE_DIR = ROOT / "data" / "confirm160" / "base_preds"
PANELS_PATH = RES_DIR / "confirm160_blind_panels.json"
C32_PATH = ROOT / "data" / "manifests" / "confirm32_subset.csv"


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


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panels = json.loads(PANELS_PATH.read_text())
    tids = pd.read_csv(C32_PATH)["target_id"].tolist()
    print(f"=== U4: Closed-Loop 12-Pair Native Oracle & Base-Only Control on Confirm-32 ({dev}) ===", flush=True)
    t0 = time.time()
    rows = []

    for idx, tid in enumerate(tids, 1):
        with np.load(FEAT_DIR / f"{tid}.npz") as d:
            L = int(d["L"]); seq = str(d["seq"]); gt_bb = d["bb"].astype(np.float32)
        with np.load(BASE_DIR / f"{tid}.npz") as bp:
            base_p = {k: bp[k].astype(np.float32) for k in ("p_dist", "p_omega", "p_theta", "p_phi", "p_sse")}
        ss_chars = ["C" if c == 0 else ("H" if c == 1 else "E") for c in np.argmax(base_p["p_sse"], axis=-1)]
        bank32 = build_frame_gas_init_bank(
            p_dist=base_p["p_dist"], ss_chars=ss_chars, n_starts=32,
            seed=int(hashlib.sha256(f"p3_fb_bank32|{tid}".encode()).hexdigest()[:8], 16),
            use_mds=True,
        )
        gt_geo = compute_gt_geometry_tensors(gt_bb, seq)
        req_pairs = [(int(p["i"]), int(p["j"])) for p in panels[tid]["pairs_12"]]

        # Arm 1: Pure dense Base (0 pairs overwritten)
        fg_base = solve_frame_gas_dense_gpu(
            pred_probs={k: v.copy() for k, v in base_p.items()},
            seq=seq, ss_chars=ss_chars, n_starts=32, seed=42, device=dev, use_mds=True, init_bank=bank32,
        )
        tm_base = 0.0 if fg_base["all_failed"] else float(evaluate_prediction(fg_base["best_bb"], gt_bb, seq)["tm_score"])

        # Arm 2: Overwrite ONLY the 12 queried pairs with native experimental ground-truth orientations
        probs_nat = {k: v.copy() for k, v in base_p.items()}
        for i1, j1 in req_pairs:
            i0, j0 = i1 - 1, j1 - 1
            po = _circ_prob(float(gt_geo["omega"][i0, j0]))
            probs_nat["p_omega"][i0, j0] = po; probs_nat["p_omega"][j0, i0] = po
            probs_nat["p_theta"][i0, j0] = _circ_prob(float(gt_geo["theta"][i0, j0]))
            probs_nat["p_theta"][j0, i0] = _circ_prob(float(gt_geo["theta"][j0, i0]))
            probs_nat["p_phi"][i0, j0] = _polar_prob(float(gt_geo["phi"][i0, j0]))
            probs_nat["p_phi"][j0, i0] = _polar_prob(float(gt_geo["phi"][j0, i0]))

        fg_nat = solve_frame_gas_dense_gpu(
            pred_probs=probs_nat,
            seq=seq, ss_chars=ss_chars, n_starts=32, seed=42, device=dev, use_mds=True, init_bank=bank32,
        )
        tm_nat = 0.0 if fg_nat["all_failed"] else float(evaluate_prediction(fg_nat["best_bb"], gt_bb, seq)["tm_score"])

        rows.append({
            "target_id": tid, "L": L, "bank_sha16": bank32["sha256"],
            "base_only_32_tm": tm_base, "base_failed_starts": int(fg_base["failed_starts"]),
            "native_12pair_32_tm": tm_nat, "native_failed_starts": int(fg_nat["failed_starts"]),
        })
        if idx % 8 == 0 or idx == len(tids):
            print(f"  [{idx:2d}/32] base={np.mean([r['base_only_32_tm'] for r in rows]):.4f} | native12={np.mean([r['native_12pair_32_tm'] for r in rows]):.4f} | elapsed={time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "u4_12pair_native_oracle_confirm32.csv"
    df.to_csv(out_csv, index=False)
    print(f"[U4 DONE] base_only={df['base_only_32_tm'].mean():.4f} | native_12pair={df['native_12pair_32_tm'].mean():.4f} | saved {out_csv}", flush=True)


if __name__ == "__main__":
    main()
