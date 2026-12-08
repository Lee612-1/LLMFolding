#!/usr/bin/env python3
"""Lightweight A800 supplementary sensitivity script for Pillar 4 (Codex Round 2/3 requirements).

Runs ONLY the incremental rows not already identical to the locked main sweep (`s4_oracle1L_dual_solver_confirm32.csv`):
  1. `actual_sol_keep526` on the 4 re-queried targets (`8B8F_A`, `9L5M_A`, `9FGP_A`, `8JC6_A`) x 2 dist modes (8 runs),
     preserving all 526 originally valid chunk-20 predictions and filling only the 140 missing edges.
  2. Common orientation-availability mask (`obs_ori=False` on the 20 missing `9SI4_A` Sol edges) on `9SI4_A`
     for `native`, `base`, and `flat` x 2 dist modes (6 runs; all other 31 targets already have 100% mask overlap!).
Total: 14 dual-solver runs (~5 min on A800). Does NOT modify any locked v6 script.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from llmfold.eval.metrics import evaluate_prediction
from llmfold.trifold.frame_gas_dense import build_frame_gas_init_bank, solve_frame_gas_dense_gpu
from llmfold.trifold.torsion_lbfgs_solver import solve_torsion_lbfgs_dense_gpu
import sys

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
sys.path.insert(0, str(ROOT / "scripts"))
from a800_confirm32_s4_oracle1L_sensitivity import _build_arm_probs

FEAT_DIR = ROOT / "data" / "confirm160" / "features"
BASE_DIR = ROOT / "data" / "confirm160" / "base_preds"
OUT_DIR = ROOT / "results" / "confirm160" / "s4_oracle1L_sensitivity"


def main():
    edge_catalog = json.loads((OUT_DIR / "confirm32_oracle1L_edges.json").read_text())
    keep526_raw = json.loads((OUT_DIR / "confirm32_sol_oracle1L_preds_keep526.json").read_text())
    sol_rep_raw = json.loads((OUT_DIR / "confirm32_sol_oracle1L_preds.json").read_text())
    retry4 = ["8B8F_A", "9L5M_A", "9FGP_A", "8JC6_A"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_starts = 8

    rows = []
    t0 = time.time()

    def _run_one(tid: str, dist_mode: str, ori_mode: str, tag: str, sol_map_t=None, mask_9si4_missing: bool = False):
        with np.load(FEAT_DIR / f"{tid}.npz") as d:
            L = int(d["L"]); seq = str(d["seq"]); gt_bb = d["bb"].astype(np.float32)
            gt_d = d["dist"]; gt_om = d["omega"]; gt_th = d["theta"]; gt_ph = d["phi"]
        with np.load(BASE_DIR / f"{tid}.npz") as bp:
            base_probs = {k: bp[k].astype(np.float32) for k in ("p_dist", "p_omega", "p_theta", "p_phi", "p_sse")}
        edges = [(i - 1, j - 1) for i, j in edge_catalog[tid]]
        ss_chars = ["C" if c == 0 else ("H" if c == 1 else "E") for c in np.argmax(base_probs["p_sse"], axis=-1)]
        init_bank = build_frame_gas_init_bank(
            p_dist=base_probs["p_dist"], ss_chars=ss_chars, n_starts=n_starts,
            seed=int(hashlib.sha256(f"fg_bank|{tid}".encode()).hexdigest()[:8], 16),
            use_mds=True,
        )
        probs = _build_arm_probs(
            L, edges, gt_d, gt_om, gt_th, gt_ph, base_probs,
            dist_mode=dist_mode, ori_mode=ori_mode, tid=tid, sol_edge_map=sol_map_t,
        )
        if mask_9si4_missing:
            smap = {tuple(map(int, k.split("_"))): v for k, v in sol_rep_raw[tid].items()}
            for i, j in edges:
                u = smap.get((i + 1, j + 1))
                if not (isinstance(u, dict) and u.get("source") == "sol" and not u.get("prior_fallback", False)):
                    probs["obs_ori_mask"][i, j] = False
                    probs["obs_ori_mask"][j, i] = False

        fg = solve_frame_gas_dense_gpu(
            pred_probs=probs, seq=seq, ss_chars=ss_chars, n_starts=n_starts,
            seed=42, device=dev, use_mds=True, init_bank=init_bank,
        )
        fg_tm = 0.0 if fg["all_failed"] else float(evaluate_prediction(fg["best_bb"], gt_bb, seq)["tm_score"])
        tor = solve_torsion_lbfgs_dense_gpu(
            probs=probs, seq=seq, ss_chars=ss_chars, n_starts=4, max_evals=600,
            seed=int(hashlib.sha256(f"tor_s|{tid}".encode()).hexdigest()[:8], 16), device=dev,
        )
        tor_tm = 0.0 if tor["all_failed"] else float(evaluate_prediction(tor["best_bb"], gt_bb, seq)["tm_score"])
        rows.append({
            "sensitivity": tag, "target_id": tid, "dist_mode": dist_mode, "ori_mode": ori_mode,
            "fg_top1_tm": fg_tm, "fg_failed_starts": int(fg["failed_starts"]), "fg_all_failed": bool(fg["all_failed"]),
            "tor_top1_tm": tor_tm, "tor_failed_starts": int(tor["failed_starts"]), "tor_all_failed": bool(tor["all_failed"]),
        })
        print(f"  [{tag}] {tid} {dist_mode} {ori_mode}: FG={fg_tm:.4f} Tor={tor_tm:.4f} ({time.time()-t0:.1f}s)", flush=True)

    for tid in retry4:
        smap = {tuple(map(int, k.split("_"))): v for k, v in keep526_raw[tid].items()}
        for dm in ("exact", "noisy_2A"):
            _run_one(tid, dm, "actual_sol", "keep526", sol_map_t=smap, mask_9si4_missing=False)

    for dm in ("exact", "noisy_2A"):
        for om in ("native", "base", "flat"):
            _run_one("9SI4_A", dm, om, "common_mask_9SI4", sol_map_t=None, mask_9si4_missing=True)

    out_p = OUT_DIR / "s4_oracle1L_extra_sensitivities.csv"
    pd.DataFrame(rows).to_csv(out_p, index=False)
    print(f"Saved {len(rows)} rows to {out_p}!")


if __name__ == "__main__":
    main()
