#!/usr/bin/env python3
"""Parallel sharded launcher for Pillar 4 (Secondary oracle_1.0L Dual-Solver Sensitivity on Confirm-32).

Does NOT modify any locked v6 script. Imports `_select_oracle_1L_edges`, `_build_arm_probs`, and exact
coverage thresholds directly from untouched locked `scripts/a800_confirm32_s4_oracle1L_sensitivity.py`,
invokes `verify_a800_execution_lock`, uses identical per-target deterministic SHA-256 seeds, checkpoints
each target to `per_target/{tid}.json`, and merges all 32 targets in exact `confirm32_subset.csv` order
into `s4_oracle1L_dual_solver_confirm32.csv` (preserving full float64 precision alongside 4-decimal fields).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from a800_confirm32_s4_oracle1L_sensitivity import (
    BASE_DIR,
    C32_PATH,
    FEAT_DIR,
    MIN_OVERALL_GENUINE_SOL_FRAC,
    MIN_PER_TARGET_GENUINE_SOL_FRAC,
    OUT_DIR,
    _build_arm_probs,
    _select_oracle_1L_edges,
)
from llmfold.trifold.prereg_lock import verify_a800_execution_lock


def _run_target(
    tid: str,
    edges_1idx: List[List[int]],
    sol_edge_map: Dict[Tuple[int, int], dict],
    n_gen_t: int,
    n_ed_t: int,
    n_starts: int,
) -> Tuple[str, List[dict], float]:
    import torch
    from llmfold.eval.metrics import evaluate_prediction
    from llmfold.trifold.frame_gas_dense import build_frame_gas_init_bank, solve_frame_gas_dense_gpu
    from llmfold.trifold.torsion_lbfgs_solver import solve_torsion_lbfgs_dense_gpu

    t0 = time.time()
    cache_dir = OUT_DIR / "per_target"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_p = cache_dir / f"{tid}.json"
    if cache_p.exists():
        rows = json.loads(cache_p.read_text())
        if len(rows) == 20:
            return tid, rows, 0.0

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(FEAT_DIR / f"{tid}.npz") as d:
        L = int(d["L"]); seq = str(d["seq"]); gt_bb = d["bb"].astype(np.float32)
        gt_d = d["dist"]; gt_om = d["omega"]; gt_th = d["theta"]; gt_ph = d["phi"]
    with np.load(BASE_DIR / f"{tid}.npz") as bp:
        base_probs = {k: bp[k].astype(np.float32) for k in ("p_dist", "p_omega", "p_theta", "p_phi", "p_sse")}

    edges = [(i - 1, j - 1) for i, j in edges_1idx]
    ss_chars = ["C" if c == 0 else ("H" if c == 1 else "E") for c in np.argmax(base_probs["p_sse"], axis=-1)]
    init_bank = build_frame_gas_init_bank(
        p_dist=base_probs["p_dist"], ss_chars=ss_chars, n_starts=n_starts,
        seed=int(hashlib.sha256(f"fg_bank|{tid}".encode()).hexdigest()[:8], 16),
        use_mds=True,
    )
    bank_sha = init_bank["sha256"]

    dist_modes = ("exact", "noisy_2A")
    ori_arms = [
        "native", "base", "flat", "actual_sol",
        "noise_15deg", "noise_30deg", "noise_45deg", "noise_60deg", "noise_75deg", "noise_90deg",
    ]
    rows = []
    for dist_mode in dist_modes:
        for ori_mode in ori_arms:
            probs = _build_arm_probs(
                L, edges, gt_d, gt_om, gt_th, gt_ph, base_probs,
                dist_mode=dist_mode, ori_mode=ori_mode, tid=tid,
                sol_edge_map=sol_edge_map,
            )
            fg = solve_frame_gas_dense_gpu(
                pred_probs=probs, seq=seq, ss_chars=ss_chars, n_starts=n_starts,
                seed=42, device=dev, use_mds=True, init_bank=init_bank,
            )
            fg_fail = int(fg["failed_starts"])
            fg_all_fail = bool(fg["all_failed"])
            fg_tm = 0.0 if fg_all_fail else float(evaluate_prediction(fg["best_bb"], gt_bb, seq)["tm_score"])

            tor = solve_torsion_lbfgs_dense_gpu(
                probs=probs, seq=seq, ss_chars=ss_chars, n_starts=max(4, n_starts // 2),
                max_evals=600,
                seed=int(hashlib.sha256(f"tor_s|{tid}".encode()).hexdigest()[:8], 16),
                device=dev,
            )
            tor_fail = int(tor["failed_starts"])
            tor_all_fail = bool(tor["all_failed"])
            tor_tm = 0.0 if tor_all_fail else float(evaluate_prediction(tor["best_bb"], gt_bb, seq)["tm_score"])

            rows.append({
                "target_id": tid, "L": L, "n_edges": len(edges), "bank_sha16": bank_sha,
                "dist_mode": dist_mode, "ori_mode": ori_mode,
                "actual_sol_genuine_edges": n_gen_t if ori_mode == "actual_sol" else len(edges),
                "actual_sol_genuine_frac": round(n_gen_t / max(1, n_ed_t), 4) if ori_mode == "actual_sol" else 1.0,
                "fg_top1_tm": round(fg_tm, 4), "fg_top1_tm_raw": fg_tm,
                "fg_failed_starts": fg_fail, "fg_all_failed": fg_all_fail,
                "tor_top1_tm": round(tor_tm, 4), "tor_top1_tm_raw": tor_tm,
                "tor_failed_starts": tor_fail, "tor_all_failed": tor_all_fail,
            })

    cache_p.write_text(json.dumps(rows, indent=2))
    return tid, rows, time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-prereg-sha256", type=str, required=True)
    parser.add_argument("--sol-edges-json", type=str, required=True)
    parser.add_argument("--n-starts", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    verify_a800_execution_lock(args.confirm_prereg_sha256, root=ROOT)

    tids = pd.read_csv(C32_PATH)["target_id"].tolist()
    edge_catalog = {}
    for tid in tids:
        with np.load(FEAT_DIR / f"{tid}.npz") as d:
            L = int(d["L"]); gt_d = d["dist"]
        edges = _select_oracle_1L_edges(gt_d, L, tid)
        edge_catalog[tid] = [[i + 1, j + 1] for i, j in edges]

    raw_sol = json.loads(Path(args.sol_edges_json).read_text())
    sol_map: Dict[str, Dict[Tuple[int, int], dict]] = {
        tid: {tuple(map(int, k.split("_"))): v for k, v in emap.items()}
        for tid, emap in raw_sol.items()
    }

    genuine_sol_counts: Dict[str, Tuple[int, int]] = {}
    tot_gen = tot_ed = 0
    for tid in tids:
        n_ed = len(edge_catalog[tid])
        n_gen = 0
        for i1, j1 in edge_catalog[tid]:
            u = sol_map[tid].get((i1, j1))
            if isinstance(u, dict) and u.get("source") == "sol" and not u.get("prior_fallback", False):
                vals = [u.get(k) for k in ("omega_deg", "theta_ij_deg", "theta_ji_deg", "phi_ij_deg", "phi_ji_deg")]
                if all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in vals):
                    n_gen += 1
        genuine_sol_counts[tid] = (n_gen, n_ed)
        tot_gen += n_gen; tot_ed += n_ed
        if n_gen / max(1, n_ed) < MIN_PER_TARGET_GENUINE_SOL_FRAC:
            raise RuntimeError(f"{tid} coverage {n_gen}/{n_ed} < {MIN_PER_TARGET_GENUINE_SOL_FRAC}")
    if tot_gen / float(max(1, tot_ed)) < MIN_OVERALL_GENUINE_SOL_FRAC:
        raise RuntimeError(f"Overall coverage {tot_gen}/{tot_ed} < {MIN_OVERALL_GENUINE_SOL_FRAC}")
    print(f"[Verified genuine Sol oracle coverage] {tot_gen}/{tot_ed} ({100*tot_gen/tot_ed:.2f}%) | workers={args.workers}", flush=True)

    t0 = time.time()
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    results_by_tid: Dict[str, List[dict]] = {}
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {
            ex.submit(
                _run_target, tid, edge_catalog[tid], sol_map[tid],
                genuine_sol_counts[tid][0], genuine_sol_counts[tid][1], args.n_starts,
            ): tid
            for tid in tids
        }
        for fut in as_completed(futs):
            tid, rows, dt = fut.result()
            results_by_tid[tid] = rows
            done_cnt += 1
            print(f"  [{done_cnt:2d}/{len(tids)}] {tid} done in {dt:.1f}s (wall {time.time()-t0:.1f}s)", flush=True)

    # Merge in exact confirm32_subset.csv order!
    all_rows = []
    for tid in tids:
        all_rows.extend(results_by_tid[tid])
    df = pd.DataFrame(all_rows)
    out_csv = OUT_DIR / "s4_oracle1L_dual_solver_confirm32.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n=== PILLAR 4 COMPLETE ({len(df)} rows = {2*len(df)} outcomes, wall {time.time()-t0:.1f}s) ===", flush=True)
    print(df.groupby(["dist_mode", "ori_mode"])[["fg_top1_tm", "tor_top1_tm", "fg_failed_starts", "tor_failed_starts"]].mean().round(4))


if __name__ == "__main__":
    main()
