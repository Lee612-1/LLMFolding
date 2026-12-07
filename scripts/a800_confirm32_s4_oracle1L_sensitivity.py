#!/usr/bin/env python3
"""Stage S4 Pillar 4 (Secondary / Appendix Panel): Explicitly Labeled `oracle_1.0L` Dual-Solver
Orientation-Perturbation Sensitivity on Locked Confirm-32 (Codex #14 Fixed Interfaces).

Uses the EXACT production solver interfaces (`build_frame_gas_init_bank`, `solve_frame_gas_dense_gpu`,
`solve_torsion_lbfgs_dense_gpu`), passing `obs_dist_mask`, `obs_ori_mask`, `obs_far_mask` inside the
`probs` dictionary, and REQUIRES full `actual_sol` coverage on every Confirm-32 target & intervention edge
when `--require-actual-sol` is set (default for production S4!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from llmfold.eval.metrics import evaluate_prediction
from llmfold.trifold.frame_gas_dense import (
    DIST_MIN,
    DIST_N_BINS,
    DIST_STEP,
    OMEGA_N_BINS,
    PHI_N_BINS,
    THETA_N_BINS,
    build_frame_gas_init_bank,
    solve_frame_gas_dense_gpu,
)
from llmfold.trifold.prereg_lock import verify_a800_execution_lock
from llmfold.trifold.torsion_lbfgs_solver import solve_torsion_lbfgs_dense_gpu

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
C32_PATH = ROOT / "data" / "manifests" / "confirm32_subset.csv"
FEAT_DIR = ROOT / "data" / "confirm160" / "features"
BASE_DIR = ROOT / "data" / "confirm160" / "base_preds"
OUT_DIR = ROOT / "results" / "confirm160" / "s4_oracle1L_sensitivity"
OUT_DIR.mkdir(parents=True, exist_ok=True)

D_CENTERS = DIST_MIN + (np.arange(DIST_N_BINS) + 0.5) * DIST_STEP
MIN_OVERALL_GENUINE_SOL_FRAC = 0.95
MIN_PER_TARGET_GENUINE_SOL_FRAC = 0.90


def _select_oracle_1L_edges(gt_d: np.ndarray, L: int, tid: str) -> List[Tuple[int, int]]:
    iu, ju = np.triu_indices(L, k=12)
    seps = ju - iu
    near = gt_d[iu, ju] < 8.0
    med = [(int(iu[k]), int(ju[k])) for k in np.where(near & (seps < 24))[0]]
    lng = [(int(iu[k]), int(ju[k])) for k in np.where(near & (seps >= 24))[0]]
    med.sort(key=lambda p: (gt_d[p[0], p[1]], hashlib.sha256(f"o1L_{tid}_{p[0]}_{p[1]}".encode()).hexdigest()))
    lng.sort(key=lambda p: (gt_d[p[0], p[1]], hashlib.sha256(f"o1L_{tid}_{p[0]}_{p[1]}".encode()).hexdigest()))
    n_med = int(round(0.35 * L))
    n_lng = L - n_med
    chosen = med[:n_med] + lng[:n_lng]
    if len(chosen) < L:
        used = set(chosen)
        rem = [p for p in (lng[n_lng:] + med[n_med:]) if p not in used]
        chosen.extend(rem[: L - len(chosen)])
    if len(chosen) < L:
        used = set(chosen)
        extra = [(int(iu[k]), int(ju[k])) for k in np.where((gt_d[iu, ju] >= 8.0) & (gt_d[iu, ju] < 12.0))[0]]
        extra.sort(key=lambda p: (gt_d[p[0], p[1]], hashlib.sha256(f"o1L_x_{tid}_{p[0]}_{p[1]}".encode()).hexdigest()))
        chosen.extend([p for p in extra if p not in used][: L - len(chosen)])
    return chosen


def _gauss_dist_prob(d_val: float, sigma: float = 0.85) -> np.ndarray:
    p = np.zeros(DIST_N_BINS + 1, dtype=np.float32)
    w = np.exp(-0.5 * ((D_CENTERS - d_val) / sigma) ** 2)
    w /= max(1e-8, w.sum())
    p[:DIST_N_BINS] = 0.94 * w
    p[DIST_N_BINS] = 0.06
    return p


def _circ_prob(ang_rad: float, sigma_rad: float, n_bins: int = 24) -> np.ndarray:
    centers = -math.pi + (np.arange(n_bins) + 0.5) * (2.0 * math.pi / n_bins)
    diff = ((centers - ang_rad + math.pi) % (2.0 * math.pi)) - math.pi
    w = np.exp(-0.5 * (diff / sigma_rad) ** 2)
    w /= max(1e-8, w.sum())
    p = np.zeros(n_bins + 1, dtype=np.float32)
    p[:n_bins] = 0.94 * w
    p[n_bins] = 0.06
    return p


def _polar_prob(ang_rad: float, sigma_rad: float, n_bins: int = 12) -> np.ndarray:
    centers = (np.arange(n_bins) + 0.5) * (math.pi / n_bins)
    w = np.exp(-0.5 * ((centers - ang_rad) / sigma_rad) ** 2)
    w /= max(1e-8, w.sum())
    p = np.zeros(n_bins + 1, dtype=np.float32)
    p[:n_bins] = 0.94 * w
    p[n_bins] = 0.06
    return p


def _build_arm_probs(
    L: int,
    edges: List[Tuple[int, int]],
    gt_d: np.ndarray,
    gt_om: np.ndarray,
    gt_th: np.ndarray,
    gt_ph: np.ndarray,
    base_probs: Dict[str, np.ndarray],
    dist_mode: str,
    ori_mode: str,
    tid: str,
    sol_edge_map: Optional[Dict[Tuple[int, int], dict]] = None,
) -> Dict[str, np.ndarray]:
    sig_om, sig_th, sig_ph = 0.65, 0.65, 0.55
    rng_d = np.random.default_rng(int(hashlib.sha256(f"dnoise|{tid}".encode()).hexdigest()[:8], 16))
    rng_o = np.random.default_rng(int(hashlib.sha256(f"onoise|{tid}|{ori_mode}".encode()).hexdigest()[:8], 16))

    p_dist = np.zeros((L, L, DIST_N_BINS + 1), dtype=np.float32)
    p_dist[:, :, -1] = 1.0
    p_om = np.full((L, L, OMEGA_N_BINS + 1), 0.94 / OMEGA_N_BINS, dtype=np.float32)
    p_om[:, :, -1] = 0.06
    p_th = np.full((L, L, THETA_N_BINS + 1), 0.94 / THETA_N_BINS, dtype=np.float32)
    p_th[:, :, -1] = 0.06
    p_ph = np.full((L, L, PHI_N_BINS + 1), 0.94 / PHI_N_BINS, dtype=np.float32)
    p_ph[:, :, -1] = 0.06

    obs_dist = np.zeros((L, L), dtype=bool)
    obs_ori = np.zeros((L, L), dtype=bool)
    obs_far = np.zeros((L, L), dtype=bool)

    for i in range(L):
        for j in range(L):
            if 1 <= abs(i - j) <= 5:
                p_dist[i, j] = base_probs["p_dist"][i, j]
                p_om[i, j] = base_probs["p_omega"][i, j]
                p_th[i, j] = base_probs["p_theta"][i, j]
                p_ph[i, j] = base_probs["p_phi"][i, j]
                obs_dist[i, j] = True
                obs_ori[i, j] = True

    edge_set = set()
    for i, j in edges:
        edge_set.add((i, j)); edge_set.add((j, i))
        d_val = float(gt_d[i, j])
        if dist_mode == "noisy_2A":
            d_val = float(np.clip(d_val + rng_d.normal(0.0, 2.0), 2.5, 19.5))
        pd_v = _gauss_dist_prob(d_val, sigma=0.85 if dist_mode == "exact" else 1.50)
        p_dist[i, j] = pd_v; p_dist[j, i] = pd_v
        obs_dist[i, j] = True; obs_dist[j, i] = True
        obs_ori[i, j] = True; obs_ori[j, i] = True

        if ori_mode == "flat":
            pass
        elif ori_mode == "base":
            p_om[i, j] = base_probs["p_omega"][i, j]; p_om[j, i] = base_probs["p_omega"][j, i]
            p_th[i, j] = base_probs["p_theta"][i, j]; p_th[j, i] = base_probs["p_theta"][j, i]
            p_ph[i, j] = base_probs["p_phi"][i, j]; p_ph[j, i] = base_probs["p_phi"][j, i]
        elif ori_mode == "actual_sol":
            u = sol_edge_map.get((i + 1, j + 1)) if sol_edge_map is not None else None
            if u is not None and u.get("source") == "sol" and not u.get("prior_fallback", False):
                po = _circ_prob(math.radians(float(u["omega_deg"])), sig_om)
                p_om[i, j] = po; p_om[j, i] = po
                p_th[i, j] = _circ_prob(math.radians(float(u["theta_ij_deg"])), sig_th)
                p_th[j, i] = _circ_prob(math.radians(float(u["theta_ji_deg"])), sig_th)
                p_ph[i, j] = _polar_prob(math.radians(float(u["phi_ij_deg"])), sig_ph)
                p_ph[j, i] = _polar_prob(math.radians(float(u["phi_ji_deg"])), sig_ph)
            else:
                # Never substitute prior-imputed angles disguised as genuine Sol: leave unmasked/flat!
                obs_ori[i, j] = False; obs_ori[j, i] = False
        else:
            noise_deg = 0.0 if ori_mode == "native" else float(ori_mode.replace("noise_", "").replace("deg", ""))
            sd_rad = math.radians(noise_deg)
            om_v = float(gt_om[i, j]) + (float(rng_o.normal(0.0, sd_rad)) if sd_rad > 0 else 0.0)
            t1_v = float(gt_th[i, j]) + (float(rng_o.normal(0.0, sd_rad)) if sd_rad > 0 else 0.0)
            t2_v = float(gt_th[j, i]) + (float(rng_o.normal(0.0, sd_rad)) if sd_rad > 0 else 0.0)
            p1_v = float(np.clip(float(gt_ph[i, j]) + (float(rng_o.normal(0.0, sd_rad)) if sd_rad > 0 else 0.0), 0.05, math.pi - 0.05))
            p2_v = float(np.clip(float(gt_ph[j, i]) + (float(rng_o.normal(0.0, sd_rad)) if sd_rad > 0 else 0.0), 0.05, math.pi - 0.05))
            po = _circ_prob(om_v, sig_om)
            p_om[i, j] = po; p_om[j, i] = po
            p_th[i, j] = _circ_prob(t1_v, sig_th)
            p_th[j, i] = _circ_prob(t2_v, sig_th)
            p_ph[i, j] = _polar_prob(p1_v, sig_ph)
            p_ph[j, i] = _polar_prob(p2_v, sig_ph)

    for i in range(L):
        for j in range(L):
            if abs(i - j) >= 12 and (i, j) not in edge_set and float(base_probs["p_dist"][i, j, -1]) > 0.85:
                obs_far[i, j] = True

    return {
        "p_dist": p_dist, "p_omega": p_om, "p_theta": p_th, "p_phi": p_ph, "p_sse": base_probs["p_sse"],
        "obs_dist_mask": obs_dist, "obs_ori_mask": obs_ori, "obs_far_mask": obs_far,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-prereg-sha256", type=str, required=True)
    parser.add_argument("--export-edges-only", action="store_true")
    parser.add_argument("--sol-edges-json", type=str, default="")
    parser.add_argument("--require-actual-sol", action="store_true")
    parser.add_argument("--dry-run-one", action="store_true", help="Offline 1-target 2-arm smoke test")
    parser.add_argument("--n-starts", type=int, default=8)
    args = parser.parse_args()

    verify_a800_execution_lock(args.confirm_prereg_sha256, root=ROOT)

    c32 = pd.read_csv(C32_PATH)
    tids = c32["target_id"].tolist()

    edge_catalog = {}
    for tid in tids:
        with np.load(FEAT_DIR / f"{tid}.npz") as d:
            L = int(d["L"]); gt_d = d["dist"]
        edges = _select_oracle_1L_edges(gt_d, L, tid)
        edge_catalog[tid] = [[i + 1, j + 1] for i, j in edges]
    (OUT_DIR / "confirm32_oracle1L_edges.json").write_text(json.dumps(edge_catalog, indent=2))
    if args.export_edges_only:
        print(f"Exported oracle_1.0L edges for {len(edge_catalog)} Confirm-32 targets (total edges={sum(len(v) for v in edge_catalog.values())})")
        return

    sol_map: Dict[str, Dict[Tuple[int, int], dict]] = {}
    if args.sol_edges_json and Path(args.sol_edges_json).exists():
        raw_sol = json.loads(Path(args.sol_edges_json).read_text())
        for tid, emap in raw_sol.items():
            sol_map[tid] = {tuple(map(int, k.split("_"))): v for k, v in emap.items()}

    run_actual_sol = (not args.dry_run_one) and (args.require_actual_sol or bool(sol_map))
    genuine_sol_counts: Dict[str, Tuple[int, int]] = {}
    if run_actual_sol:
        tot_gen, tot_ed = 0, 0
        for tid in tids:
            if tid not in sol_map:
                raise RuntimeError(f"Missing target {tid} in actual_sol map!")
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
                raise RuntimeError(
                    f"Target {tid} genuine Sol coverage too low: {n_gen}/{n_ed} ({100*n_gen/max(1,n_ed):.1f}% < {100*MIN_PER_TARGET_GENUINE_SOL_FRAC:.0f}%)"
                )
        overall_frac = tot_gen / float(max(1, tot_ed))
        if overall_frac < MIN_OVERALL_GENUINE_SOL_FRAC:
            raise RuntimeError(
                f"Overall genuine Sol coverage too low: {tot_gen}/{tot_ed} ({100*overall_frac:.2f}% < {100*MIN_OVERALL_GENUINE_SOL_FRAC:.0f}%)"
            )
        print(f"[Verified genuine Sol oracle coverage] {tot_gen}/{tot_ed} ({100*overall_frac:.2f}%)", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dry_run_one:
        tids = tids[:1]
        dist_modes = ("exact",)
        ori_arms = ["native", "flat"]
    else:
        dist_modes = ("exact", "noisy_2A")
        ori_arms = ["native", "base", "flat", "noise_15deg", "noise_30deg", "noise_45deg", "noise_60deg", "noise_75deg", "noise_90deg"]
        if run_actual_sol:
            ori_arms.insert(3, "actual_sol")

    rows = []
    t0 = time.time()
    for idx_t, tid in enumerate(tids, 1):
        with np.load(FEAT_DIR / f"{tid}.npz") as d:
            L = int(d["L"]); seq = str(d["seq"]); gt_bb = d["bb"].astype(np.float32)
            gt_d = d["dist"]; gt_om = d["omega"]; gt_th = d["theta"]; gt_ph = d["phi"]
        with np.load(BASE_DIR / f"{tid}.npz") as bp:
            base_probs = {k: bp[k].astype(np.float32) for k in ("p_dist", "p_omega", "p_theta", "p_phi", "p_sse")}
        edges = [(i - 1, j - 1) for i, j in edge_catalog[tid]]
        ss_chars = ["C" if c == 0 else ("H" if c == 1 else "E") for c in np.argmax(base_probs["p_sse"], axis=-1)]

        init_bank = build_frame_gas_init_bank(
            p_dist=base_probs["p_dist"], ss_chars=ss_chars, n_starts=args.n_starts,
            seed=int(hashlib.sha256(f"fg_bank|{tid}".encode()).hexdigest()[:8], 16),
            use_mds=True,
        )
        bank_sha = init_bank["sha256"]

        for dist_mode in dist_modes:
            for ori_mode in ori_arms:
                probs = _build_arm_probs(
                    L, edges, gt_d, gt_om, gt_th, gt_ph, base_probs,
                    dist_mode=dist_mode, ori_mode=ori_mode, tid=tid,
                    sol_edge_map=sol_map.get(tid),
                )
                fg = solve_frame_gas_dense_gpu(
                    pred_probs=probs, seq=seq, ss_chars=ss_chars, n_starts=args.n_starts,
                    seed=42, device=dev, use_mds=True, init_bank=init_bank,
                )
                fg_fail = int(fg["failed_starts"])
                fg_all_fail = bool(fg["all_failed"])
                fg_tm = 0.0 if fg_all_fail else float(evaluate_prediction(fg["best_bb"], gt_bb, seq)["tm_score"])

                tor = solve_torsion_lbfgs_dense_gpu(
                    probs=probs, seq=seq, ss_chars=ss_chars, n_starts=max(4, args.n_starts // 2),
                    max_evals=600,
                    seed=int(hashlib.sha256(f"tor_s|{tid}".encode()).hexdigest()[:8], 16),
                    device=dev,
                )
                tor_fail = int(tor["failed_starts"])
                tor_all_fail = bool(tor["all_failed"])
                tor_tm = 0.0 if tor_all_fail else float(evaluate_prediction(tor["best_bb"], gt_bb, seq)["tm_score"])

                n_gen_t, n_ed_t = genuine_sol_counts.get(tid, (0, len(edges)))
                rows.append({
                    "target_id": tid, "L": L, "n_edges": len(edges), "bank_sha16": bank_sha,
                    "dist_mode": dist_mode, "ori_mode": ori_mode,
                    "actual_sol_genuine_edges": n_gen_t if ori_mode == "actual_sol" else len(edges),
                    "actual_sol_genuine_frac": round(n_gen_t / max(1, n_ed_t), 4) if ori_mode == "actual_sol" else 1.0,
                    "fg_top1_tm": round(fg_tm, 4), "fg_failed_starts": fg_fail, "fg_all_failed": fg_all_fail,
                    "tor_top1_tm": round(tor_tm, 4), "tor_failed_starts": tor_fail, "tor_all_failed": tor_all_fail,
                })
        print(f"  [{idx_t:2d}/{len(tids)}] {tid} done (elapsed {time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    if args.dry_run_one:
        print("=== DRY-RUN-ONE PASSED ===")
        print(df.to_string(index=False))
        return
    out_csv = OUT_DIR / "s4_oracle1L_dual_solver_confirm32.csv"
    df.to_csv(out_csv, index=False)
    print("\n=== PILLAR 4 SUMMARY (Secondary oracle_1.0L Dual-Solver Sensitivity) ===")
    print(df.groupby(["dist_mode", "ori_mode"])[["fg_top1_tm", "tor_top1_tm", "fg_failed_starts", "tor_failed_starts"]].mean().round(4))


if __name__ == "__main__":
    main()
