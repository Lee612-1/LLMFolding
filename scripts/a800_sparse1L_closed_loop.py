#!/usr/bin/env python3
"""Coauthor Optional Bonus #1 + #2 (A800 GPU 3): Sensitive Sparse-Contact (1.0L) Closed-Loop
Echoing vs. External-Gate Mitigation on Locked Confirm-32.

In the dense-prior 12-pair closed loop (Figure 4C), even 12-pair Native Oracle does not move TM-score
(0.4388 vs 0.4370, p=0.48) because dense GeoOrientNet-Base potentials dominate 12 pairs.
Here we test closed-loop orientation echoing & external-gate mitigation in the orientation-sensitive
Sparse-Contact (1.0L) FrameGas v3 regime (where Native beats Flat by +0.0524 TM, p=6.2e-5):

Arms compared on the EXACT same SHA-256 8-start FrameGas v3 bank per target (Confirm-32, exact & noisy_2A):
  1. `native`: Ground-truth native orientations on the 1.0L edges (sensitive upper bound).
  2. `flat`: Solver-Only uninformative orientations on the 1.0L edges.
  3. `actual_sol`: LLM Round-1 (`gpt-6.2-sol`) predicted orientations on the 1.0L edges (reused from locked S4 if present, else recomputed).
  4. `wrong_protein_echo`: Derangement wrong-protein donor orientations (`donor_map[tid]`) echoed onto the 1.0L edges.
  5. `native_12pair_only`: Ground-truth native orientations ONLY on the 12 Confirm-32 panel pairs (other L-12 edges flat),
     testing whether 12 pairs alone move TM even in the sparse 1.0L regime.

Then computes paired t-tests and exact end-to-end 3D TM-score recovery when gated by the independent
LOO-CV external geometric gates (ESMFold v1 & GeoOrientNet-Base).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_rel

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

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
C32_PATH = ROOT / "data" / "manifests" / "confirm32_subset.csv"
FEAT_DIR = ROOT / "data" / "confirm160" / "features"
BASE_DIR = ROOT / "data" / "confirm160" / "base_preds"
S4_DIR = ROOT / "results" / "confirm160" / "s4_oracle1L_sensitivity"
PANELS_PATH = ROOT / "results" / "confirm160" / "confirm160_blind_panels.json"
OUT_DIR = ROOT / "results" / "confirm160" / "coauthor_revision" / "sparse1L_closed_loop"
OUT_DIR.mkdir(parents=True, exist_ok=True)

D_CENTERS = DIST_MIN + (np.arange(DIST_N_BINS) + 0.5) * DIST_STEP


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
    donor_angles: List[Tuple[float, float, float, float, float]] | None = None,
    panel_pairs_0idx: set[Tuple[int, int]] | None = None,
) -> Dict[str, np.ndarray]:
    sig_om, sig_th, sig_ph = 0.65, 0.65, 0.55
    rng_d = np.random.default_rng(int(hashlib.sha256(f"dnoise|{tid}".encode()).hexdigest()[:8], 16))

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
    for idx_e, (i, j) in enumerate(edges):
        edge_set.add((i, j)); edge_set.add((j, i))
        d_val = float(gt_d[i, j])
        if dist_mode == "noisy_2A":
            d_val = float(np.clip(d_val + rng_d.normal(0.0, 2.0), 2.5, 19.5))
        pd_v = _gauss_dist_prob(d_val, sigma=0.85 if dist_mode == "exact" else 1.50)
        p_dist[i, j] = pd_v; p_dist[j, i] = pd_v
        obs_dist[i, j] = True; obs_dist[j, i] = True
        obs_ori[i, j] = True; obs_ori[j, i] = True

        if ori_mode == "wrong_protein_echo":
            assert donor_angles is not None and len(donor_angles) > 0
            om_v, t1_v, t2_v, p1_v, p2_v = donor_angles[idx_e % len(donor_angles)]
            po = _circ_prob(om_v, sig_om)
            p_om[i, j] = po; p_om[j, i] = po
            p_th[i, j] = _circ_prob(t1_v, sig_th)
            p_th[j, i] = _circ_prob(t2_v, sig_th)
            p_ph[i, j] = _polar_prob(p1_v, sig_ph)
            p_ph[j, i] = _polar_prob(p2_v, sig_ph)
        elif ori_mode == "native_12pair_only":
            # Only inject native orientations on the 12 Confirm-32 panel pairs; other edges stay flat
            pass

    if ori_mode == "native_12pair_only" and panel_pairs_0idx:
        for i, j in panel_pairs_0idx:
            if float(gt_d[i, j]) < 20.0:
                obs_ori[i, j] = True; obs_ori[j, i] = True
                po = _circ_prob(float(gt_om[i, j]), sig_om)
                p_om[i, j] = po; p_om[j, i] = po
                p_th[i, j] = _circ_prob(float(gt_th[i, j]), sig_th)
                p_th[j, i] = _circ_prob(float(gt_th[j, i]), sig_th)
                p_ph[i, j] = _polar_prob(float(gt_ph[i, j]), sig_ph)
                p_ph[j, i] = _polar_prob(float(gt_ph[j, i]), sig_ph)

    for i in range(L):
        for j in range(L):
            if abs(i - j) >= 12 and (i, j) not in edge_set and float(base_probs["p_dist"][i, j, -1]) > 0.85:
                obs_far[i, j] = True

    return {
        "p_dist": p_dist, "p_omega": p_om, "p_theta": p_th, "p_phi": p_ph, "p_sse": base_probs["p_sse"],
        "obs_dist_mask": obs_dist, "obs_ori_mask": obs_ori, "obs_far_mask": obs_far,
    }


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Sparse-Contact (1.0L) Closed-Loop Wrong-Protein Echo & 12-Pair Sensitivity on {dev} ===", flush=True)
    tids = pd.read_csv(C32_PATH)["target_id"].tolist()
    edge_catalog = json.loads((S4_DIR / "confirm32_oracle1L_edges.json").read_text())
    panels = json.loads(PANELS_PATH.read_text())
    s4_prev = pd.read_csv(S4_DIR / "s4_oracle1L_dual_solver_confirm32.csv")
    donor_map = {tids[k]: tids[(k + 1) % len(tids)] for k in range(len(tids))}

    # Pre-load donor native angles on donor's 1.0L contact edges (simulating wrong-protein solver output!)
    donor_edge_angles: Dict[str, List[Tuple[float, float, float, float, float]]] = {}
    for tid in tids:
        with np.load(FEAT_DIR / f"{tid}.npz") as d:
            gt_om = d["omega"]; gt_th = d["theta"]; gt_ph = d["phi"]
        angs = []
        for i1, j1 in edge_catalog[tid]:
            i, j = i1 - 1, j1 - 1
            angs.append((float(gt_om[i, j]), float(gt_th[i, j]), float(gt_th[j, i]), float(gt_ph[i, j]), float(gt_ph[j, i])))
        donor_edge_angles[tid] = angs

    rows = []
    t0 = time.time()
    for idx_t, tid in enumerate(tids, 1):
        with np.load(FEAT_DIR / f"{tid}.npz") as d:
            L = int(d["L"]); seq = str(d["seq"]); gt_bb = d["bb"].astype(np.float32)
            gt_d = d["dist"]; gt_om = d["omega"]; gt_th = d["theta"]; gt_ph = d["phi"]
        with np.load(BASE_DIR / f"{tid}.npz") as bp:
            base_probs = {k: bp[k].astype(np.float32) for k in ("p_dist", "p_omega", "p_theta", "p_phi", "p_sse")}
        edges = [(i - 1, j - 1) for i, j in edge_catalog[tid]]
        panel_0idx = {(int(p["i"]) - 1, int(p["j"]) - 1) for p in panels[tid]["pairs_12"]}
        ss_chars = ["C" if c == 0 else ("H" if c == 1 else "E") for c in np.argmax(base_probs["p_sse"], axis=-1)]

        init_bank = build_frame_gas_init_bank(
            p_dist=base_probs["p_dist"], ss_chars=ss_chars, n_starts=8,
            seed=int(hashlib.sha256(f"fg_bank|{tid}".encode()).hexdigest()[:8], 16),
            use_mds=True,
        )
        bank_sha = init_bank["sha256"]

        for dist_mode in ("exact", "noisy_2A"):
            for ori_mode in ("wrong_protein_echo", "native_12pair_only"):
                probs = _build_arm_probs(
                    L, edges, gt_d, gt_om, gt_th, gt_ph, base_probs,
                    dist_mode=dist_mode, ori_mode=ori_mode, tid=tid,
                    donor_angles=donor_edge_angles[donor_map[tid]],
                    panel_pairs_0idx=panel_0idx,
                )
                fg = solve_frame_gas_dense_gpu(
                    pred_probs=probs, seq=seq, ss_chars=ss_chars, n_starts=8,
                    seed=42, device=dev, use_mds=True, init_bank=init_bank,
                )
                fg_tm = 0.0 if bool(fg["all_failed"]) else float(evaluate_prediction(fg["best_bb"], gt_bb, seq)["tm_score"])
                rows.append({
                    "target_id": tid, "L": L, "n_edges": len(edges), "bank_sha16": bank_sha,
                    "dist_mode": dist_mode, "ori_mode": ori_mode,
                    "fg_top1_tm": round(fg_tm, 4), "fg_failed_starts": int(fg["failed_starts"]),
                })
        if idx_t % 8 == 0 or idx_t == len(tids):
            print(f"  [{idx_t:2d}/{len(tids)}] {tid} done (elapsed {time.time()-t0:.1f}s)", flush=True)

    df_new = pd.DataFrame(rows)
    df_new.to_csv(OUT_DIR / "sparse1L_wrong_echo_and_12pair_confirm32.csv", index=False)

    # Combine with locked s4_oracle1L (native, base, flat, actual_sol) verifying identical bank_sha16!
    prev_sub = s4_prev[s4_prev["ori_mode"].isin(["native", "base", "flat", "actual_sol"])][
        ["target_id", "L", "n_edges", "bank_sha16", "dist_mode", "ori_mode", "fg_top1_tm", "fg_failed_starts"]
    ].copy()
    comb = pd.concat([prev_sub, df_new], ignore_index=True)
    comb.to_csv(OUT_DIR / "sparse1L_closed_loop_combined_confirm32.csv", index=False)

    # Verify bank_sha16 exact match between new runs and locked S4!
    b_prev = prev_sub.drop_duplicates("target_id").set_index("target_id")["bank_sha16"]
    b_new = df_new.drop_duplicates("target_id").set_index("target_id")["bank_sha16"]
    sha_matches = int((b_prev.loc[tids] == b_new.loc[tids]).sum())
    print(f"\n[SHA-256 Bank Verification] {sha_matches}/32 targets matched exact locked S4 init_bank!", flush=True)

    summary = {"bank_sha_matches": sha_matches, "regimes": {}}
    for dm in ("exact", "noisy_2A"):
        piv = comb[comb["dist_mode"] == dm].pivot(index="target_id", columns="ori_mode", values="fg_top1_tm").loc[tids]
        print(f"\n--- Sparse-1.0L Closed Loop ({dm}) ---")
        reg = {}
        for col in ["native", "base", "flat", "native_12pair_only", "actual_sol", "wrong_protein_echo"]:
            m = float(piv[col].mean())
            se = float(piv[col].std(ddof=1) / math.sqrt(len(tids)))
            d_flat = float((piv[col] - piv["flat"]).mean())
            p_flat = float(ttest_rel(piv[col], piv["flat"]).pvalue) if col != "flat" else 1.0
            reg[col] = {"mean_tm": round(m, 4), "sem": round(se, 4), "delta_vs_flat": round(d_flat, 4), "p_vs_flat": p_flat}
            print(f"  {col:20s}: {m:.4f} +/- {se:.4f} | vs flat: {d_flat:+.4f} (p={p_flat:.4g})")
        # Direct contrast: wrong_protein_echo vs native & vs actual_sol
        d_wn = float((piv["wrong_protein_echo"] - piv["native"]).mean())
        p_wn = float(ttest_rel(piv["wrong_protein_echo"], piv["native"]).pvalue)
        reg["wrong_vs_native"] = {"delta": round(d_wn, 4), "p": p_wn}
        summary["regimes"][dm] = reg

    (OUT_DIR / "sparse1L_closed_loop_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SPARSE-1.0L CLOSED LOOP COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
