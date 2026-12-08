#!/usr/bin/env python3
"""Stage S4 Pillar 3 (Secondary): Anti-Echoing Closed-Loop Feedback Study on Confirm-32 (`gpt-6.2-sol`).

Strict Codex Review #12 & #13 compliance:
  - Shares exact R1 proposal (`gpt-6.2-sol` R1 from S3 `raw_ori_only`), identical SHA-256 materialized
    32-start FrameGas bank per family, and identical 32-start folding budget across ALL 6 arms:
      1. `solver_only_4x`:      R1 proposal folded on all 32 starts (zero extra LLM calls).
      2. `indep_4x`:            4 independent LLM calls (R1 + 3 fresh temp=0.4 seeds, NO feedback) x 8 starts.
      3. `seq_4round_antiecho`: 4 sequential rounds x 8 starts; R2-R4 expose ONLY aggregate non-angle
                                scalar diagnostics (`total_energy, ca_clash_count, rama_allowed_frac,
                                top2_start_tm_agreement`) — ZERO folded angles, coordinates, or pairwise residuals!
      4. `sham_4round`:         Identical 4-round aggregate-only format with a different target's scalar diagnostics!
      5. `copy_and_refold`:     Deterministic zero-LLM control: R2-R4 verbatim copy prior-round solver-folded angles!
      6. `echo_replay_control`: Positive echo control: R2 exposes R1 solver-folded angles (replicating the Dev-pilot
                                `0.0 deg` echoing trap!) to measure exact_copy_fraction side-by-side!
  - Commits lowest-energy native-blind structure per arm, reports paired `top1_TM` vs BOTH `solver_only_4x`
    and `copy_and_refold`, plus `exact_copy_fraction` (`|pred_R2 - folded_R1| < 0.5 deg`)!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import sys
ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
sys.path.insert(0, str(ROOT / "scripts"))
from run_confirm160_s3_orientation_assay import build_prompt, parse_and_convert

RES_DIR = ROOT / "results" / "confirm160"
PANELS_PATH = RES_DIR / "confirm160_blind_panels.json"
PRIOR_PATH = RES_DIR / "frozen_preconfirm_prior.json"
PREREG_PATH = RES_DIR / "confirm160_preregistration_lock.json"
S3_CACHE = RES_DIR / "s3_orientation_assay" / "cache"
C32_PATH = ROOT / "data" / "manifests" / "confirm32_subset.csv"
OUT_DIR = RES_DIR / "s4_feedback_antiecho"
CACHE_DIR = OUT_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

REMOTE_HOST = "user@gpu-host"
SSH_CTL = "/tmp/a800_ctl"
REMOTE_ROOT = "."
REMOTE_PY = "python3"


def _call_sol(messages: List[dict], temp: float = 0.0, seed: int = 42, max_tokens: int = 4000) -> Tuple[str, int]:
    payload = json.dumps({
        "model": "gpt-6.2-sol", "messages": messages, "temperature": temp, "max_tokens": max_tokens, "seed": seed,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{os.environ['OPENAI_BASE_URL'].rstrip('/')}/chat/completions", data=payload,
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            return obj["choices"][0]["message"]["content"] or "", int(obj.get("usage", {}).get("total_tokens", 0))
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3.0 * (attempt + 1))
    return "", 0


def _remote_fold_batch(jobs: List[dict], tag: str, prereg_sha256: str) -> Dict[str, dict]:
    in_local = OUT_DIR / f"fold_in_{tag}.json"
    out_local = OUT_DIR / f"fold_out_{tag}.json"
    if out_local.exists():
        data = json.loads(out_local.read_text())
        if len(data) == len(jobs):
            return {r["job_id"]: r for r in data}
    in_local.write_text(json.dumps(jobs))
    in_rem = f"{REMOTE_ROOT}/results/confirm160/s4_feedback_antiecho/fold_in_{tag}.json"
    out_rem = f"{REMOTE_ROOT}/results/confirm160/s4_feedback_antiecho/fold_out_{tag}.json"
    subprocess.run(
        ["ssh", "-S", SSH_CTL, "-o", "BatchMode=yes", REMOTE_HOST,
         f"mkdir -p {REMOTE_ROOT}/results/confirm160/s4_feedback_antiecho"],
        check=True,
    )
    subprocess.run(["scp", "-o", f"ControlPath={SSH_CTL}", "-o", "BatchMode=yes", str(in_local), f"{REMOTE_HOST}:{in_rem}"], check=True)
    subprocess.run(
        ["ssh", "-S", SSH_CTL, "-o", "BatchMode=yes", REMOTE_HOST,
         f"cd {REMOTE_ROOT} && OMP_NUM_THREADS=1 PYTHONPATH=src {REMOTE_PY} -u scripts/a800_s4_feedback_fold_step.py --confirm-prereg-sha256 {prereg_sha256} --in-json {in_rem} --out-json {out_rem}"],
        check=True,
    )
    subprocess.run(["scp", "-o", f"ControlPath={SSH_CTL}", "-o", "BatchMode=yes", f"{REMOTE_HOST}:{out_rem}", str(out_local)], check=True)
    data = json.loads(out_local.read_text())
    return {r["job_id"]: r for r in data}


def _circ_err(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _exact_copy_frac(pred: Dict[str, dict], folded: Dict[str, dict], tol_deg: float = 0.5) -> float:
    hits, tot = 0, 0
    for k, f in folded.items():
        if k in pred:
            for ch in ("theta_ij_deg", "theta_ji_deg"):
                tot += 1
                if _circ_err(float(pred[k][ch]), float(f[ch])) <= tol_deg:
                    hits += 1
    return (hits / float(tot)) if tot > 0 else float("nan")


def _query_cached(cache_key: str, msgs: List[dict], req_pairs: List[Tuple[int, int]], prior_tbl: dict, temp: float, seed: int) -> Dict[str, dict]:
    cf = CACHE_DIR / f"{cache_key}.json"
    if cf.exists():
        return json.loads(cf.read_text())["parsed"]
    txt, toks = _call_sol(msgs, temp=temp, seed=seed)
    parsed = parse_and_convert(txt, "raw_ori_only", req_pairs, prior_tbl)
    out = {f"{i}_{j}": v for (i, j), v in parsed.items()}
    cf.write_text(json.dumps({"parsed": out, "tokens": toks}))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-prereg-sha256", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "src"))
    from llmfold.trifold.prereg_lock import verify_preregistration_lock
    verify_preregistration_lock(args.confirm_prereg_sha256, verify_remote_a800=True)

    panels = json.loads(PANELS_PATH.read_text())
    prior_tbl = json.loads(PRIOR_PATH.read_text())["prior_by_sep_bin"]
    tids = pd.read_csv(C32_PATH)["target_id"].tolist()

    # Load exact shared R1 proposals from S3 `gpt-6.2-sol__<tid>__raw_ori_only` cache!
    r1_preds: Dict[str, Dict[str, dict]] = {}
    for tid in tids:
        matches = list(S3_CACHE.glob(f"gpt-6.2-sol__{tid}__raw_ori_only__*.json"))
        assert matches, f"Run S3 first! Missing S3 R1 cache for {tid}"
        r1_preds[tid] = json.loads(matches[0].read_text())["parsed"]

    # Step 1: Fold shared R1 (starts 0..8) AND solver_only_4x (all 32 starts 0..32) in ONE GPU batch!
    jobs_init = []
    for tid in tids:
        req = [[int(p["i"]), int(p["j"])] for p in panels[tid]["pairs_12"]]
        jobs_init.append({"job_id": f"{tid}__r1", "target_id": tid, "start_offset": 0, "n_starts": 8, "req_pairs": req, "pairs_pred": r1_preds[tid]})
        jobs_init.append({"job_id": f"{tid}__solver_only_4x", "target_id": tid, "start_offset": 0, "n_starts": 32, "req_pairs": req, "pairs_pred": r1_preds[tid]})
    res_init = _remote_fold_batch(jobs_init, "init_r1_and_solver4x", args.confirm_prereg_sha256)

    # Track per-arm round histories: arm -> tid -> list of (fold_res, pred_dict)
    arms = {a: {tid: [(res_init[f"{tid}__r1"], r1_preds[tid])] for tid in tids} for a in ("indep_4x", "seq_4round_antiecho", "sham_4round", "copy_and_refold")}
    echo_r2_copy_fracs = {}
    antiecho_r2_copy_fracs = {}

    # Cyclic sham partner map (deterministic shift by 1 across Confirm-32)
    sham_partner = {tids[k]: tids[(k + 1) % len(tids)] for k in range(len(tids))}

    # Rounds 2, 3, 4
    for rd in (2, 3, 4):
        s0 = (rd - 1) * 8
        llm_tasks = []
        for tid in tids:
            item = panels[tid]
            sys_p, usr_p = build_prompt(item, "raw_ori_only")
            req = [(int(p["i"]), int(p["j"])) for p in item["pairs_12"]]

            # (a) indep_4x: fresh independent draw (temp=0.4, distinct seed, NO feedback)
            llm_tasks.append(("indep_4x", tid, f"indep__{tid}__r{rd}", [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], req, 0.4, 100 * rd + 42))

            # (b) seq_4round_antiecho: ONLY aggregate non-angle scalar diagnostics! ZERO folded angles/coords/residuals!
            prev_f, prev_p = arms["seq_4round_antiecho"][tid][-1]
            agg = prev_f["aggregate_diagnostics"]
            fb_msg = (
                f"Round {rd-1} 3D folding summary (aggregate whole-structure diagnostics only):\n"
                f"- Best solver energy = {agg['total_energy']}\n"
                f"- Backbone CA steric clash count = {agg['ca_clash_count']}\n"
                f"- Ramachandran allowed fraction = {agg['rama_allowed_frac']}\n"
                f"- Top-2 multistart structural agreement (TM) = {agg['top2_start_tm_agreement']}\n\n"
                f"Revise your 3D inter-residue orientation predictions for ALL 12 requested pairs to improve global structural consistency. Return ONLY valid JSON."
            )
            msgs_seq = [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
                {"role": "assistant", "content": json.dumps({"pairs": [{"i": int(k.split("_")[0]), "j": int(k.split("_")[1]), **v} for k, v in prev_p.items()]})},
                {"role": "user", "content": fb_msg},
            ]
            llm_tasks.append(("seq_4round_antiecho", tid, f"antiecho__{tid}__r{rd}", msgs_seq, req, 0.0, 200 * rd + 42))

            # (c) sham_4round: identical aggregate format using another target's diagnostics!
            prev_sf, prev_sp = arms["sham_4round"][tid][-1]
            p_agg = arms["sham_4round"][sham_partner[tid]][-1][0]["aggregate_diagnostics"]
            sham_msg = (
                f"Round {rd-1} 3D folding summary (aggregate whole-structure diagnostics only):\n"
                f"- Best solver energy = {p_agg['total_energy']}\n"
                f"- Backbone CA steric clash count = {p_agg['ca_clash_count']}\n"
                f"- Ramachandran allowed fraction = {p_agg['rama_allowed_frac']}\n"
                f"- Top-2 multistart structural agreement (TM) = {p_agg['top2_start_tm_agreement']}\n\n"
                f"Revise your 3D inter-residue orientation predictions for ALL 12 requested pairs to improve global structural consistency. Return ONLY valid JSON."
            )
            msgs_sham = [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
                {"role": "assistant", "content": json.dumps({"pairs": [{"i": int(k.split("_")[0]), "j": int(k.split("_")[1]), **v} for k, v in prev_sp.items()]})},
                {"role": "user", "content": sham_msg},
            ]
            llm_tasks.append(("sham_4round", tid, f"sham__{tid}__r{rd}", msgs_sham, req, 0.0, 300 * rd + 42))

            # (d) Positive Echo Replay Control (Round 2 ONLY): explicitly expose R1 solver-folded angles!
            if rd == 2:
                f_ang = res_init[f"{tid}__r1"]["folded_angles_for_echo_controls"]
                echo_lines = "\n".join(
                    f"  ({k.replace('_', ',')}): folded_omega={v['omega_deg']}, folded_theta_ij={v['theta_ij_deg']}, folded_theta_ji={v['theta_ji_deg']}, folded_phi_ij={v['phi_ij_deg']}, folded_phi_ji={v['phi_ji_deg']}"
                    for k, v in f_ang.items()
                )
                echo_msg = (
                    f"Round 1 folded 3D model achieved these realized inter-residue angles on the 12 pairs:\n{echo_lines}\n\n"
                    f"Provide updated Round 2 orientation predictions for ALL 12 requested pairs in JSON."
                )
                msgs_echo = [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": usr_p},
                    {"role": "assistant", "content": json.dumps({"pairs": [{"i": int(k.split("_")[0]), "j": int(k.split("_")[1]), **v} for k, v in r1_preds[tid].items()]})},
                    {"role": "user", "content": echo_msg},
                ]
                llm_tasks.append(("echo_replay", tid, f"echo__{tid}__r2", msgs_echo, req, 0.0, 442))

        preds_round: Dict[Tuple[str, str], Dict[str, dict]] = {}
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_query_cached, ck, msgs, req, prior_tbl, tmp, sd): (arm, tid) for (arm, tid, ck, msgs, req, tmp, sd) in llm_tasks}
            for fut in as_completed(futs):
                arm, tid = futs[fut]
                preds_round[(arm, tid)] = fut.result()

        # Fold all round-rd arms + deterministic copy_and_refold in ONE GPU batch!
        fold_jobs = []
        folded_proposals: Dict[Tuple[str, str], Dict[str, dict]] = {}
        for tid in tids:
            req = [[int(p["i"]), int(p["j"])] for p in panels[tid]["pairs_12"]]
            for arm in ("indep_4x", "seq_4round_antiecho", "sham_4round"):
                raw_pr = preds_round[(arm, tid)]
                used_fb = (len(raw_pr) == 0)
                pr = raw_pr if not used_fb else r1_preds[tid]
                folded_proposals[(arm, tid)] = pr
                fold_jobs.append({
                    "job_id": f"{tid}__{arm}__r{rd}", "target_id": tid, "start_offset": s0, "n_starts": 8,
                    "req_pairs": req, "pairs_pred": pr, "used_r1_fallback": used_fb,
                })
            # Deterministic copy_and_refold: verbatim copy prior-round solver-folded angles!
            prev_copy_f = arms["copy_and_refold"][tid][-1][0]["folded_angles_for_echo_controls"]
            used_cfb = (len(prev_copy_f) == 0)
            copy_pr = prev_copy_f if not used_cfb else r1_preds[tid]
            folded_proposals[("copy_and_refold", tid)] = copy_pr
            fold_jobs.append({
                "job_id": f"{tid}__copy_and_refold__r{rd}", "target_id": tid, "start_offset": s0, "n_starts": 8,
                "req_pairs": req, "pairs_pred": copy_pr, "used_r1_fallback": used_cfb,
            })

            if rd == 2:
                f_r1 = res_init[f"{tid}__r1"]["folded_angles_for_echo_controls"]
                echo_r2_copy_fracs[tid] = _exact_copy_frac(preds_round[("echo_replay", tid)], f_r1)
                antiecho_r2_copy_fracs[tid] = _exact_copy_frac(preds_round[("seq_4round_antiecho", tid)], f_r1)

        f_res = _remote_fold_batch(fold_jobs, f"round_{rd}", args.confirm_prereg_sha256)
        for tid in tids:
            for arm in ("indep_4x", "seq_4round_antiecho", "sham_4round", "copy_and_refold"):
                # Retain the proposal actually folded (including R1 fallback if triggered)!
                arms[arm][tid].append((f_res[f"{tid}__{arm}__r{rd}"], folded_proposals[(arm, tid)]))
        print(f"=== Completed Pillar 3 Round {rd}/4 across 32 families ===", flush=True)

    # Summarize energy-selected top-1 TM across all arms
    rows = []
    for tid in tids:
        row = {
            "target_id": tid,
            "solver_only_4x_tm": res_init[f"{tid}__solver_only_4x"]["eval_top1_tm"],
            "echo_replay_r2_exact_copy_frac": round(echo_r2_copy_fracs[tid], 4),
            "antiecho_r2_exact_copy_frac": round(antiecho_r2_copy_fracs[tid], 4),
        }
        for arm in ("indep_4x", "seq_4round_antiecho", "sham_4round", "copy_and_refold"):
            best_f, _ = min(arms[arm][tid], key=lambda pair: pair[0]["best_energy"])
            row[f"{arm}_tm"] = best_f["eval_top1_tm"]
            row[f"{arm}_best_th_mae"] = best_f["eval_theta_mae_deg"]
            row[f"{arm}_r1_fallbacks"] = sum(1 for (fr, _) in arms[arm][tid][1:] if fr.get("used_r1_fallback"))
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "s4_feedback_antiecho_confirm32.csv", index=False)
    print("\n=== PILLAR 3 SUMMARY (Anti-Echoing Feedback on Confirm-32) ===")
    print(df.mean(numeric_only=True).round(4))


if __name__ == "__main__":
    main()
