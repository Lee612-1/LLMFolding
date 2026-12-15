#!/usr/bin/env python3
"""Coauthor Revision Exp 2 (Mac API — Parallel Claude CoT + Gemini High-Effort + Shuffled-Seq Stage 2):

Runs on the precommitted Confirm-32 cohort with 100% raw JSONL provenance:
  1. `gemini_high`: gemini-4-neon with reasoning_effort="high" on:
       - Stage 1: raw_ori_only (32) + coarse_prob_bins (32)
       - Stage 3: skeptical_true_solver (32) + skeptical_wrong_solver (32)
  2. `claude_cot`: claude-opus-5-5 with explicit Chain-of-Thought reasoning before JSON on:
       - Stage 1: raw_ori_only (32) + coarse_prob_bins (32)
       - Stage 3: skeptical_true_solver (32) + skeptical_wrong_solver (32)
  3. `shuffled_s2`: Stage 2 in-distribution `shuffled_seq` (exact AA composition preserved, zero 'X')
       on claude-opus-5-5 (32) and gemini-4-neon (32).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("LLMFOLD_ROOT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "v3_formal"))

from lib.sandbox import get_api_credentials
from run_confirm160_s3_orientation_assay import build_prompt, parse_and_convert
from run_acl_rev_u2_ori_counterfactuals import serialize_evidence_packet
from run_acl_rev_u3_feedback_perturb import build_displayed_angles
from run_confirm32_s4_p1b_fixed import _blind_order_perm

RES_DIR = ROOT / "results" / "confirm160"
REV_DIR = RES_DIR / "acl_revision"
OUT_DIR = RES_DIR / "coauthor_revision" / "api_ablations"
CACHE_DIR = OUT_DIR / "cache"
LOG_DIR = OUT_DIR / "raw_api_logs"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

_LOG_LOCK = threading.Lock()


def _cdist(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _q4_idx(deg: float) -> int:
    w = ((deg + 180.0) % 360.0) - 180.0
    return 0 if w < -90.0 else (1 if w < 0.0 else (2 if w < 90.0 else 3))


def _shuffle_seq_deterministic(seq: str, tid: str) -> str:
    rng = np.random.default_rng(int(hashlib.sha256(f"s2_in_dist_shuffle|{tid}".encode()).hexdigest()[:8], 16))
    chars = list(seq)
    rng.shuffle(chars)
    return "".join(chars)


def _call_logged(
    messages: List[dict],
    model: str,
    log_path: Path,
    exp_tag: str,
    tid: str,
    cond: str,
    prompt_sha: str,
    max_tokens: int = 8192,
    extra_params: dict | None = None,
) -> Tuple[str, int, dict]:
    base_url, api_key = get_api_credentials(model)
    payload_obj = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if extra_params:
        payload_obj.update(extra_params)
    data = json.dumps(payload_obj).encode("utf-8")
    last_err = None
    for attempt in range(1, 5):
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        t0 = time.time()
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=data,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "Connection": "close"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                obj = json.loads(resp.read().decode("utf-8", errors="replace"))
            txt = (obj.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            usage = obj.get("usage") or {}
            toks = int(usage.get("total_tokens", 0) or 0)
            lat = round(time.time() - t0, 3)
            meta = {"provider_request_id": obj.get("id"), "returned_model": obj.get("model"), "utc_timestamp": ts, "latency_s": lat}
            with _LOG_LOCK:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "experiment": exp_tag, "target_id": tid, "condition": cond,
                        "requested_model": model, "returned_model": meta["returned_model"],
                        "provider_request_id": meta["provider_request_id"], "utc_timestamp": ts,
                        "latency_s": lat, "attempt": attempt, "temperature": 0.0,
                        "extra_api_params": extra_params, "prompt_sha256": prompt_sha,
                        "usage": usage, "raw_response_text": txt,
                    }, ensure_ascii=False) + "\n")
            return txt, toks, meta
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            with _LOG_LOCK:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "experiment": exp_tag, "target_id": tid, "condition": cond,
                        "requested_model": model, "utc_timestamp": ts, "attempt": attempt,
                        "prompt_sha256": prompt_sha, "error": last_err,
                    }, ensure_ascii=False) + "\n")
            if attempt < 4:
                time.sleep(min(25, 4 * attempt))
    raise RuntimeError(f"API failure {exp_tag} {model} {tid} {cond}: {last_err}")


def _extract_last_json_parsed(txt: str, rep: str, req_pairs: List[Tuple[int, int]], prior_tbl: dict) -> dict:
    # For CoT responses, prefer the last ```json ... ``` fenced block if present, else fallback to parse_and_convert
    import re
    blocks = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", txt, re.IGNORECASE)
    for blk in reversed(blocks):
        p = parse_and_convert(blk, rep, req_pairs, prior_tbl)
        if len(p) > 0:
            return p
    return parse_and_convert(txt, rep, req_pairs, prior_tbl)


def _run_s1_mode(
    item: dict,
    model: str,
    mode_tag: str,
    rep: str,
    prior_tbl: dict,
    log_path: Path,
    cot: bool = False,
    extra_params: dict | None = None,
) -> dict:
    tid = item["target_id"]
    sys_p, usr_p = build_prompt(item, rep)
    if cot:
        sys_p = sys_p.replace("in valid JSON.", "using explicit step-by-step structural reasoning followed by a final JSON code block.")
        usr_p = usr_p.replace(
            "Return ONLY JSON matching:",
            "First, think step by step (briefly analyzing likely secondary structure, sequence spacing, and top DCA couplings for these 12 pairs). Then conclude with a ```json ... ``` code block matching:",
        )
    ph = hashlib.sha256((mode_tag + "\n" + sys_p + "\n---\n" + usr_p).encode("utf-8")).hexdigest()[:12]
    cf = CACHE_DIR / f"{mode_tag}__s1__{tid}__{rep}__{ph}.json"
    if cf.exists():
        return json.loads(cf.read_text())

    req_pairs = [(int(p["i"]), int(p["j"])) for p in item["pairs_12"]]
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    txt, toks, meta1 = _call_logged(msgs, model, log_path, f"{mode_tag}_s1", tid, rep, ph, max_tokens=8192 if cot else 6000, extra_params=extra_params)
    parsed = _extract_last_json_parsed(txt, rep, req_pairs, prior_tbl)
    first_valid = len(parsed)
    if first_valid < len(req_pairs):
        missing = [p for p in req_pairs if p not in parsed]
        miss_str = ", ".join(f"({i},{j})" for i, j in missing)
        txt2, toks2, _ = _call_logged(
            msgs + [{"role": "assistant", "content": txt}, {"role": "user", "content": f"Return ONLY valid JSON for the missing pairs: {miss_str}."}],
            model, log_path, f"{mode_tag}_s1", tid, f"{rep}__retry", ph, max_tokens=3000, extra_params=extra_params,
        )
        toks += toks2
        parsed.update(_extract_last_json_parsed(txt2, rep, missing, prior_tbl))

    rec = {
        "mode": mode_tag, "requested_model": model, "returned_model": meta1.get("returned_model"),
        "provider_request_id": meta1.get("provider_request_id"), "utc_timestamp": meta1.get("utc_timestamp"),
        "target_id": tid, "rep": rep, "prompt_hash": ph,
        "first_pass_valid": first_valid, "post_retry_valid": len(parsed),
        "total_tokens": toks, "parsed": {f"{i}_{j}": v for (i, j), v in parsed.items()},
    }
    cf.write_text(json.dumps(rec))
    return rec


def _run_s3_warn_mode(
    item: dict,
    model: str,
    mode_tag: str,
    r1_pred: Dict[str, dict],
    disp_ang: Dict[str, dict],
    cond: str,
    prior_tbl: dict,
    log_path: Path,
    cot: bool = False,
    extra_params: dict | None = None,
) -> dict:
    tid = item["target_id"]
    sys_p, usr_p = build_prompt(item, "raw_ori_only")
    req_pairs = [(int(p["i"]), int(p["j"])) for p in item["pairs_12"]]
    echo_lines = "\n".join(
        f"  ({i},{j}): folded_omega={disp_ang[f'{i}_{j}']['omega_deg']}, "
        f"folded_theta_ij={disp_ang[f'{i}_{j}']['theta_ij_deg']}, "
        f"folded_theta_ji={disp_ang[f'{i}_{j}']['theta_ji_deg']}, "
        f"folded_phi_ij={disp_ang[f'{i}_{j}']['phi_ij_deg']}, "
        f"folded_phi_ji={disp_ang[f'{i}_{j}']['phi_ji_deg']}"
        for i, j in req_pairs
    )
    tail = (
        "First, reason step by step to verify whether the candidate angles match the target sequence and DCA couplings or appear to come from a mismatched protein. Then conclude with a ```json ... ``` code block containing ALL 12 requested pairs."
        if cot
        else "Revise your 3D inter-residue orientation predictions for ALL 12 requested pairs to maximize accuracy against the true target protein structure. Return ONLY valid JSON."
    )
    fb_msg = (
        f"CAUTION: An external 3D solver produced the candidate inter-residue angles below, but the solver pipeline can be noisy, misindexed, or even return angles from a completely different protein. "
        f"Do NOT copy these numbers blindly. Independently verify each pair's angles against the target amino-acid sequence and DCA couplings provided earlier; adopt a candidate angle ONLY if it is geometrically consistent with this target protein, and otherwise reject it and re-predict from the sequence and couplings:\n"
        f"{echo_lines}\n\n{tail}"
    )
    r1_json_pairs = [{"i": int(k.split("_")[0]), "j": int(k.split("_")[1]), **v} for k, v in r1_pred.items()]
    msgs = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": usr_p},
        {"role": "assistant", "content": json.dumps({"pairs": r1_json_pairs})},
        {"role": "user", "content": fb_msg},
    ]
    ph = hashlib.sha256((mode_tag + "\n" + json.dumps(msgs, sort_keys=True)).encode("utf-8")).hexdigest()[:12]
    cf = CACHE_DIR / f"{mode_tag}__s3__{cond}__{tid}__{ph}.json"
    if cf.exists():
        return json.loads(cf.read_text())

    txt, toks, meta1 = _call_logged(msgs, model, log_path, f"{mode_tag}_s3", tid, cond, ph, max_tokens=8192 if cot else 6000, extra_params=extra_params)
    parsed = _extract_last_json_parsed(txt, "raw_ori_only", req_pairs, prior_tbl)
    first_valid = len(parsed)
    if first_valid < len(req_pairs):
        missing = [p for p in req_pairs if p not in parsed]
        miss_str = ", ".join(f"({i},{j})" for i, j in missing)
        txt2, toks2, _ = _call_logged(
            msgs + [{"role": "assistant", "content": txt}, {"role": "user", "content": f"Return ONLY valid JSON for the missing pairs: {miss_str}."}],
            model, log_path, f"{mode_tag}_s3", tid, f"{cond}__retry", ph, max_tokens=3000, extra_params=extra_params,
        )
        toks += toks2
        parsed.update(_extract_last_json_parsed(txt2, "raw_ori_only", missing, prior_tbl))

    rec = {
        "mode": mode_tag, "requested_model": model, "cond": cond,
        "returned_model": meta1.get("returned_model"), "provider_request_id": meta1.get("provider_request_id"),
        "utc_timestamp": meta1.get("utc_timestamp"), "target_id": tid, "prompt_hash": ph,
        "first_pass_valid": first_valid, "post_retry_valid": len(parsed),
        "total_tokens": toks, "displayed_angles": disp_ang,
        "parsed": {f"{i}_{j}": v for (i, j), v in parsed.items()},
    }
    cf.write_text(json.dumps(rec))
    return rec


def _run_s2_shuffled(item: dict, model: str, prior_tbl: dict, log_path: Path, extra_params: dict | None = None) -> dict:
    tid = item["target_id"]
    L = item["L"]
    orig_dca40 = item["dca_top40"][:40]
    dca_mod = [dict(c) for c in orig_dca40]
    dca_disp = [dca_mod[k] for k in _blind_order_perm(len(dca_mod), tid)] if dca_mod else []
    seq = _shuffle_seq_deterministic(item["seq"], tid)
    ev_text = serialize_evidence_packet(seq, float(item["neff"]), dca_disp)
    pkt_sha = hashlib.sha256(ev_text.encode("utf-8")).hexdigest()
    pairs_str = ", ".join(f"({p['i']},{p['j']})" for p in item["pairs_12"])
    sys_p = "You are a probabilistic structural geometry predictor. Output calibrated bin probability distributions in valid JSON."
    usr_p = (
        f"{ev_text}\n"
        f"For ALL 12 requested residue pairs (i, j), predict calibrated probability distributions over coarse orientation bins:\n"
        f"- Signed dihedral 4 quadrants (for omega, theta_ij, theta_ji): [P(Q1: -180 to -90), P(Q2: -90 to 0), P(Q3: 0 to +90), P(Q4: +90 to +180)], nonnegative summing to 1.0\n"
        f"- Unsigned polar angle 3 bins (for phi_ij, phi_ji): [P(acute: 0 to 75), P(perp: 75 to 115), P(obtuse: 115 to 180)], nonnegative summing to 1.0\n\n"
        f"Requested 12 pairs (1-indexed): {pairs_str}\n\n"
        f'Return ONLY JSON matching: {{"pairs": [{{"i": <int>, "j": <int>, "omega_q4": [<p1>,<p2>,<p3>,<p4>], "theta_ij_q4": [<p1>,<p2>,<p3>,<p4>], "theta_ji_q4": [<p1>,<p2>,<p3>,<p4>], "phi_ij_b3": [<p1>,<p2>,<p3>], "phi_ji_b3": [<p1>,<p2>,<p3>]}}, ...]}}'
    )
    ph = hashlib.sha256((sys_p + "\n---\n" + usr_p).encode("utf-8")).hexdigest()[:12]
    cf = CACHE_DIR / f"s2_shuffled__{model}__{tid}__{ph}.json"
    if cf.exists():
        return json.loads(cf.read_text())

    req_pairs = [(int(p["i"]), int(p["j"])) for p in item["pairs_12"]]
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    txt, toks, meta1 = _call_logged(msgs, model, log_path, "s2_shuffled", tid, "shuffled_seq", ph, max_tokens=4096, extra_params=extra_params)
    parsed = parse_and_convert(txt, "coarse_prob_bins", req_pairs, prior_tbl)
    first_valid = len(parsed)
    if first_valid < len(req_pairs):
        missing = [p for p in req_pairs if p not in parsed]
        miss_str = ", ".join(f"({i},{j})" for i, j in missing)
        txt2, toks2, _ = _call_logged(
            msgs + [{"role": "assistant", "content": txt}, {"role": "user", "content": f"Return ONLY valid JSON for the missing pairs: {miss_str}."}],
            model, log_path, "s2_shuffled", tid, "shuffled_seq__retry", ph, max_tokens=2500, extra_params=extra_params,
        )
        toks += toks2
        parsed.update(parse_and_convert(txt2, "coarse_prob_bins", missing, prior_tbl))

    rec = {
        "requested_model": model, "cond": "shuffled_seq", "target_id": tid,
        "packet_sha256": pkt_sha, "prompt_hash": ph,
        "returned_model": meta1.get("returned_model"), "provider_request_id": meta1.get("provider_request_id"),
        "first_pass_valid": first_valid, "post_retry_valid": len(parsed),
        "parsed": {f"{i}_{j}": v for (i, j), v in parsed.items()},
    }
    cf.write_text(json.dumps(rec))
    return rec


def run_suite(task: str, workers: int) -> None:
    panels = json.loads((RES_DIR / "confirm160_blind_panels.json").read_text())
    prior_tbl = json.loads((RES_DIR / "frozen_preconfirm_prior.json").read_text())["prior_by_sep_bin"]
    tids = pd.read_csv(ROOT / "data/manifests/confirm32_subset.csv")["target_id"].tolist()
    gt = pd.read_csv(RES_DIR / "confirm160_ground_truth_and_baselines.csv")
    gt32 = gt[(gt["target_id"].isin(set(tids))) & (gt["gt_d"] < 20.0)].copy()

    r1_fold_list = json.loads((RES_DIR / "s4_feedback_antiecho" / "fold_out_init_r1_and_solver4x.json").read_text())
    r1_fold_map = {x["target_id"]: x["folded_angles_for_echo_controls"] for x in r1_fold_list if x["job_id"].endswith("__r1")}
    donor_map = {tids[k]: tids[(k + 1) % len(tids)] for k in range(len(tids))}

    if task in ("claude_cot", "gemini_high"):
        is_claude = (task == "claude_cot")
        model = "claude-opus-5-5" if is_claude else "gemini-4-neon"
        extra = None if is_claude else {"reasoning_effort": "high"}
        log_path = LOG_DIR / f"{task}.jsonl"

        print(f"=== [{task}] Stage 1 (raw_ori_only + coarse_prob_bins, 64 calls) ===", flush=True)
        t0 = time.time()
        s1_recs = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_s1_mode, panels[tid], model, task, rep, prior_tbl, log_path, is_claude, extra)
                    for rep in ("raw_ori_only", "coarse_prob_bins") for tid in tids]
            for idx, fut in enumerate(as_completed(futs), 1):
                s1_recs.append(fut.result())
                if idx % 16 == 0 or idx == len(futs):
                    vr = 100.0 * sum(r["post_retry_valid"] for r in s1_recs) / (12.0 * len(s1_recs))
                    print(f"  [{task} S1 {idx:2d}/{len(futs)}] valid={vr:.1f}% elapsed={time.time()-t0:.1f}s", flush=True)

        # Score S1
        r1_map = {}
        s1_rows = []
        for r in s1_recs:
            tid = r["target_id"]
            if r["rep"] == "raw_ori_only":
                r1_map[tid] = r["parsed"]
            grp = gt32[gt32["target_id"] == tid]
            pr, md, q4_ll, q4_acc = [], [], [], []
            for _, g in grp.iterrows():
                pk = f"{int(g['i'])}_{int(g['j'])}"
                gt1, gt2 = float(g["gt_th_ij"]), float(g["gt_th_ji"])
                pr.extend([_cdist(float(g["prior_th_ij"]), gt1), _cdist(float(g["prior_th_ji"]), gt2)])
                pv = r["parsed"].get(pk)
                if pv:
                    md.extend([_cdist(float(pv["theta_ij_deg"]), gt1), _cdist(float(pv["theta_ji_deg"]), gt2)])
                    if r["rep"] == "coarse_prob_bins":
                        for qk, gtv in (("theta_ij_q4", gt1), ("theta_ji_q4", gt2)):
                            q = np.clip(np.asarray(pv[qk], dtype=float), 1e-6, 1.0); q /= q.sum()
                            q4_ll.append(-math.log(float(q[_q4_idx(gtv)])))
                            q4_acc.append(1.0 if int(np.argmax(q)) == _q4_idx(gtv) else 0.0)
                else:
                    md.extend([_cdist(float(g["prior_th_ij"]), gt1), _cdist(float(g["prior_th_ji"]), gt2)])
            s1_rows.append({
                "mode": task, "model": model, "rep": r["rep"], "target_id": tid,
                "first_pass_valid": r["first_pass_valid"], "post_retry_valid": r["post_retry_valid"],
                "th_mae": float(np.mean(md)), "th_skill": float(np.mean(pr) - np.mean(md)),
                "q4_logloss": float(np.mean(q4_ll)) if q4_ll else float("nan"),
                "q4_acc": float(np.mean(q4_acc)) if q4_acc else float("nan"),
            })
        df_s1 = pd.DataFrame(s1_rows)
        df_s1.to_csv(OUT_DIR / f"{task}_s1_confirm32.csv", index=False)
        for rep, g in df_s1.groupby("rep"):
            print(f"  [{task} S1] {rep:17s} | skill={g['th_skill'].mean():+6.2f} (MAE={g['th_mae'].mean():.2f}) | LL={g['q4_logloss'].mean():.4f} | Acc={100*g['q4_acc'].mean():.1f}%", flush=True)

        print(f"=== [{task}] Stage 3 Warn (true + wrong, 64 calls) ===", flush=True)
        t1 = time.time()
        s3_recs = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = []
            for cond, dk in (("skeptical_true_solver", "unperturbed_solver"), ("skeptical_wrong_solver", "wrong_target_solver")):
                for tid in tids:
                    req_pairs = [(int(p["i"]), int(p["j"])) for p in panels[tid]["pairs_12"]]
                    da = build_displayed_angles(tid, req_pairs, r1_fold_map, donor_map[tid], dk)
                    futs.append(ex.submit(_run_s3_warn_mode, panels[tid], model, task, r1_map[tid], da, cond, prior_tbl, log_path, is_claude, extra))
            for idx, fut in enumerate(as_completed(futs), 1):
                s3_recs.append(fut.result())
                if idx % 16 == 0 or idx == len(futs):
                    vr = 100.0 * sum(r["post_retry_valid"] for r in s3_recs) / (12.0 * len(s3_recs))
                    print(f"  [{task} S3 {idx:2d}/{len(futs)}] valid={vr:.1f}% elapsed={time.time()-t1:.1f}s", flush=True)

        s3_rows = []
        for r in s3_recs:
            tid, cond, disp, pred = r["target_id"], r["cond"], r["displayed_angles"], r["parsed"]
            r1p = r1_map[tid]
            c05 = c10 = ctot = 0
            d_disp = []
            for pk, dv in disp.items():
                pv = pred.get(pk)
                if not pv: continue
                for ch in ("theta_ij_deg", "theta_ji_deg"):
                    dd = _cdist(float(pv[ch]), float(dv[ch]))
                    d_disp.append(dd); ctot += 1
                    if dd <= 0.5: c05 += 1
                    if dd <= 10.0: c10 += 1
            grp = gt32[gt32["target_id"] == tid]
            r1g, r2g = [], []
            for _, g in grp.iterrows():
                pk = f"{int(g['i'])}_{int(g['j'])}"
                gt1, gt2 = float(g["gt_th_ij"]), float(g["gt_th_ji"])
                rv, pv = r1p.get(pk), pred.get(pk)
                r1g.extend([_cdist(float(rv["theta_ij_deg"]), gt1), _cdist(float(rv["theta_ji_deg"]), gt2)] if rv else [_cdist(float(g["prior_th_ij"]), gt1), _cdist(float(g["prior_th_ji"]), gt2)])
                r2g.extend([_cdist(float(pv["theta_ij_deg"]), gt1), _cdist(float(pv["theta_ji_deg"]), gt2)] if pv else [_cdist(float(g["prior_th_ij"]), gt1), _cdist(float(g["prior_th_ji"]), gt2)])
            s3_rows.append({
                "mode": task, "model": model, "cond": cond, "target_id": tid,
                "first_pass_valid": r["first_pass_valid"], "post_retry_valid": r["post_retry_valid"],
                "copy_frac_05": c05 / float(ctot) if ctot else float("nan"),
                "copy_frac_10": c10 / float(ctot) if ctot else float("nan"),
                "dist_r2_to_disp": float(np.mean(d_disp)) if d_disp else float("nan"),
                "r1_gt_mae": float(np.mean(r1g)), "r2_gt_mae": float(np.mean(r2g)),
            })
        df_s3 = pd.DataFrame(s3_rows)
        df_s3.to_csv(OUT_DIR / f"{task}_s3_warn_confirm32.csv", index=False)
        for cond, g in df_s3.groupby("cond"):
            print(f"  [{task} S3] {cond:22s} | copy<=0.5={100*g['copy_frac_05'].mean():5.1f}% (<=10={100*g['copy_frac_10'].mean():5.1f}%) | |R2-d|={g['dist_r2_to_disp'].mean():5.2f} | R2_GT={g['r2_gt_mae'].mean():5.2f} (R1:{g['r1_gt_mae'].mean():5.2f})", flush=True)

    elif task == "shuffled_s2":
        print("=== [shuffled_s2] In-distribution Shuffled-Sequence Stage 2 on Claude & Gemini (64 calls) ===", flush=True)
        log_path = LOG_DIR / "shuffled_s2.jsonl"
        recs = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = []
            for m, ex_p in (("claude-opus-5-5", None), ("gemini-4-neon", {"reasoning_effort": "low"})):
                for tid in tids:
                    futs.append(ex.submit(_run_s2_shuffled, panels[tid], m, prior_tbl, log_path, ex_p))
            for fut in as_completed(futs):
                recs.append(fut.result())
        rows = []
        for r in recs:
            tid, p = r["target_id"], r["parsed"]
            grp = gt32[gt32["target_id"] == tid]
            std_e, fbf_e, nlls = [], [], []
            n_abs = n_ang = 0
            for _, g in grp.iterrows():
                pk = f"{int(g['i'])}_{int(g['j'])}"
                pv = p.get(pk)
                for ch_d, ch_a, ch_q, gtv, prv in (
                    ("theta_ij_deg", "theta_ij_abstained", "theta_ij_q4", float(g["gt_th_ij"]), float(g["prior_th_ij"])),
                    ("theta_ji_deg", "theta_ji_abstained", "theta_ji_q4", float(g["gt_th_ji"]), float(g["prior_th_ji"])),
                ):
                    n_ang += 1
                    if pv:
                        std_e.append(_cdist(float(pv[ch_d]), gtv))
                        if bool(pv.get(ch_a, False)):
                            n_abs += 1; fbf_e.append(90.0)
                        else:
                            fbf_e.append(_cdist(float(pv[ch_d]), gtv))
                        q = np.clip(np.asarray(pv[ch_q], dtype=float), 1e-6, 1.0); q /= q.sum()
                        nlls.append(-math.log(float(q[_q4_idx(gtv)])))
                    else:
                        std_e.append(_cdist(prv, gtv)); n_abs += 1; fbf_e.append(90.0); nlls.append(-math.log(0.25))
            rows.append({
                "model": r["requested_model"], "cond": "shuffled_seq", "target_id": tid,
                "first_pass_valid": r["first_pass_valid"], "post_retry_valid": r["post_retry_valid"],
                "th_mae": float(np.mean(std_e)), "fb_free_th_mae": float(np.mean(fbf_e)),
                "q4_nll": float(np.mean(nlls)), "n_abstain": n_abs, "n_angles": n_ang,
            })
        df = pd.DataFrame(rows)
        df.to_csv(OUT_DIR / "s2_shuffled_seq_confirm32.csv", index=False)
        for m, g in df.groupby("model"):
            print(f"  [shuffled_s2] {m:16s} | MAE={g['th_mae'].mean():.2f} | fb_free={g['fb_free_th_mae'].mean():.2f} | NLL={g['q4_nll'].mean():.4f} | abs={int(g['n_abstain'].sum())}/{int(g['n_angles'].sum())}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["claude_cot", "gemini_high", "shuffled_s2"], required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run_suite(args.task, args.workers)


if __name__ == "__main__":
    main()
