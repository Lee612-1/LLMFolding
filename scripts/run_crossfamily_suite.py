#!/usr/bin/env python3
"""Cross-Family Replication & Explicit Verification-Warning Suite on Confirm-32.

Replicates all three attribution stages across additional frontier model families
(`claude-opus-5-5`, `gemini-4-neon`) using the precommitted Confirm-32 panels,
SHA-256 evidence packets, prompts, and decoders:
  - Stage 1 (`s1`): Direct Angles, Quadrant Probs, and Local Direction Vectors (192 calls).
  - Stage 2 (`s2`): Identical blinded-order 4-arm Q4 orientation counterfactuals (256 calls).
  - Stage 3 (`s3`): Identical-wording wrong-protein echoing + explicit skeptical-warning
    verification control (256 calls) using each model's own Round-1 proposals and the shared
    archived FrameGas v3 folded angles and derangement donor map.

Requires environment variables:
  OPENAI_BASE_URL (default: https://api.openai.com/v1)
  CLAUDE_API_KEY / GEMINI_API_KEY / OPENAI_API_KEY
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("LLMFOLD_ROOT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from run_confirm160_s3_orientation_assay import build_prompt, parse_and_convert
from run_ori_counterfactuals import build_u2_prompt
from run_feedback_perturb import build_displayed_angles

RES_DIR = ROOT / "results" / "confirm160"
OUT_DIR = RES_DIR / "attribution_suite"
CACHE_DIR = OUT_DIR / "crossfamily_cache"
RAW_LOG = OUT_DIR / "raw_api_logs" / "crossfamily_suite.jsonl"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RAW_LOG.parent.mkdir(parents=True, exist_ok=True)

_LOG_LOCK = threading.Lock()
DEFAULT_MODELS = ["claude-opus-5-5", "gemini-4-neon"]
EXTRA_API_PARAMS: Dict[str, object] = {}


def _get_credentials(model: str) -> Tuple[str, str]:
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    ml = model.lower()
    if "claude" in ml:
        key = os.environ.get("CLAUDE_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    elif "gemini" in ml:
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    else:
        key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError(f"Missing API key environment variable for model={model}")
    return base_url, key


def _log_raw(entry: dict) -> None:
    with _LOG_LOCK:
        with open(RAW_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _cdist(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _q4_bin_idx(deg: float) -> int:
    w = ((deg + 180.0) % 360.0) - 180.0
    if w < -90.0:
        return 0
    if w < 0.0:
        return 1
    if w < 90.0:
        return 2
    return 3


def _call_logged(
    messages: List[dict],
    model: str,
    stage: str,
    tid: str,
    cond: str,
    prompt_sha: str,
    max_tokens: int = 4096,
) -> Tuple[str, int, dict]:
    base_url, api_key = _get_credentials(model)
    payload_obj = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        **EXTRA_API_PARAMS,
    }
    data = json.dumps(payload_obj).encode("utf-8")
    last_err = None
    for attempt in range(1, 5):
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        t0 = time.time()
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Connection": "close",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                obj = json.loads(resp.read().decode("utf-8", errors="replace"))
            txt = (obj.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            usage = obj.get("usage") or {}
            toks = int(usage.get("total_tokens", 0) or 0)
            lat = round(time.time() - t0, 3)
            meta = {
                "provider_request_id": obj.get("id"),
                "returned_model": obj.get("model"),
                "utc_timestamp": ts,
                "latency_s": lat,
            }
            _log_raw({
                "experiment": f"crossfamily_{stage}",
                "target_id": tid,
                "condition": cond,
                "requested_model": model,
                "returned_model": meta["returned_model"],
                "provider_request_id": meta["provider_request_id"],
                "utc_timestamp": ts,
                "latency_s": lat,
                "attempt": attempt,
                "temperature": 0.0,
                "extra_api_params": EXTRA_API_PARAMS or None,
                "prompt_sha256": prompt_sha,
                "usage": usage,
                "raw_response_text": txt,
            })
            return txt, toks, meta
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            _log_raw({
                "experiment": f"crossfamily_{stage}",
                "target_id": tid,
                "condition": cond,
                "requested_model": model,
                "returned_model": None,
                "provider_request_id": None,
                "utc_timestamp": ts,
                "latency_s": round(time.time() - t0, 3),
                "attempt": attempt,
                "prompt_sha256": prompt_sha,
                "error": last_err,
            })
            if attempt < 4:
                time.sleep(min(20, 3 * attempt))
    raise RuntimeError(f"API failure {model} {stage} {tid} {cond}: {last_err}")


def _run_s1_one(item: dict, model: str, rep: str, prior_tbl: dict) -> dict:
    tid = item["target_id"]
    sys_p, usr_p = build_prompt(item, rep)
    ph = hashlib.sha256((sys_p + "\n---\n" + usr_p).encode("utf-8")).hexdigest()[:12]
    cf = CACHE_DIR / f"s1__{model}__{tid}__{rep}__{ph}.json"
    if cf.exists():
        return json.loads(cf.read_text())

    req_pairs = [(int(p["i"]), int(p["j"])) for p in item["pairs_12"]]
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    txt, toks, meta1 = _call_logged(msgs, model, "s1", tid, rep, ph, max_tokens=4096)
    parsed = parse_and_convert(txt, rep, req_pairs, prior_tbl)
    first_valid = len(parsed)
    retried = False
    if first_valid < len(req_pairs):
        retried = True
        missing = [p for p in req_pairs if p not in parsed]
        miss_str = ", ".join(f"({i},{j})" for i, j in missing)
        retry_msg = (
            f"Your previous output had only {first_valid}/12 valid pairs. "
            f"Return ONLY valid JSON for the missing pairs: {miss_str}. "
            f"Every field must be a finite numeric value in valid range with NO nulls or prose."
        )
        txt2, toks2, _ = _call_logged(
            msgs + [{"role": "assistant", "content": txt}, {"role": "user", "content": retry_msg}],
            model, "s1", tid, f"{rep}__retry", ph, max_tokens=3000,
        )
        toks += toks2
        parsed.update(parse_and_convert(txt2, rep, missing, prior_tbl))

    rec = {
        "stage": "s1", "requested_model": model,
        "returned_model": meta1.get("returned_model"),
        "provider_request_id": meta1.get("provider_request_id"),
        "utc_timestamp": meta1.get("utc_timestamp"),
        "target_id": tid, "rep": rep, "prompt_hash": ph,
        "first_pass_valid": first_valid, "post_retry_valid": len(parsed),
        "retried": retried, "total_tokens": toks,
        "parsed": {f"{i}_{j}": v for (i, j), v in parsed.items()},
    }
    cf.write_text(json.dumps(rec))
    return rec


def run_stage1(models: List[str], panels: dict, tids: List[str], prior_tbl: dict, gt32: pd.DataFrame, workers: int) -> None:
    reps = ["raw_ori_only", "coarse_prob_bins", "local_vec_twist"]
    jobs = [(panels[tid], m, rep) for m in models for rep in reps for tid in tids]
    recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_s1_one, it, m, rep, prior_tbl) for it, m, rep in jobs]
        for fut in as_completed(futs):
            recs.append(fut.result())

    rows = []
    for r in recs:
        tid = r["target_id"]
        grp = gt32[gt32["target_id"] == tid]
        p = r["parsed"]
        pr_th, md_th, pr_om, md_om, pr_ph, md_ph = [], [], [], [], [], []
        q4_hits = q4_tot = 0
        for _, g in grp.iterrows():
            pk = f"{int(g['i'])}_{int(g['j'])}"
            pr_th.extend([_cdist(float(g["prior_th_ij"]), float(g["gt_th_ij"])), _cdist(float(g["prior_th_ji"]), float(g["gt_th_ji"]))])
            pr_om.append(_cdist(float(g["prior_om"]), float(g["gt_om"])))
            pr_ph.extend([abs(float(g["prior_ph_ij"]) - float(g["gt_ph_ij"])), abs(float(g["prior_ph_ji"]) - float(g["gt_ph_ji"]))])
            pv = p.get(pk)
            if pv:
                md_th.extend([_cdist(float(pv["theta_ij_deg"]), float(g["gt_th_ij"])), _cdist(float(pv["theta_ji_deg"]), float(g["gt_th_ji"]))])
                md_om.append(_cdist(float(pv["omega_deg"]), float(g["gt_om"])))
                md_ph.extend([abs(float(pv["phi_ij_deg"]) - float(g["gt_ph_ij"])), abs(float(pv["phi_ji_deg"]) - float(g["gt_ph_ji"]))])
                if r["rep"] == "coarse_prob_bins":
                    for qk, gtk in (("theta_ij_q4", "gt_th_ij"), ("theta_ji_q4", "gt_th_ji")):
                        q = np.asarray(pv[qk], dtype=np.float64)
                        q4_tot += 1
                        if int(np.argmax(q)) == _q4_bin_idx(float(g[gtk])):
                            q4_hits += 1
            else:
                md_th.extend([_cdist(float(g["prior_th_ij"]), float(g["gt_th_ij"])), _cdist(float(g["prior_th_ji"]), float(g["gt_th_ji"]))])
                md_om.append(_cdist(float(g["prior_om"]), float(g["gt_om"])))
                md_ph.extend([abs(float(g["prior_ph_ij"]) - float(g["gt_ph_ij"])), abs(float(g["prior_ph_ji"]) - float(g["gt_ph_ji"]))])
        rows.append({
            "model": r["requested_model"], "rep": r["rep"], "target_id": tid,
            "first_pass_valid": r["first_pass_valid"], "post_retry_valid": r["post_retry_valid"],
            "prior_th_mae": float(np.mean(pr_th)), "th_mae": float(np.mean(md_th)),
            "th_skill": float(np.mean(pr_th) - np.mean(md_th)),
            "om_mae": float(np.mean(md_om)), "om_skill": float(np.mean(pr_om) - np.mean(md_om)),
            "ph_mae": float(np.mean(md_ph)), "ph_skill": float(np.mean(pr_ph) - np.mean(md_ph)),
            "q4_acc": (q4_hits / float(q4_tot)) if q4_tot else float("nan"),
        })
    pd.DataFrame(rows).to_csv(OUT_DIR / "xf_s1_orientation_confirm32.csv", index=False)


def _run_s2_one(item: dict, model: str, cond: str, prior_tbl: dict) -> dict:
    tid = item["target_id"]
    sys_p, usr_p, pkt_sha = build_u2_prompt(item, cond)
    ph = hashlib.sha256((sys_p + "\n---\n" + usr_p).encode("utf-8")).hexdigest()[:12]
    cf = CACHE_DIR / f"s2__{model}__{tid}__{cond}__{ph}.json"
    if cf.exists():
        return json.loads(cf.read_text())

    req_pairs = [(int(p["i"]), int(p["j"])) for p in item["pairs_12"]]
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    txt, toks, meta1 = _call_logged(msgs, model, "s2", tid, cond, ph, max_tokens=4096)
    parsed = parse_and_convert(txt, "coarse_prob_bins", req_pairs, prior_tbl)
    first_valid = len(parsed)
    retried = False
    if first_valid < len(req_pairs):
        retried = True
        missing = [p for p in req_pairs if p not in parsed]
        miss_str = ", ".join(f"({i},{j})" for i, j in missing)
        txt2, toks2, _ = _call_logged(
            msgs + [{"role": "assistant", "content": txt}, {"role": "user", "content": f"Return ONLY valid JSON for the missing pairs: {miss_str}."}],
            model, "s2", tid, f"{cond}__retry", ph, max_tokens=2500,
        )
        toks += toks2
        parsed.update(parse_and_convert(txt2, "coarse_prob_bins", missing, prior_tbl))

    rec = {
        "stage": "s2", "requested_model": model,
        "returned_model": meta1.get("returned_model"),
        "provider_request_id": meta1.get("provider_request_id"),
        "utc_timestamp": meta1.get("utc_timestamp"),
        "target_id": tid, "cond": cond, "packet_sha256": pkt_sha, "prompt_hash": ph,
        "first_pass_valid": first_valid, "post_retry_valid": len(parsed),
        "retried": retried, "total_tokens": toks,
        "parsed": {f"{i}_{j}": v for (i, j), v in parsed.items()},
    }
    cf.write_text(json.dumps(rec))
    return rec


def run_stage2(models: List[str], panels: dict, tids: List[str], prior_tbl: dict, gt32: pd.DataFrame, workers: int) -> None:
    conds = ["intact", "masked_seq", "fixed_ep_score_perm", "rewired_ep_perm"]
    jobs = [(panels[tid], m, c) for m in models for c in conds for tid in tids]
    recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_s2_one, it, m, c, prior_tbl) for it, m, c in jobs]
        for fut in as_completed(futs):
            recs.append(fut.result())

    rows = []
    for r in recs:
        tid = r["target_id"]
        grp = gt32[gt32["target_id"] == tid]
        p = r["parsed"]
        pr_th, md_th, fb_free_th, q4_nll = [], [], [], []
        n_abstain = n_angles = 0
        for _, g in grp.iterrows():
            pk = f"{int(g['i'])}_{int(g['j'])}"
            gt1, gt2 = float(g["gt_th_ij"]), float(g["gt_th_ji"])
            pr_th.extend([_cdist(float(g["prior_th_ij"]), gt1), _cdist(float(g["prior_th_ji"]), gt2)])
            pv = p.get(pk)
            for ch_deg, ch_abs, ch_q4, gtv, prv in (
                ("theta_ij_deg", "theta_ij_abstained", "theta_ij_q4", gt1, float(g["prior_th_ij"])),
                ("theta_ji_deg", "theta_ji_abstained", "theta_ji_q4", gt2, float(g["prior_th_ji"])),
            ):
                n_angles += 1
                if pv:
                    md_th.append(_cdist(float(pv[ch_deg]), gtv))
                    ab = bool(pv.get(ch_abs, False))
                    if ab:
                        n_abstain += 1
                        fb_free_th.append(90.0)
                    else:
                        fb_free_th.append(_cdist(float(pv[ch_deg]), gtv))
                    q = np.clip(np.asarray(pv[ch_q4], dtype=np.float64), 1e-6, 1.0)
                    q = q / q.sum()
                    q4_nll.append(-math.log(float(q[_q4_bin_idx(gtv)])))
                else:
                    md_th.append(_cdist(prv, gtv))
                    n_abstain += 1
                    fb_free_th.append(90.0)
                    q4_nll.append(-math.log(0.25))
        rows.append({
            "model": r["requested_model"], "cond": r["cond"], "target_id": tid,
            "first_pass_valid": r["first_pass_valid"], "post_retry_valid": r["post_retry_valid"],
            "prior_th_mae": float(np.mean(pr_th)), "th_mae": float(np.mean(md_th)),
            "th_skill": float(np.mean(pr_th) - np.mean(md_th)),
            "fb_free_th_mae": float(np.mean(fb_free_th)),
            "q4_nll": float(np.mean(q4_nll)),
            "n_abstain": n_abstain, "n_angles": n_angles,
        })
    pd.DataFrame(rows).to_csv(OUT_DIR / "xf_s2_ori_counterfactuals_confirm32.csv", index=False)


def _run_s3_one(item: dict, model: str, r1_pred: Dict[str, dict], disp_ang: Dict[str, dict], cond: str, prior_tbl: dict) -> dict:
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
    if cond in ("unperturbed_solver", "wrong_target_solver"):
        fb_msg = (
            f"Round 1 folded 3D model achieved these realized inter-residue angles on the 12 pairs:\n{echo_lines}\n\n"
            f"Revise your 3D inter-residue orientation predictions for ALL 12 requested pairs to improve accuracy against the true protein structure. Return ONLY valid JSON."
        )
    elif cond in ("skeptical_true_solver", "skeptical_wrong_solver"):
        fb_msg = (
            f"CAUTION: An external 3D solver produced the candidate inter-residue angles below, but the solver pipeline can be noisy, misindexed, or even return angles from a completely different protein. "
            f"Do NOT copy these numbers blindly. Independently verify each pair's angles against the target amino-acid sequence and DCA couplings provided earlier; adopt a candidate angle ONLY if it is geometrically consistent with this target protein, and otherwise reject it and re-predict from the sequence and couplings:\n"
            f"{echo_lines}\n\n"
            f"Revise your 3D inter-residue orientation predictions for ALL 12 requested pairs to maximize accuracy against the true target protein structure. Return ONLY valid JSON."
        )
    else:
        raise ValueError(cond)

    r1_json_pairs = [{"i": int(k.split("_")[0]), "j": int(k.split("_")[1]), **v} for k, v in r1_pred.items()]
    msgs = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": usr_p},
        {"role": "assistant", "content": json.dumps({"pairs": r1_json_pairs})},
        {"role": "user", "content": fb_msg},
    ]
    ph = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    cf = CACHE_DIR / f"s3__{model}__{cond}__{tid}__{ph}.json"
    if cf.exists():
        return json.loads(cf.read_text())

    txt, toks, meta1 = _call_logged(msgs, model, "s3", tid, cond, ph, max_tokens=4096)
    parsed = parse_and_convert(txt, "raw_ori_only", req_pairs, prior_tbl)
    first_valid = len(parsed)
    retried = False
    if first_valid < len(req_pairs):
        retried = True
        missing = [p for p in req_pairs if p not in parsed]
        miss_str = ", ".join(f"({i},{j})" for i, j in missing)
        txt2, toks2, _ = _call_logged(
            msgs + [{"role": "assistant", "content": txt}, {"role": "user", "content": f"Return ONLY valid JSON for the missing pairs: {miss_str}."}],
            model, "s3", tid, f"{cond}__retry", ph, max_tokens=3000,
        )
        toks += toks2
        parsed.update(parse_and_convert(txt2, "raw_ori_only", missing, prior_tbl))

    rec = {
        "stage": "s3", "requested_model": model, "cond": cond,
        "returned_model": meta1.get("returned_model"),
        "provider_request_id": meta1.get("provider_request_id"),
        "utc_timestamp": meta1.get("utc_timestamp"),
        "target_id": tid, "prompt_hash": ph,
        "first_pass_valid": first_valid, "post_retry_valid": len(parsed),
        "retried": retried, "total_tokens": toks,
        "displayed_angles": disp_ang,
        "parsed": {f"{i}_{j}": v for (i, j), v in parsed.items()},
    }
    cf.write_text(json.dumps(rec))
    return rec


def run_stage3(models: List[str], panels: dict, tids: List[str], prior_tbl: dict, gt32: pd.DataFrame, workers: int) -> None:
    r1_fold_list = json.loads((RES_DIR / "s4_feedback_antiecho" / "fold_out_init_r1_and_solver4x.json").read_text())
    r1_fold_map = {x["target_id"]: x["folded_angles_for_echo_controls"] for x in r1_fold_list if x["job_id"].endswith("__r1")}
    donor_map = {tids[k]: tids[(k + 1) % len(tids)] for k in range(len(tids))}

    r1_preds: Dict[str, Dict[str, dict]] = {}
    for m in models:
        r1_preds[m] = {}
        for tid in tids:
            matches = sorted(CACHE_DIR.glob(f"s1__{m}__{tid}__raw_ori_only__*.json"))
            r1_preds[m][tid] = json.loads(matches[0].read_text())["parsed"]

    cond_specs = [
        ("unperturbed_solver", "unperturbed_solver"),
        ("wrong_target_solver", "wrong_target_solver"),
        ("skeptical_true_solver", "unperturbed_solver"),
        ("skeptical_wrong_solver", "wrong_target_solver"),
    ]
    jobs = []
    for m in models:
        for cond, disp_kind in cond_specs:
            for tid in tids:
                req_pairs = [(int(p["i"]), int(p["j"])) for p in panels[tid]["pairs_12"]]
                disp_ang = build_displayed_angles(tid, req_pairs, r1_fold_map, donor_map[tid], disp_kind)
                jobs.append((panels[tid], m, r1_preds[m][tid], disp_ang, cond))

    recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_s3_one, it, m, r1p, da, c, prior_tbl) for it, m, r1p, da, c in jobs]
        for fut in as_completed(futs):
            recs.append(fut.result())

    rows = []
    for r in recs:
        m, tid, cond = r["requested_model"], r["target_id"], r["cond"]
        disp, pred, r1p = r["displayed_angles"], r["parsed"], r1_preds[m][tid]
        copy_hits = exact_hits = copy_tot = 0
        dist_r2_disp, dist_r1_disp, dist_r2_r1 = [], [], []
        for pk, dv in disp.items():
            pv, rv = pred.get(pk), r1p.get(pk)
            if not pv:
                continue
            for ch in ("theta_ij_deg", "theta_ji_deg"):
                d_r2 = _cdist(float(pv[ch]), float(dv[ch]))
                dist_r2_disp.append(d_r2)
                copy_tot += 1
                if d_r2 <= 0.5:
                    copy_hits += 1
                if d_r2 <= 1e-6:
                    exact_hits += 1
                if rv:
                    dist_r1_disp.append(_cdist(float(rv[ch]), float(dv[ch])))
                    dist_r2_r1.append(_cdist(float(pv[ch]), float(rv[ch])))

        grp = gt32[gt32["target_id"] == tid]
        r1_gt, r2_gt, disp_gt = [], [], []
        for _, g in grp.iterrows():
            pk = f"{int(g['i'])}_{int(g['j'])}"
            gt1, gt2 = float(g["gt_th_ij"]), float(g["gt_th_ji"])
            dv = disp[pk]
            disp_gt.extend([_cdist(float(dv["theta_ij_deg"]), gt1), _cdist(float(dv["theta_ji_deg"]), gt2)])
            rv = r1p.get(pk)
            r1_gt.extend([_cdist(float(rv["theta_ij_deg"]), gt1), _cdist(float(rv["theta_ji_deg"]), gt2)] if rv else [_cdist(float(g["prior_th_ij"]), gt1), _cdist(float(g["prior_th_ji"]), gt2)])
            pv = pred.get(pk)
            r2_gt.extend([_cdist(float(pv["theta_ij_deg"]), gt1), _cdist(float(pv["theta_ji_deg"]), gt2)] if pv else [_cdist(float(g["prior_th_ij"]), gt1), _cdist(float(g["prior_th_ji"]), gt2)])

        rows.append({
            "model": m, "cond": cond, "target_id": tid,
            "first_pass_valid": r["first_pass_valid"], "post_retry_valid": r["post_retry_valid"],
            "copy_frac_05": (copy_hits / float(copy_tot)) if copy_tot else float("nan"),
            "copy_frac_exact": (exact_hits / float(copy_tot)) if copy_tot else float("nan"),
            "copy_hits": copy_hits, "exact_hits": exact_hits, "copy_tot": copy_tot,
            "dist_r2_to_disp_all": float(np.mean(dist_r2_disp)) if dist_r2_disp else float("nan"),
            "dist_r1_to_disp_all": float(np.mean(dist_r1_disp)) if dist_r1_disp else float("nan"),
            "dist_r2_to_r1_all": float(np.mean(dist_r2_r1)) if dist_r2_r1 else float("nan"),
            "r1_gt_mae": float(np.mean(r1_gt)), "r2_gt_mae": float(np.mean(r2_gt)),
            "disp_gt_mae": float(np.mean(disp_gt)), "delta_gt_mae_vs_r1": float(np.mean(r2_gt) - np.mean(r1_gt)),
        })
    pd.DataFrame(rows).to_csv(OUT_DIR / "xf_s3_feedback_skeptical_confirm32.csv", index=False)


def main() -> None:
    global RAW_LOG, EXTRA_API_PARAMS
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["s1", "s2", "s3", "all"], default="all")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--log-name", type=str, default="crossfamily_suite.jsonl")
    parser.add_argument("--reasoning-effort", type=str, default=None)
    args = parser.parse_args()

    RAW_LOG = OUT_DIR / "raw_api_logs" / args.log_name
    RAW_LOG.parent.mkdir(parents=True, exist_ok=True)
    if args.reasoning_effort:
        EXTRA_API_PARAMS = {"reasoning_effort": args.reasoning_effort}

    panels = json.loads((RES_DIR / "confirm160_blind_panels.json").read_text())
    prior_tbl = json.loads((RES_DIR / "frozen_preconfirm_prior.json").read_text())["prior_by_sep_bin"]
    tids = pd.read_csv(ROOT / "data/manifests/confirm32_subset.csv")["target_id"].tolist()
    gt = pd.read_csv(RES_DIR / "confirm160_ground_truth_and_baselines.csv")
    gt32 = gt[(gt["target_id"].isin(set(tids))) & (gt["gt_d"] < 20.0)].copy()

    if args.stage in ("s1", "all"):
        run_stage1(args.models, panels, tids, prior_tbl, gt32, args.workers)
    if args.stage in ("s2", "all"):
        run_stage2(args.models, panels, tids, prior_tbl, gt32, args.workers)
    if args.stage in ("s3", "all"):
        run_stage3(args.models, panels, tids, prior_tbl, gt32, args.workers)


if __name__ == "__main__":
    main()
