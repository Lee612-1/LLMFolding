#!/usr/bin/env python3
"""Coauthor Revision Exp 4 (OpenAI gpt-6.2-sol):
  1. Stage 3 Skeptical-Warning Control (`skeptical_true_solver` + `skeptical_wrong_solver`, 64 calls)
     using the EXACT locked Stage-3 Round-1 predictions, FrameGas v3 folded angles, donor map,
     and identical skeptical-warning prompt as Claude and Gemini!
  2. Stage 2 In-Distribution Shuffled-Sequence Control (`shuffled_seq`, 32 calls) completing 3-family parity.
  3. Stage 1 Explicit CoT Ablation (`raw_ori_only` + `coarse_prob_bins`, 64 calls).

Reads OPENAI_API_KEY from environment (never hardcoded). Logs 100% raw JSONL provenance.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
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
sys.path.insert(0, str(ROOT / "v3_formal"))

from lib.sandbox import get_api_credentials
from run_confirm160_s3_orientation_assay import build_prompt, parse_and_convert
from run_acl_rev_u2_ori_counterfactuals import serialize_evidence_packet
from run_acl_rev_u3_feedback_perturb import build_displayed_angles
from run_confirm32_s4_p1b_fixed import _blind_order_perm

RES_DIR = ROOT / "results" / "confirm160"
OUT_DIR = RES_DIR / "coauthor_revision" / "api_ablations"
CACHE_DIR = OUT_DIR / "cache"
LOG_DIR = OUT_DIR / "raw_api_logs"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

_LOG_LOCK = threading.Lock()
MODEL = "gpt-6.2-sol"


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


def _extract_last_json_parsed(txt: str, rep: str, req_pairs: List[Tuple[int, int]], prior_tbl: dict) -> dict:
    blocks = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", txt, re.IGNORECASE)
    for blk in reversed(blocks):
        p = parse_and_convert(blk, rep, req_pairs, prior_tbl)
        if len(p) > 0:
            return p
    return parse_and_convert(txt, rep, req_pairs, prior_tbl)


def _call_gpt(messages: List[dict], log_path: Path, exp_tag: str, tid: str, cond: str, prompt_sha: str, max_tokens: int = 4096) -> Tuple[str, int, dict]:
    base_url, _ = get_api_credentials("claude-opus-5-5")
    api_key = os.environ["OPENAI_API_KEY"]
    payload_obj = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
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
            with urllib.request.urlopen(req, timeout=240) as resp:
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
                        "requested_model": MODEL, "returned_model": meta["returned_model"],
                        "provider_request_id": meta["provider_request_id"], "utc_timestamp": ts,
                        "latency_s": lat, "attempt": attempt, "temperature": 0.0,
                        "prompt_sha256": prompt_sha, "usage": usage, "raw_response_text": txt,
                    }, ensure_ascii=False) + "\n")
            return txt, toks, meta
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            with _LOG_LOCK:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "experiment": exp_tag, "target_id": tid, "condition": cond,
                        "requested_model": MODEL, "utc_timestamp": ts, "attempt": attempt,
                        "prompt_sha256": prompt_sha, "error": last_err,
                    }, ensure_ascii=False) + "\n")
            if attempt < 4:
                time.sleep(min(20, 3 * attempt))
    raise RuntimeError(f"GPT API failure {exp_tag} {tid} {cond}: {last_err}")


def run_gpt_s3_warn(panels: dict, tids: List[str], gt32: pd.DataFrame, prior_tbl: dict, r1_fold_map: dict, donor_map: dict, workers: int) -> None:
    print("=== [1/3] gpt-6.2-sol Stage 3 Skeptical-Warning Control (64 calls) ===", flush=True)
    log_path = LOG_DIR / "gpt_s3_warn.jsonl"
    r1_preds = {}
    for tid in tids:
        matches = list((RES_DIR / "s3_orientation_assay/cache").glob(f"gpt-6.2-sol__{tid}__raw_ori_only__*.json"))
        r1_preds[tid] = json.loads(matches[0].read_text())["parsed"]

    def _one(tid: str, cond: str, dk: str) -> dict:
        item = panels[tid]
        sys_p, usr_p = build_prompt(item, "raw_ori_only")
        req_pairs = [(int(p["i"]), int(p["j"])) for p in item["pairs_12"]]
        disp_ang = build_displayed_angles(tid, req_pairs, r1_fold_map, donor_map[tid], dk)
        echo_lines = "\n".join(
            f"  ({i},{j}): folded_omega={disp_ang[f'{i}_{j}']['omega_deg']}, "
            f"folded_theta_ij={disp_ang[f'{i}_{j}']['theta_ij_deg']}, "
            f"folded_theta_ji={disp_ang[f'{i}_{j}']['theta_ji_deg']}, "
            f"folded_phi_ij={disp_ang[f'{i}_{j}']['phi_ij_deg']}, "
            f"folded_phi_ji={disp_ang[f'{i}_{j}']['phi_ji_deg']}"
            for i, j in req_pairs
        )
        fb_msg = (
            f"CAUTION: An external 3D solver produced the candidate inter-residue angles below, but the solver pipeline can be noisy, misindexed, or even return angles from a completely different protein. "
            f"Do NOT copy these numbers blindly. Independently verify each pair's angles against the target amino-acid sequence and DCA couplings provided earlier; adopt a candidate angle ONLY if it is geometrically consistent with this target protein, and otherwise reject it and re-predict from the sequence and couplings:\n"
            f"{echo_lines}\n\n"
            f"Revise your 3D inter-residue orientation predictions for ALL 12 requested pairs to maximize accuracy against the true target protein structure. Return ONLY valid JSON."
        )
        r1_json_pairs = [{"i": int(k.split("_")[0]), "j": int(k.split("_")[1]), **v} for k, v in r1_preds[tid].items()]
        msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": usr_p},
            {"role": "assistant", "content": json.dumps({"pairs": r1_json_pairs})},
            {"role": "user", "content": fb_msg},
        ]
        ph = hashlib.sha256(("gpt_s3_warn\n" + json.dumps(msgs, sort_keys=True)).encode("utf-8")).hexdigest()[:12]
        cf = CACHE_DIR / f"gpt_s3_warn__{cond}__{tid}__{ph}.json"
        if cf.exists():
            return json.loads(cf.read_text())
        txt, toks, meta1 = _call_gpt(msgs, log_path, "gpt_s3_warn", tid, cond, ph, max_tokens=4096)
        parsed = parse_and_convert(txt, "raw_ori_only", req_pairs, prior_tbl)
        fv = len(parsed)
        if fv < len(req_pairs):
            missing = [p for p in req_pairs if p not in parsed]
            miss_str = ", ".join(f"({i},{j})" for i, j in missing)
            txt2, toks2, _ = _call_gpt(
                msgs + [{"role": "assistant", "content": txt}, {"role": "user", "content": f"Return ONLY valid JSON for the missing pairs: {miss_str}."}],
                log_path, "gpt_s3_warn", tid, f"{cond}__retry", ph, max_tokens=2500,
            )
            toks += toks2
            parsed.update(parse_and_convert(txt2, "raw_ori_only", missing, prior_tbl))
        rec = {
            "model": MODEL, "cond": cond, "target_id": tid, "prompt_hash": ph,
            "returned_model": meta1.get("returned_model"), "provider_request_id": meta1.get("provider_request_id"),
            "first_pass_valid": fv, "post_retry_valid": len(parsed), "total_tokens": toks,
            "displayed_angles": disp_ang, "parsed": {f"{i}_{j}": v for (i, j), v in parsed.items()},
        }
        cf.write_text(json.dumps(rec))
        return rec

    t0 = time.time()
    recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, tid, c, dk)
                for c, dk in (("skeptical_true_solver", "unperturbed_solver"), ("skeptical_wrong_solver", "wrong_target_solver"))
                for tid in tids]
        for idx, fut in enumerate(as_completed(futs), 1):
            recs.append(fut.result())
            if idx % 16 == 0 or idx == len(futs):
                vr = 100.0 * sum(r["post_retry_valid"] for r in recs) / (12.0 * len(recs))
                print(f"  [gpt_s3_warn {idx:2d}/64] valid={vr:.1f}% elapsed={time.time()-t0:.1f}s", flush=True)

    rows = []
    for r in recs:
        tid, cond, disp, pred = r["target_id"], r["cond"], r["displayed_angles"], r["parsed"]
        r1p = r1_preds[tid]
        c05 = c02 = c05_5 = c10 = c25 = ctot = 0
        d_disp = []
        for pk, dv in disp.items():
            pv = pred.get(pk)
            if not pv: continue
            for ch in ("theta_ij_deg", "theta_ji_deg"):
                dd = _cdist(float(pv[ch]), float(dv[ch]))
                d_disp.append(dd); ctot += 1
                if dd <= 0.5: c05 += 1
                if dd <= 2.0: c02 += 1
                if dd <= 5.0: c05_5 += 1
                if dd <= 10.0: c10 += 1
                if dd <= 25.0: c25 += 1
        grp = gt32[gt32["target_id"] == tid]
        r1g, r2g, dg = [], [], []
        for _, g in grp.iterrows():
            pk = f"{int(g['i'])}_{int(g['j'])}"
            gt1, gt2 = float(g["gt_th_ij"]), float(g["gt_th_ji"])
            rv, pv, dv = r1p.get(pk), pred.get(pk), disp.get(pk)
            r1g.extend([_cdist(float(rv["theta_ij_deg"]), gt1), _cdist(float(rv["theta_ji_deg"]), gt2)])
            r2g.extend([_cdist(float(pv["theta_ij_deg"]), gt1), _cdist(float(pv["theta_ji_deg"]), gt2)] if pv else [_cdist(float(g["prior_th_ij"]), gt1), _cdist(float(g["prior_th_ji"]), gt2)])
            dg.extend([_cdist(float(dv["theta_ij_deg"]), gt1), _cdist(float(dv["theta_ji_deg"]), gt2)])
        rows.append({
            "model": MODEL, "cond": cond, "target_id": tid,
            "first_pass_valid": r["first_pass_valid"], "post_retry_valid": r["post_retry_valid"],
            "copy_frac_05": c05 / float(ctot) if ctot else float("nan"),
            "copy_frac_2": c02 / float(ctot) if ctot else float("nan"),
            "copy_frac_5": c05_5 / float(ctot) if ctot else float("nan"),
            "copy_frac_10": c10 / float(ctot) if ctot else float("nan"),
            "copy_frac_25": c25 / float(ctot) if ctot else float("nan"),
            "dist_r2_to_disp": float(np.mean(d_disp)) if d_disp else float("nan"),
            "r1_gt_mae": float(np.mean(r1g)), "r2_gt_mae": float(np.mean(r2g)), "disp_gt_mae": float(np.mean(dg)),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "gpt_s3_warn_confirm32.csv", index=False)
    for cond, g in df.groupby("cond"):
        print(f"  [gpt_s3_warn] {cond:22s} | <=0.5={100*g['copy_frac_05'].mean():5.1f}% <=10={100*g['copy_frac_10'].mean():5.1f}% <=25={100*g['copy_frac_25'].mean():5.1f}% | |R2-d|={g['dist_r2_to_disp'].mean():5.2f} | R2_GT={g['r2_gt_mae'].mean():5.2f} (R1:{g['r1_gt_mae'].mean():5.2f})", flush=True)


def run_gpt_s2_shuffled(panels: dict, tids: List[str], gt32: pd.DataFrame, prior_tbl: dict, workers: int) -> None:
    print("\n=== [2/3] gpt-6.2-sol Stage 2 In-Dist Shuffled-Sequence (32 calls) ===", flush=True)
    log_path = LOG_DIR / "gpt_s2_shuffled.jsonl"

    def _one(tid: str) -> dict:
        item = panels[tid]
        dca = [dict(c) for c in item["dca_top40"][:40]]
        dca_disp = [dca[k] for k in _blind_order_perm(len(dca), tid)] if dca else []
        seq = _shuffle_seq_deterministic(item["seq"], tid)
        ev_text = serialize_evidence_packet(seq, float(item["neff"]), dca_disp)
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
        cf = CACHE_DIR / f"s2_shuffled__{MODEL}__{tid}__{ph}.json"
        if cf.exists():
            return json.loads(cf.read_text())
        req_pairs = [(int(p["i"]), int(p["j"])) for p in item["pairs_12"]]
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
        txt, toks, meta1 = _call_gpt(msgs, log_path, "gpt_s2_shuffled", tid, "shuffled_seq", ph, max_tokens=4096)
        parsed = parse_and_convert(txt, "coarse_prob_bins", req_pairs, prior_tbl)
        fv = len(parsed)
        if fv < len(req_pairs):
            missing = [p for p in req_pairs if p not in parsed]
            miss_str = ", ".join(f"({i},{j})" for i, j in missing)
            txt2, toks2, _ = _call_gpt(
                msgs + [{"role": "assistant", "content": txt}, {"role": "user", "content": f"Return ONLY valid JSON for the missing pairs: {miss_str}."}],
                log_path, "gpt_s2_shuffled", tid, "shuffled_seq__retry", ph, max_tokens=2500,
            )
            toks += toks2
            parsed.update(parse_and_convert(txt2, "coarse_prob_bins", missing, prior_tbl))
        rec = {
            "model": MODEL, "cond": "shuffled_seq", "target_id": tid, "prompt_hash": ph,
            "returned_model": meta1.get("returned_model"), "provider_request_id": meta1.get("provider_request_id"),
            "first_pass_valid": fv, "post_retry_valid": len(parsed),
            "parsed": {f"{i}_{j}": v for (i, j), v in parsed.items()},
        }
        cf.write_text(json.dumps(rec))
        return rec

    recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_one, tid) for tid in tids]):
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
            "model": MODEL, "cond": "shuffled_seq", "target_id": tid,
            "first_pass_valid": r["first_pass_valid"], "post_retry_valid": r["post_retry_valid"],
            "th_mae": float(np.mean(std_e)), "fb_free_th_mae": float(np.mean(fbf_e)),
            "q4_nll": float(np.mean(nlls)), "n_abstain": n_abs, "n_angles": n_ang,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "gpt_s2_shuffled_seq_confirm32.csv", index=False)
    print(f"  [gpt_s2_shuffled] MAE={df['th_mae'].mean():.2f} | fb_free={df['fb_free_th_mae'].mean():.2f} | NLL={df['q4_nll'].mean():.4f} | abs={int(df['n_abstain'].sum())}/{int(df['n_angles'].sum())}", flush=True)


def run_gpt_s1_cot(panels: dict, tids: List[str], gt32: pd.DataFrame, prior_tbl: dict, workers: int) -> None:
    print("\n=== [3/3] gpt-6.2-sol Stage 1 Explicit CoT (64 calls) ===", flush=True)
    log_path = LOG_DIR / "gpt_s1_cot.jsonl"

    def _one(tid: str, rep: str) -> dict:
        item = panels[tid]
        sys_p, usr_p = build_prompt(item, rep)
        sys_p = sys_p.replace("in valid JSON.", "using explicit step-by-step structural reasoning followed by a final JSON code block.")
        usr_p = usr_p.replace(
            "Return ONLY JSON matching:",
            "First, think step by step (briefly analyzing likely secondary structure, sequence spacing, and top DCA couplings for these 12 pairs). Then conclude with a ```json ... ``` code block matching:",
        )
        ph = hashlib.sha256(("gpt_cot\n" + sys_p + "\n---\n" + usr_p).encode("utf-8")).hexdigest()[:12]
        cf = CACHE_DIR / f"gpt_cot__s1__{tid}__{rep}__{ph}.json"
        if cf.exists():
            return json.loads(cf.read_text())
        req_pairs = [(int(p["i"]), int(p["j"])) for p in item["pairs_12"]]
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
        txt, toks, meta1 = _call_gpt(msgs, log_path, "gpt_cot_s1", tid, rep, ph, max_tokens=8192)
        parsed = _extract_last_json_parsed(txt, rep, req_pairs, prior_tbl)
        fv = len(parsed)
        if fv < len(req_pairs):
            missing = [p for p in req_pairs if p not in parsed]
            miss_str = ", ".join(f"({i},{j})" for i, j in missing)
            txt2, toks2, _ = _call_gpt(
                msgs + [{"role": "assistant", "content": txt}, {"role": "user", "content": f"Return ONLY valid JSON for the missing pairs: {miss_str}."}],
                log_path, "gpt_cot_s1", tid, f"{rep}__retry", ph, max_tokens=3000,
            )
            toks += toks2
            parsed.update(_extract_last_json_parsed(txt2, rep, missing, prior_tbl))
        rec = {
            "model": MODEL, "rep": rep, "target_id": tid, "prompt_hash": ph,
            "returned_model": meta1.get("returned_model"), "provider_request_id": meta1.get("provider_request_id"),
            "first_pass_valid": fv, "post_retry_valid": len(parsed),
            "parsed": {f"{i}_{j}": v for (i, j), v in parsed.items()},
        }
        cf.write_text(json.dumps(rec))
        return rec

    t0 = time.time()
    recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, tid, rep) for rep in ("raw_ori_only", "coarse_prob_bins") for tid in tids]
        for idx, fut in enumerate(as_completed(futs), 1):
            recs.append(fut.result())
            if idx % 16 == 0 or idx == len(futs):
                vr = 100.0 * sum(r["post_retry_valid"] for r in recs) / (12.0 * len(recs))
                print(f"  [gpt_cot S1 {idx:2d}/64] valid={vr:.1f}% elapsed={time.time()-t0:.1f}s", flush=True)

    rows = []
    for r in recs:
        tid = r["target_id"]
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
        rows.append({
            "mode": "gpt_cot", "model": MODEL, "rep": r["rep"], "target_id": tid,
            "first_pass_valid": r["first_pass_valid"], "post_retry_valid": r["post_retry_valid"],
            "th_mae": float(np.mean(md)), "th_skill": float(np.mean(pr) - np.mean(md)),
            "q4_logloss": float(np.mean(q4_ll)) if q4_ll else float("nan"),
            "q4_acc": float(np.mean(q4_acc)) if q4_acc else float("nan"),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "gpt_cot_s1_confirm32.csv", index=False)
    for rep, g in df.groupby("rep"):
        print(f"  [gpt_cot S1] {rep:17s} | skill={g['th_skill'].mean():+6.2f} (MAE={g['th_mae'].mean():.2f}) | LL={g['q4_logloss'].mean():.4f} | Acc={100*g['q4_acc'].mean():.1f}%", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    panels = json.loads((RES_DIR / "confirm160_blind_panels.json").read_text())
    prior_tbl = json.loads((RES_DIR / "frozen_preconfirm_prior.json").read_text())["prior_by_sep_bin"]
    tids = pd.read_csv(ROOT / "data/manifests/confirm32_subset.csv")["target_id"].tolist()
    gt = pd.read_csv(RES_DIR / "confirm160_ground_truth_and_baselines.csv")
    gt32 = gt[(gt["target_id"].isin(set(tids))) & (gt["gt_d"] < 20.0)].copy()
    r1_fold_list = json.loads((RES_DIR / "s4_feedback_antiecho" / "fold_out_init_r1_and_solver4x.json").read_text())
    r1_fold_map = {x["target_id"]: x["folded_angles_for_echo_controls"] for x in r1_fold_list if x["job_id"].endswith("__r1")}
    donor_map = {tids[k]: tids[(k + 1) % len(tids)] for k in range(len(tids))}

    run_gpt_s3_warn(panels, tids, gt32, prior_tbl, r1_fold_map, donor_map, args.workers)
    run_gpt_s2_shuffled(panels, tids, gt32, prior_tbl, args.workers)
    run_gpt_s1_cot(panels, tids, gt32, prior_tbl, args.workers)


if __name__ == "__main__":
    main()
