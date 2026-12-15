#!/usr/bin/env python3
"""U2 (API + Full Raw JSONL Provenance):
Orientation Counterfactual Attribution on Confirm-32 (Both Primary LLMs x 4 Blinded-Order Evidence Arms).

Uses Quadrant Probabilities (`coarse_prob_bins`) and the EXACT same blinded-order 4-arm evidence packets
as U1b (`u1b_comparator_counterfactuals_confirm32.csv`) and Study 2 distance counterfactuals:
  1. `intact`
  2. `masked_seq` (all residues replaced by X)
  3. `fixed_ep_score_perm` (same endpoints, Z-scores permuted within strict separation bins)
  4. `rewired_ep_perm` (non-overlapping exact-separation-matched decoy endpoints, Z-scores unchanged)

Saves EVERY raw API attempt (including retries & errors) with UTC timestamp, provider request ID,
returned model field (null if absent), requested alias, prompt SHA-256, and full raw response text to
`results/confirm160/attribution_suite/raw_api_logs/u2_ori_counterfactuals.jsonl`.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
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

ROOT = Path(".")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from run_confirm160_s3_orientation_assay import parse_and_convert
from llmfold.utils.counterfactuals import _blind_order_perm, _fixed_ep_score_perm, _rewired_ep_perm_exact_sep


def serialize_evidence_packet(seq: str, neff: float, dca_top40: List[dict]) -> str:
    """Byte-identical copy of matched_evidence_transformer.serialize_evidence_packet (pure Python, no torch)."""
    L = len(seq)
    idx_seq = " ".join(f"{k+1}{seq[k]}" for k in range(L))
    neff_disp = round(float(neff), 2)
    dca_items = dca_top40[:40]
    dca_lines = ", ".join(f"({int(c['i'])},{int(c['j'])}:z={round(float(c['z']), 2)})" for c in dca_items)
    ev = (
        f"MSA / Coevolution Evidence (anonymous sequence-only search):\n"
        f"- Effective MSA depth Neff = {neff_disp}\n"
        f"- Top-40 long-range DCA couplings (1-indexed i,j and APC Z-score): "
        f"{dca_lines if dca_lines else 'NONE (shallow MSA)'}\n"
    )
    return f"Target protein length L = {L}.\nIndexed sequence (1..{L}):\n{idx_seq}\n{ev}"

RES_DIR = ROOT / "results" / "confirm160"
OUT_DIR = RES_DIR / "attribution_suite"
CACHE_DIR = OUT_DIR / "u2_ori_cf_cache"
RAW_LOG = OUT_DIR / "raw_api_logs" / "u2_ori_counterfactuals.jsonl"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RAW_LOG.parent.mkdir(parents=True, exist_ok=True)

_LOG_LOCK = threading.Lock()


def _log_raw(entry: dict) -> None:
    with _LOG_LOCK:
        with open(RAW_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def build_u2_prompt(item: dict, cond: str) -> Tuple[str, str, str]:
    tid = item["target_id"]
    L = item["L"]
    orig_dca40 = item["dca_top40"][:40]
    seq = ("X" * L) if cond == "masked_seq" else item["seq"]
    if cond in ("intact", "masked_seq"):
        dca_mod = [dict(c) for c in orig_dca40]
    elif cond == "fixed_ep_score_perm":
        dca_mod, _ = _fixed_ep_score_perm(orig_dca40, tid)
    elif cond == "rewired_ep_perm":
        dca_mod, _ = _rewired_ep_perm_exact_sep(orig_dca40, L, tid)
    else:
        raise ValueError(cond)

    if dca_mod:
        disp = _blind_order_perm(len(dca_mod), tid)
        dca_disp = [dca_mod[k] for k in disp]
    else:
        dca_disp = []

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
    return sys_p, usr_p, pkt_sha


def _call_llm_logged(
    messages: List[dict],
    model: str,
    tid: str,
    cond: str,
    prompt_sha: str,
    seed: int,
    max_tokens: int = 4000,
) -> Tuple[str, int, dict]:
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    api_key = os.environ["OPENAI_API_KEY"]
    payload_obj = {"model": model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens, "seed": seed}
    payload = json.dumps(payload_obj).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/chat/completions", data=payload,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    for attempt in range(1, 5):
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                status = getattr(resp, "status", 200)
                raw_body = resp.read().decode("utf-8")
            obj = json.loads(raw_body)
            txt = obj["choices"][0]["message"]["content"] or ""
            toks = int(obj.get("usage", {}).get("total_tokens", 0))
            meta = {
                "provider_request_id": obj.get("id", None),
                "returned_model": obj.get("model", None),
                "utc_timestamp": ts,
                "http_status": status,
                "attempt": attempt,
            }
            _log_raw({
                "experiment": "u2_ori_counterfactuals", "target_id": tid, "condition": cond,
                "requested_model": model, "returned_model": meta["returned_model"],
                "provider_request_id": meta["provider_request_id"], "utc_timestamp": ts,
                "http_status": status, "attempt": attempt, "seed": seed, "temperature": 0.0,
                "prompt_sha256": prompt_sha, "usage": obj.get("usage", None),
                "raw_response_text": txt,
            })
            return txt, toks, meta
        except Exception as e:
            _log_raw({
                "experiment": "u2_ori_counterfactuals", "target_id": tid, "condition": cond,
                "requested_model": model, "returned_model": None,
                "provider_request_id": None, "utc_timestamp": ts,
                "http_status": None, "attempt": attempt, "seed": seed, "temperature": 0.0,
                "prompt_sha256": prompt_sha, "error": f"{type(e).__name__}: {e}",
            })
            if attempt == 4:
                raise
            time.sleep(3.0 * attempt)
    return "", 0, {}


def _run_one(item: dict, model: str, cond: str, prior_tbl: dict) -> dict:
    sys_p, usr_p, pkt_sha = build_u2_prompt(item, cond)
    ph = hashlib.sha256((sys_p + "\n---\n" + usr_p).encode("utf-8")).hexdigest()[:12]
    tid = item["target_id"]
    cf = CACHE_DIR / f"{model}__{tid}__{cond}__{ph}.json"
    if cf.exists():
        return json.loads(cf.read_text())

    req_pairs = [(int(p["i"]), int(p["j"])) for p in item["pairs_12"]]
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    txt, toks, meta1 = _call_llm_logged(msgs, model, tid, cond, ph, seed=42)
    parsed = parse_and_convert(txt, "coarse_prob_bins", req_pairs, prior_tbl)
    first_valid = len(parsed)
    retried = False
    meta2 = None
    if first_valid < len(req_pairs):
        retried = True
        missing = [p for p in req_pairs if p not in parsed]
        miss_str = ", ".join(f"({i},{j})" for i, j in missing)
        txt2, toks2, meta2 = _call_llm_logged(
            msgs + [{"role": "assistant", "content": txt}, {"role": "user", "content": f"Return ONLY valid JSON for the missing pairs: {miss_str}."}],
            model, tid, f"{cond}__retry", ph, seed=43, max_tokens=2500,
        )
        toks += toks2
        parsed.update(parse_and_convert(txt2, "coarse_prob_bins", missing, prior_tbl))

    rec = {
        "requested_model": model, "returned_model": meta1.get("returned_model"),
        "provider_request_id": meta1.get("provider_request_id"),
        "utc_timestamp": meta1.get("utc_timestamp"),
        "target_id": tid, "cond": cond, "packet_sha256": pkt_sha, "prompt_hash": ph,
        "first_pass_valid": first_valid, "post_retry_valid": len(parsed),
        "retried": retried, "retry_meta": meta2, "total_tokens": toks,
        "parsed": {f"{i}_{j}": v for (i, j), v in parsed.items()},
    }
    cf.write_text(json.dumps(rec))
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gpt-6.2-astra", "gpt-6.2-sol"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    panels = json.loads((RES_DIR / "confirm160_blind_panels.json").read_text())
    prior_tbl = json.loads((RES_DIR / "frozen_preconfirm_prior.json").read_text())["prior_by_sep_bin"]
    tids = pd.read_csv(ROOT / "data/manifests/confirm32_subset.csv")["target_id"].tolist()
    conds = ["intact", "masked_seq", "fixed_ep_score_perm", "rewired_ep_perm"]
    jobs = [(panels[tid], m, c) for m in args.models for c in conds for tid in tids]
    print(f"=== U2: Orientation Counterfactuals (Q4) on Confirm-32 ({len(jobs)} target-model-cond calls) ===", flush=True)
    t0 = time.time()
    done = 0
    recs = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_one, it, m, c, prior_tbl): (m, c, it["target_id"]) for it, m, c in jobs}
        for fut in as_completed(futs):
            recs.append(fut.result())
            done += 1
            if done % 32 == 0 or done == len(jobs):
                valid_rate = 100.0 * sum(r["post_retry_valid"] for r in recs) / (12.0 * len(recs))
                print(f"  [{done:3d}/{len(jobs)}] post_retry_valid={valid_rate:.2f}% elapsed={time.time()-t0:.1f}s", flush=True)

    # Save family-level summary CSV immediately
    gt = pd.read_csv(RES_DIR / "confirm160_ground_truth_and_baselines.csv")
    gt32 = gt[(gt["target_id"].isin(set(tids))) & (gt["gt_d"] < 20.0)].copy()

    def _cd(a, b):
        return abs(((a - b + 180.0) % 360.0) - 180.0)

    rows = []
    for r in recs:
        tid = r["target_id"]
        grp = gt32[gt32["target_id"] == tid]
        p = r["parsed"]
        pr_th, md_th, pr_om, md_om, pr_ph, md_ph = [], [], [], [], [], []
        for _, g in grp.iterrows():
            pk = f"{int(g['i'])}_{int(g['j'])}"
            pr_th.extend([_cd(float(g["prior_th_ij"]), float(g["gt_th_ij"])), _cd(float(g["prior_th_ji"]), float(g["gt_th_ji"]))])
            pr_om.append(_cd(float(g["prior_om"]), float(g["gt_om"])))
            pr_ph.extend([abs(float(g["prior_ph_ij"]) - float(g["gt_ph_ij"])), abs(float(g["prior_ph_ji"]) - float(g["gt_ph_ji"]))])
            pv = p.get(pk)
            if pv:
                md_th.extend([_cd(float(pv["theta_ij_deg"]), float(g["gt_th_ij"])), _cd(float(pv["theta_ji_deg"]), float(g["gt_th_ji"]))])
                md_om.append(_cd(float(pv["omega_deg"]), float(g["gt_om"])))
                md_ph.extend([abs(float(pv["phi_ij_deg"]) - float(g["gt_ph_ij"])), abs(float(pv["phi_ji_deg"]) - float(g["gt_ph_ji"]))])
            else:
                md_th.extend([_cd(float(g["prior_th_ij"]), float(g["gt_th_ij"])), _cd(float(g["prior_th_ji"]), float(g["gt_th_ji"]))])
                md_om.append(_cd(float(g["prior_om"]), float(g["gt_om"])))
                md_ph.extend([abs(float(g["prior_ph_ij"]) - float(g["gt_ph_ij"])), abs(float(g["prior_ph_ji"]) - float(g["gt_ph_ji"]))])
        rows.append({
            "model": r["requested_model"], "cond": r["cond"], "target_id": tid,
            "first_pass_valid": r["first_pass_valid"], "post_retry_valid": r["post_retry_valid"],
            "prior_th_mae": float(np.mean(pr_th)), "th_mae": float(np.mean(md_th)),
            "th_skill": float(np.mean(pr_th) - np.mean(md_th)),
            "om_mae": float(np.mean(md_om)), "om_skill": float(np.mean(pr_om) - np.mean(md_om)),
            "ph_mae": float(np.mean(md_ph)), "ph_skill": float(np.mean(pr_ph) - np.mean(md_ph)),
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "u2_ori_counterfactuals_confirm32.csv", index=False)
    for (m, c), g in df_out.groupby(["model", "cond"]):
        print(f"  {m:14s} | {c:20s} | th_MAE={g['th_mae'].mean():.3f} (skill={g['th_skill'].mean():+.3f}) | valid={100*g['post_retry_valid'].sum()/(12*len(g)):.2f}%", flush=True)


if __name__ == "__main__":
    main()
