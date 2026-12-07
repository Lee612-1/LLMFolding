#!/usr/bin/env python3
"""Stage S3: Confirm-160 Primary Orientation Assay (H1 — 160 Families x 2 Coprimary Models x 3 Reps).

Strictly implements Codex Review #12 & #13 specifications:
  - Uses the EXACT locked `results/confirm160/confirm160_blind_panels.json` (`160` families, `12` blind
    pairs per family: 4 Base, 4 DCA, 4 Random, SHA-256 packet digest verified against Matched-Evidence Comparator).
  - Tests coprimary `{gpt-6.2-astra, gpt-6.2-sol}` across `{raw_ori_only, coarse_prob_bins, local_vec_twist}`
    (and supports `--subset confirm32 --models gpt-5.6-sol` for the secondary historical arm!).
  - Exact 1 schema retry if `<12/12` valid pairs; logs `first_pass_valid` and `post_retry_valid` separately.
  - Exact Codex #12/#13 coarse-bin tie rule: whenever circular resultant magnitude `< 1e-8`, invokes
    `frozen_preconfirm_prior.json` and records explicit `abstained=True`!
  - Preserves every invalid/missing output in denominators (prior-imputed in primary analysis + common-support
    and complete-case sensitivity reported separately).
  - NEVER runs until `--confirm-prereg-sha256` matches `results/confirm160/confirm160_preregistration_lock.json`!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
RES_DIR = ROOT / "results" / "confirm160"
PANELS_PATH = RES_DIR / "confirm160_blind_panels.json"
PRIOR_PATH = RES_DIR / "frozen_preconfirm_prior.json"
PREREG_PATH = RES_DIR / "confirm160_preregistration_lock.json"
C32_PATH = ROOT / "data" / "manifests" / "confirm32_subset.csv"
OUT_DIR = RES_DIR / "s3_orientation_assay"
CACHE_DIR = OUT_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def sep_bin_name(sep: int) -> str:
    return "le18" if sep <= 18 else ("19_30" if sep <= 30 else ("31_50" if sep <= 50 else "gt50"))


def build_prompt(item: dict, rep: str) -> Tuple[str, str]:
    ev_text = item["evidence_packet_text"]
    pairs_12 = item["pairs_12"]
    pairs_str = ", ".join(f"({p['i']},{p['j']})" for p in pairs_12)

    if rep == "raw_ori_only":
        sys_p = "You are a structural biology geometry predictor. Predict ONLY 3D inter-residue orientations in valid JSON."
        usr_p = (
            f"{ev_text}\n"
            f"Predict the trRosetta 3D inter-residue orientations (IUPAC right-handed convention) for ALL 12 residue pairs below.\n"
            f"Definitions:\n"
            f"- omega_deg = signed dihedral(CA_i, CB_i, CB_j, CA_j) in [-180, 180]\n"
            f"- theta_ij_deg = signed dihedral(N_i, CA_i, CB_i, CB_j) in [-180, 180]\n"
            f"- theta_ji_deg = signed dihedral(N_j, CA_j, CB_j, CB_i) in [-180, 180]\n"
            f"- phi_ij_deg = unsigned angle(CA_i, CB_i, CB_j) in [0, 180]\n"
            f"- phi_ji_deg = unsigned angle(CA_j, CB_j, CB_i) in [0, 180]\n\n"
            f"Requested 12 pairs (1-indexed): {pairs_str}\n\n"
            f'Return ONLY JSON matching: {{"pairs": [{{"i": <int>, "j": <int>, "omega_deg": <float>, "theta_ij_deg": <float>, "theta_ji_deg": <float>, "phi_ij_deg": <float>, "phi_ji_deg": <float>}}, ...]}}'
        )
    elif rep == "local_vec_twist":
        sys_p = "You are a structural biology 3D geometry predictor. Output local-frame unit vectors and twist coordinates in valid JSON."
        usr_p = (
            f"{ev_text}\n"
            f"For each residue k, define its right-handed local orthonormal frame (e1, e2, e3):\n"
            f"  e1 = norm(CB_k - CA_k)\n"
            f"  e2 = norm((N_k - CA_k) - dot(N_k - CA_k, e1) * e1)\n"
            f"  e3 = cross(e1, e2)\n"
            f"For ALL 12 requested pairs (i, j), predict:\n"
            f"- u_ij = [ux, uy, uz]: unit direction vector from CB_i to CB_j expressed in residue i's frame (e1_i, e2_i, e3_i), ||u_ij|| = 1\n"
            f"- u_ji = [ux, uy, uz]: unit direction vector from CB_j to CB_i expressed in residue j's frame (e1_j, e2_j, e3_j), ||u_ji|| = 1\n"
            f"- twist_om = [cos_om, sin_om]: unit 2D vector encoding the signed twist dihedral omega(CA_i, CB_i, CB_j, CA_j), cos^2+sin^2 = 1\n\n"
            f"Requested 12 pairs (1-indexed): {pairs_str}\n\n"
            f'Return ONLY JSON matching: {{"pairs": [{{"i": <int>, "j": <int>, "u_ij": [<float>, <float>, <float>], "u_ji": [<float>, <float>, <float>], "twist_om": [<float>, <float>]}}, ...]}}'
        )
    elif rep == "coarse_prob_bins":
        sys_p = "You are a probabilistic structural geometry predictor. Output calibrated bin probability distributions in valid JSON."
        usr_p = (
            f"{ev_text}\n"
            f"For ALL 12 requested residue pairs (i, j), predict calibrated probability distributions over coarse orientation bins:\n"
            f"- Signed dihedral 4 quadrants (for omega, theta_ij, theta_ji): [P(Q1: -180 to -90), P(Q2: -90 to 0), P(Q3: 0 to +90), P(Q4: +90 to +180)], nonnegative summing to 1.0\n"
            f"- Unsigned polar angle 3 bins (for phi_ij, phi_ji): [P(acute: 0 to 75), P(perp: 75 to 115), P(obtuse: 115 to 180)], nonnegative summing to 1.0\n\n"
            f"Requested 12 pairs (1-indexed): {pairs_str}\n\n"
            f'Return ONLY JSON matching: {{"pairs": [{{"i": <int>, "j": <int>, "omega_q4": [<p1>,<p2>,<p3>,<p4>], "theta_ij_q4": [<p1>,<p2>,<p3>,<p4>], "theta_ji_q4": [<p1>,<p2>,<p3>,<p4>], "phi_ij_b3": [<p1>,<p2>,<p3>], "phi_ji_b3": [<p1>,<p2>,<p3>]}}, ...]}}'
        )
    else:
        raise ValueError(f"Unknown representation: {rep}")
    return sys_p, usr_p


def parse_and_convert(
    txt: str,
    rep: str,
    req_pairs: List[Tuple[int, int]],
    prior_tbl: Dict[str, dict],
) -> Dict[Tuple[int, int], dict]:
    m = re.search(r"\{[\s\S]*\}", txt)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return {}
    arr = obj.get("pairs", [])
    if not isinstance(arr, list):
        return {}
    req_set = set(req_pairs)
    q_c = np.deg2rad(np.array([-135.0, -45.0, 45.0, 135.0]))
    p_c = np.array([37.5, 95.0, 147.5])
    out: Dict[Tuple[int, int], dict] = {}

    for row in arr:
        if not isinstance(row, dict) or "i" not in row or "j" not in row:
            continue
        try:
            ij = (int(row["i"]), int(row["j"]))
        except Exception:
            continue
        if ij not in req_set or ij in out:
            continue
        try:
            if rep == "raw_ori_only":
                om = float(row["omega_deg"]); t1 = float(row["theta_ij_deg"]); t2 = float(row["theta_ji_deg"])
                p1 = float(row["phi_ij_deg"]); p2 = float(row["phi_ji_deg"])
                if not all(math.isfinite(x) for x in (om, t1, t2, p1, p2)):
                    continue
                if not (-180.0 <= om <= 180.0 and -180.0 <= t1 <= 180.0 and -180.0 <= t2 <= 180.0 and 0.0 <= p1 <= 180.0 and 0.0 <= p2 <= 180.0):
                    continue
                out[ij] = {"omega_deg": om, "theta_ij_deg": t1, "theta_ji_deg": t2, "phi_ij_deg": p1, "phi_ji_deg": p2}
            elif rep == "local_vec_twist":
                u1 = np.asarray(row["u_ij"], dtype=np.float64)
                u2 = np.asarray(row["u_ji"], dtype=np.float64)
                tw = np.asarray(row["twist_om"], dtype=np.float64)
                if u1.shape != (3,) or u2.shape != (3,) or tw.shape != (2,):
                    continue
                if not (np.all(np.isfinite(u1)) and np.all(np.isfinite(u2)) and np.all(np.isfinite(tw))):
                    continue
                if np.linalg.norm(u1) < 1e-4 or np.linalg.norm(u2) < 1e-4 or np.linalg.norm(tw) < 1e-4:
                    continue
                u1 /= np.linalg.norm(u1); u2 /= np.linalg.norm(u2); tw /= np.linalg.norm(tw)
                out[ij] = {
                    "omega_deg": float(math.degrees(math.atan2(tw[1], tw[0]))),
                    "theta_ij_deg": float(math.degrees(math.atan2(u1[2], u1[1]))),
                    "theta_ji_deg": float(math.degrees(math.atan2(u2[2], u2[1]))),
                    "phi_ij_deg": float(math.degrees(math.acos(float(np.clip(-u1[0], -1.0, 1.0))))),
                    "phi_ji_deg": float(math.degrees(math.acos(float(np.clip(-u2[0], -1.0, 1.0))))),
                    "u_ij": u1.tolist(), "u_ji": u2.tolist(),
                }
            elif rep == "coarse_prob_bins":
                def _norm_p(v, k):
                    a = np.asarray(v, dtype=np.float64)
                    if a.shape != (k,) or not np.all(np.isfinite(a)) or np.any(a < -1e-6) or np.sum(a) <= 1e-6:
                        raise ValueError("bad probs")
                    a = np.clip(a, 0.0, None)
                    return a / a.sum()

                om_q = _norm_p(row["omega_q4"], 4)
                t1_q = _norm_p(row["theta_ij_q4"], 4)
                t2_q = _norm_p(row["theta_ji_q4"], 4)
                p1_b = _norm_p(row["phi_ij_b3"], 3)
                p2_b = _norm_p(row["phi_ji_b3"], 3)
                pr_bin = prior_tbl[sep_bin_name(ij[1] - ij[0])]

                # Exact Codex #12/#13 deterministic resultant < 1e-8 tie rule -> frozen pre-Confirm prior + abstention flag!
                def _cmean_with_tie(q, fallback_deg):
                    cx = float(np.sum(q * np.cos(q_c)))
                    cy = float(np.sum(q * np.sin(q_c)))
                    if math.hypot(cx, cy) < 1e-8:
                        return float(fallback_deg), True
                    return float(math.degrees(math.atan2(cy, cx))), False

                om_deg, om_abs = _cmean_with_tie(om_q, pr_bin["omega_deg"])
                t1_deg, t1_abs = _cmean_with_tie(t1_q, pr_bin["theta_ij_deg"])
                t2_deg, t2_abs = _cmean_with_tie(t2_q, pr_bin["theta_ji_deg"])
                out[ij] = {
                    "omega_deg": om_deg, "theta_ij_deg": t1_deg, "theta_ji_deg": t2_deg,
                    "phi_ij_deg": float(np.sum(p1_b * p_c)), "phi_ji_deg": float(np.sum(p2_b * p_c)),
                    "omega_abstained": om_abs, "theta_ij_abstained": t1_abs, "theta_ji_abstained": t2_abs,
                    "omega_q4": om_q.tolist(), "theta_ij_q4": t1_q.tolist(), "theta_ji_q4": t2_q.tolist(),
                    "phi_ij_b3": p1_b.tolist(), "phi_ji_b3": p2_b.tolist(),
                }
        except Exception:
            continue
    return out


def _call_llm(messages: List[dict], model: str, max_tokens: int = 4000, seed: int = 42) -> Tuple[str, int, str]:
    api_key = os.environ["OPENAI_API_KEY"]
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    payload = json.dumps({
        "model": model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens, "seed": seed,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/chat/completions", data=payload,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            txt = obj["choices"][0]["message"]["content"] or ""
            toks = int(obj.get("usage", {}).get("total_tokens", 0))
            return txt, toks, str(obj.get("model", model))
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3.0 * (attempt + 1))
    return "", 0, model


def _run_one(item: dict, model: str, rep: str, prior_tbl: Dict[str, dict], seed: int = 42) -> dict:
    sys_p, usr_p = build_prompt(item, rep)
    phash = hashlib.sha256((sys_p + "\n---\n" + usr_p).encode("utf-8")).hexdigest()[:12]
    tid = item["target_id"]
    cf = CACHE_DIR / f"{model}__{tid}__{rep}__s{seed}__{phash}.json"
    if cf.exists():
        return json.loads(cf.read_text())

    req_pairs = [(int(p["i"]), int(p["j"])) for p in item["pairs_12"]]
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    t0 = time.time()
    txt, toks, res_model = _call_llm(msgs, model=model, max_tokens=4000, seed=seed)
    parsed = parse_and_convert(txt, rep, req_pairs, prior_tbl)
    first_pass_keys = sorted(f"{i}_{j}" for (i, j) in parsed.keys())
    first_valid = len(first_pass_keys)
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
        txt2, toks2, _ = _call_llm(
            msgs + [{"role": "assistant", "content": txt}, {"role": "user", "content": retry_msg}],
            model=model, max_tokens=3000, seed=seed + 1,
        )
        toks += toks2
        parsed2 = parse_and_convert(txt2, rep, missing, prior_tbl)
        parsed.update(parsed2)

    rec = {
        "model": model, "resolved_model": res_model, "target_id": tid, "representation": rep,
        "packet_sha256": item["packet_sha256"], "prompt_hash": phash, "seed": seed,
        "first_pass_valid": first_valid, "first_pass_keys": first_pass_keys,
        "post_retry_valid": len(parsed), "retried": retried,
        "total_tokens": toks, "elapsed_s": round(time.time() - t0, 2),
        "parsed": {f"{i}_{j}": v for (i, j), v in parsed.items()},
    }
    cf.write_text(json.dumps(rec))
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-prereg-sha256", required=True, help="Must match frozen preregistration lock SHA-256!")
    parser.add_argument("--models", nargs="+", default=["gpt-6.2-astra", "gpt-6.2-sol"])
    parser.add_argument("--reps", nargs="+", default=["raw_ori_only", "coarse_prob_bins", "local_vec_twist"])
    parser.add_argument("--subset", choices=["all160", "confirm32"], default="all160")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    # Enforce strict cryptographic preregistration lock (preimage + all local files!) before ANY Confirm-160 API call!
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "src"))
    from llmfold.trifold.prereg_lock import verify_preregistration_lock
    verify_preregistration_lock(args.confirm_prereg_sha256)

    panels = json.loads(PANELS_PATH.read_text())
    prior_tbl = json.loads(PRIOR_PATH.read_text())["prior_by_sep_bin"]
    if args.subset == "confirm32":
        tids = pd.read_csv(C32_PATH)["target_id"].tolist()
    else:
        tids = sorted(panels.keys())

    jobs = [(panels[tid], m, rep) for m in args.models for rep in args.reps for tid in tids]
    print(f"=== S3 Orientation Assay ({args.subset}: {len(tids)} fams | {len(jobs)} total calls | workers={args.workers}) ===", flush=True)
    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_one, it, m, rep, prior_tbl, 42) for (it, m, rep) in jobs]
        done = 0
        for fut in as_completed(futs):
            rec = fut.result()
            results.append(rec)
            done += 1
            if done % 30 == 0 or done == len(jobs):
                fp = sum(r["first_pass_valid"] for r in results)
                pr = sum(r["post_retry_valid"] for r in results)
                tot_p = 12 * len(results)
                print(
                    f"  [{done:4d}/{len(jobs)}] first_pass={fp}/{tot_p} ({100*fp/tot_p:.1f}%) "
                    f"post_retry={pr}/{tot_p} ({100*pr/tot_p:.1f}%) elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    # Save validity audit table per (model x rep) cell
    rows = []
    for m in args.models:
        for rep in args.reps:
            sub = [r for r in results if r["model"] == m and r["representation"] == rep]
            fp = sum(r["first_pass_valid"] for r in sub)
            pr = sum(r["post_retry_valid"] for r in sub)
            tot = 12 * len(sub)
            rows.append({
                "model": m, "representation": rep, "n_families": len(sub),
                "first_pass_valid": fp, "post_retry_valid": pr, "total_pairs": tot,
                "first_pass_rate": round(fp / max(1, tot), 4),
                "post_retry_rate": round(pr / max(1, tot), 4),
                "total_tokens": sum(r["total_tokens"] for r in sub),
            })
    vdf = pd.DataFrame(rows)
    out_csv = OUT_DIR / f"s3_validity_{args.subset}.csv"
    vdf.to_csv(out_csv, index=False)
    print("\n=== S3 VALIDITY SUMMARY ===")
    print(vdf.to_string(index=False))
    print(f"Saved -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
