#!/usr/bin/env python3
"""U3 (API + Full Raw JSONL Provenance):
Identical-Wording Feedback Echoing Perturbation Suite on Confirm-32 (`gpt-6.2-sol`).

Eliminates prompt-wording confounds completely by using IDENTICAL Round-2 prompt wording, formatting,
angle precision (0.1 deg), temperature (0.0), and seed (442) across five pre-fixed displayed-angle conditions
built from the exact saved Study 3 R1 proposals and R1 FrameGas folds:
  1. `unperturbed_solver` : exact R1 solver-folded angles
  2. `noise_15deg`        : deterministic balanced +/-15 deg offset on dihedrals (wrapped to [-180,180]), +/-15 deg clipped on phi
  3. `noise_45deg`        : deterministic balanced +/-45 deg offset
  4. `noise_90deg`        : deterministic balanced +/-90 deg offset
  5. `wrong_target_solver`: fixed derangement donor protein's R1 folded angles (zero self-matches!)

Lead paired metrics per family (Confirm-32):
  - Adherence to displayed angle: |R2 - displayed| (deg) and <=0.5 deg exact copy fraction
  - Experimental accuracy: |R2 - native| (deg) and Delta-MAE vs R1 and vs unperturbed_solver!

Saves every raw API attempt to `results/confirm160/attribution_suite/raw_api_logs/u3_feedback_perturb.jsonl`.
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
from run_confirm160_s3_orientation_assay import build_prompt, parse_and_convert

RES_DIR = ROOT / "results" / "confirm160"
OUT_DIR = RES_DIR / "attribution_suite"
CACHE_DIR = OUT_DIR / "u3_feedback_perturb_cache"
RAW_LOG = OUT_DIR / "raw_api_logs" / "u3_feedback_perturb.jsonl"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RAW_LOG.parent.mkdir(parents=True, exist_ok=True)

_LOG_LOCK = threading.Lock()


def _log_raw(entry: dict) -> None:
    with _LOG_LOCK:
        with open(RAW_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _wrap180(x: float) -> float:
    return round(((x + 180.0) % 360.0) - 180.0, 1)


def _clip_phi(x: float) -> float:
    return round(float(np.clip(x, 0.0, 180.0)), 1)


def _cdist(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def build_displayed_angles(
    tid: str,
    req_pairs: List[Tuple[int, int]],
    r1_fold_map: Dict[str, Dict[str, dict]],
    donor_tid: str,
    cond: str,
) -> Dict[str, dict]:
    """Deterministically construct the 12 displayed feedback angles before querying."""
    orig = r1_fold_map[tid]
    if cond == "unperturbed_solver":
        return {f"{i}_{j}": dict(orig[f"{i}_{j}"]) for i, j in req_pairs}

    if cond == "wrong_target_solver":
        donor_vals = list(r1_fold_map[donor_tid].values())
        out = {}
        for idx, (i, j) in enumerate(req_pairs):
            dv = donor_vals[idx % len(donor_vals)]
            out[f"{i}_{j}"] = {
                "omega_deg": round(float(dv["omega_deg"]), 1),
                "theta_ij_deg": round(float(dv["theta_ij_deg"]), 1),
                "theta_ji_deg": round(float(dv["theta_ji_deg"]), 1),
                "phi_ij_deg": round(float(dv["phi_ij_deg"]), 1),
                "phi_ji_deg": round(float(dv["phi_ji_deg"]), 1),
            }
        return out

    mag = float(cond.replace("noise_", "").replace("deg", ""))
    # Balanced signed offsets per target (6 positive, 6 negative, deterministic SHA-256 shuffle)
    rng = np.random.default_rng(int(hashlib.sha256(f"u3_sign|{tid}|{cond}".encode()).hexdigest()[:8], 16))
    signs_base = np.array([1.0] * (len(req_pairs) // 2) + [-1.0] * (len(req_pairs) - len(req_pairs) // 2))
    out = {}
    s_om = rng.permutation(signs_base)
    s_t1 = rng.permutation(signs_base)
    s_t2 = rng.permutation(signs_base)
    s_p1 = rng.permutation(signs_base)
    s_p2 = rng.permutation(signs_base)
    for idx, (i, j) in enumerate(req_pairs):
        v = orig[f"{i}_{j}"]
        out[f"{i}_{j}"] = {
            "omega_deg": _wrap180(float(v["omega_deg"]) + s_om[idx] * mag),
            "theta_ij_deg": _wrap180(float(v["theta_ij_deg"]) + s_t1[idx] * mag),
            "theta_ji_deg": _wrap180(float(v["theta_ji_deg"]) + s_t2[idx] * mag),
            "phi_ij_deg": _clip_phi(float(v["phi_ij_deg"]) + s_p1[idx] * mag),
            "phi_ji_deg": _clip_phi(float(v["phi_ji_deg"]) + s_p2[idx] * mag),
        }
    return out


def _call_sol_logged(messages: List[dict], tid: str, cond: str, prompt_sha: str, seed: int = 442) -> Tuple[str, int, dict]:
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    api_key = os.environ["OPENAI_API_KEY"]
    model = "gpt-6.2-sol"
    payload = json.dumps({"model": model, "messages": messages, "temperature": 0.0, "max_tokens": 4000, "seed": seed}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/chat/completions", data=payload,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    for attempt in range(1, 5):
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                status = getattr(resp, "status", 200)
                obj = json.loads(resp.read().decode("utf-8"))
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
                "experiment": "u3_feedback_perturb", "target_id": tid, "condition": cond,
                "requested_model": model, "returned_model": meta["returned_model"],
                "provider_request_id": meta["provider_request_id"], "utc_timestamp": ts,
                "http_status": status, "attempt": attempt, "seed": seed, "temperature": 0.0,
                "prompt_sha256": prompt_sha, "usage": obj.get("usage", None),
                "raw_response_text": txt,
            })
            return txt, toks, meta
        except Exception as e:
            _log_raw({
                "experiment": "u3_feedback_perturb", "target_id": tid, "condition": cond,
                "requested_model": model, "returned_model": None,
                "provider_request_id": None, "utc_timestamp": ts,
                "http_status": None, "attempt": attempt, "seed": seed, "temperature": 0.0,
                "prompt_sha256": prompt_sha, "error": f"{type(e).__name__}: {e}",
            })
            if attempt == 4:
                raise
            time.sleep(3.0 * attempt)
    return "", 0, {}


def _run_one(
    item: dict,
    r1_pred: Dict[str, dict],
    disp_ang: Dict[str, dict],
    cond: str,
    prior_tbl: dict,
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
    # IDENTICAL Round-2 prompt wording across ALL 5 conditions!
    fb_msg = (
        f"Round 1 folded 3D model achieved these realized inter-residue angles on the 12 pairs:\n{echo_lines}\n\n"
        f"Revise your 3D inter-residue orientation predictions for ALL 12 requested pairs to improve accuracy against the true protein structure. Return ONLY valid JSON."
    )
    msgs = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": usr_p},
        {"role": "assistant", "content": json.dumps({"pairs": [{"i": int(k.split("_")[0]), "j": int(k.split("_")[1]), **v} for k, v in r1_pred.items()]})},
        {"role": "user", "content": fb_msg},
    ]
    ph = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    cf = CACHE_DIR / f"{cond}__{tid}__{ph}.json"
    if cf.exists():
        return json.loads(cf.read_text())

    txt, toks, meta1 = _call_sol_logged(msgs, tid, cond, ph, seed=442)
    parsed = parse_and_convert(txt, "raw_ori_only", req_pairs, prior_tbl)
    first_valid = len(parsed)
    retried = False
    if first_valid < len(req_pairs):
        retried = True
        missing = [p for p in req_pairs if p not in parsed]
        miss_str = ", ".join(f"({i},{j})" for i, j in missing)
        txt2, toks2, _ = _call_sol_logged(
            msgs + [{"role": "assistant", "content": txt}, {"role": "user", "content": f"Return ONLY valid JSON for the missing pairs: {miss_str}."}],
            tid, f"{cond}__retry", ph, seed=443,
        )
        toks += toks2
        parsed.update(parse_and_convert(txt2, "raw_ori_only", missing, prior_tbl))

    rec = {
        "target_id": tid, "cond": cond, "prompt_hash": ph,
        "returned_model": meta1.get("returned_model"),
        "provider_request_id": meta1.get("provider_request_id"),
        "utc_timestamp": meta1.get("utc_timestamp"),
        "first_pass_valid": first_valid, "post_retry_valid": len(parsed),
        "retried": retried, "total_tokens": toks,
        "displayed_angles": disp_ang,
        "parsed": {f"{i}_{j}": v for (i, j), v in parsed.items()},
    }
    cf.write_text(json.dumps(rec))
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    panels = json.loads((RES_DIR / "confirm160_blind_panels.json").read_text())
    prior_tbl = json.loads((RES_DIR / "frozen_preconfirm_prior.json").read_text())["prior_by_sep_bin"]
    tids = pd.read_csv(ROOT / "data/manifests/confirm32_subset.csv")["target_id"].tolist()
    r1_fold_list = json.loads((RES_DIR / "s4_feedback_antiecho" / "fold_out_init_r1_and_solver4x.json").read_text())
    r1_fold_map = {x["target_id"]: x["folded_angles_for_echo_controls"] for x in r1_fold_list if x["job_id"].endswith("__r1")}

    r1_preds = {}
    for tid in tids:
        matches = list((RES_DIR / "s3_orientation_assay/cache").glob(f"gpt-6.2-sol__{tid}__raw_ori_only__*.json"))
        r1_preds[tid] = json.loads(matches[0].read_text())["parsed"]

    # Deterministic derangement donor map (cyclic shift by 1 — zero self-matches)
    donor_map = {tids[k]: tids[(k + 1) % len(tids)] for k in range(len(tids))}
    conds = ["unperturbed_solver", "noise_15deg", "noise_45deg", "noise_90deg", "wrong_target_solver"]

    jobs = []
    for cond in conds:
        for tid in tids:
            req_pairs = [(int(p["i"]), int(p["j"])) for p in panels[tid]["pairs_12"]]
            disp_ang = build_displayed_angles(tid, req_pairs, r1_fold_map, donor_map[tid], cond)
            jobs.append((panels[tid], r1_preds[tid], disp_ang, cond))

    print(f"=== U3: Identical-Wording Feedback Perturbation Suite ({len(jobs)} calls on Confirm-32) ===", flush=True)
    t0 = time.time()
    recs = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_one, it, r1p, da, c, prior_tbl): (c, it["target_id"]) for it, r1p, da, c in jobs}
        for idx, fut in enumerate(as_completed(futs), 1):
            recs.append(fut.result())
            if idx % 32 == 0 or idx == len(jobs):
                vr = 100.0 * sum(r["post_retry_valid"] for r in recs) / (12.0 * len(recs))
                print(f"  [{idx:3d}/{len(jobs)}] post_retry_valid={vr:.2f}% elapsed={time.time()-t0:.1f}s", flush=True)

    # Evaluate adherence to displayed angles AND accuracy vs experimental ground truth
    gt = pd.read_csv(RES_DIR / "confirm160_ground_truth_and_baselines.csv")
    gt32 = gt[(gt["target_id"].isin(set(tids))) & (gt["gt_d"] < 20.0)].copy()

    rows = []
    for r in recs:
        tid = r["target_id"]
        cond = r["cond"]
        disp = r["displayed_angles"]
        pred = r["parsed"]
        r1p = r1_preds[tid]

        # 1. All-returned directed-theta adherence to displayed angle (<=0.5 deg copy & mean distance)
        copy_hits = copy_tot = 0
        dist_to_disp_all = []
        dist_r1_to_disp_all = []
        for pk, dv in disp.items():
            pv = pred.get(pk)
            rv = r1p.get(pk)
            if not pv:
                continue
            for ch in ("theta_ij_deg", "theta_ji_deg"):
                d_r2 = _cdist(float(pv[ch]), float(dv[ch]))
                dist_to_disp_all.append(d_r2)
                copy_tot += 1
                if d_r2 <= 0.5:
                    copy_hits += 1
                if rv:
                    dist_r1_to_disp_all.append(_cdist(float(rv[ch]), float(dv[ch])))

        # 2. Native in-range (<20 A) MAE against true experimental structure
        grp = gt32[gt32["target_id"] == tid]
        r1_gt_errs, r2_gt_errs, disp_gt_errs, r2_disp_near = [], [], [], []
        for _, g in grp.iterrows():
            pk = f"{int(g['i'])}_{int(g['j'])}"
            gt1, gt2 = float(g["gt_th_ij"]), float(g["gt_th_ji"])
            dv = disp[pk]
            disp_gt_errs.extend([_cdist(float(dv["theta_ij_deg"]), gt1), _cdist(float(dv["theta_ji_deg"]), gt2)])
            rv = r1p.get(pk)
            if rv:
                r1_gt_errs.extend([_cdist(float(rv["theta_ij_deg"]), gt1), _cdist(float(rv["theta_ji_deg"]), gt2)])
            else:
                r1_gt_errs.extend([_cdist(float(g["prior_th_ij"]), gt1), _cdist(float(g["prior_th_ji"]), gt2)])
            pv = pred.get(pk)
            if pv:
                r2_gt_errs.extend([_cdist(float(pv["theta_ij_deg"]), gt1), _cdist(float(pv["theta_ji_deg"]), gt2)])
                r2_disp_near.extend([_cdist(float(pv["theta_ij_deg"]), float(dv["theta_ij_deg"])), _cdist(float(pv["theta_ji_deg"]), float(dv["theta_ji_deg"]))])
            else:
                r2_gt_errs.extend([_cdist(float(g["prior_th_ij"]), gt1), _cdist(float(g["prior_th_ji"]), gt2)])

        rows.append({
            "cond": cond, "target_id": tid,
            "first_pass_valid": r["first_pass_valid"], "post_retry_valid": r["post_retry_valid"],
            "copy_frac_05": (copy_hits / float(copy_tot)) if copy_tot else float("nan"),
            "copy_hits": copy_hits, "copy_tot": copy_tot,
            "dist_r2_to_disp_all": float(np.mean(dist_to_disp_all)) if dist_to_disp_all else float("nan"),
            "dist_r1_to_disp_all": float(np.mean(dist_r1_to_disp_all)) if dist_r1_to_disp_all else float("nan"),
            "dist_r2_to_disp_near": float(np.mean(r2_disp_near)) if r2_disp_near else float("nan"),
            "r1_gt_mae": float(np.mean(r1_gt_errs)),
            "r2_gt_mae": float(np.mean(r2_gt_errs)),
            "disp_gt_mae": float(np.mean(disp_gt_errs)),
            "delta_gt_mae_vs_r1": float(np.mean(r2_gt_errs) - np.mean(r1_gt_errs)),
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "u3_feedback_perturb_confirm32.csv", index=False)
    for cond in conds:
        g = df[df["cond"] == cond]
        print(
            f"  {cond:20s} | copy<=0.5={100*g['copy_frac_05'].mean():5.2f}% (100%:{int((g['copy_frac_05']==1.0).sum()):2d}/32, 0%:{int((g['copy_frac_05']==0.0).sum()):2d}/32) "
            f"| |R2-disp|={g['dist_r2_to_disp_all'].mean():5.2f} (R1:{g['dist_r1_to_disp_all'].mean():5.2f}) "
            f"| disp_GT={g['disp_gt_mae'].mean():5.2f} | R2_GT={g['r2_gt_mae'].mean():5.2f} (dR1:{g['delta_gt_mae_vs_r1'].mean():+6.2f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
