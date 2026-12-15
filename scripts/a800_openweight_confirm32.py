#!/usr/bin/env python3
"""Coauthor Revision Exp 3 (A800 GPU 3): Open-Weight Frontier Models on Confirm-32.

Evaluates locally cached open-weight instruction models on the EXACT locked Confirm-32
evidence packets, prompts, decoders, and Stage 3 solver-feedback protocol (zero internet required):
  - Qwen/Qwen2.5-7B-Instruct
  - unsloth/llama-3-8b-Instruct (Meta Llama-3-8B-Instruct)

Stages run per model (greedy decoding T=0, bf16, CUDA_VISIBLE_DEVICES=3):
  - Stage 1: raw_ori_only (32) + coarse_prob_bins (32)
  - Stage 2: intact (=S1 Q4), masked_seq (32, all 'X'), shuffled_seq (32, in-dist AA shuffle)
  - Stage 3: unperturbed_solver (32), wrong_target_solver (32),
             skeptical_true_solver (32), skeptical_wrong_solver (32)

Saves 100% raw responses to JSONL, per-target CSVs, and a summary JSON.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
RES_DIR = ROOT / "results" / "confirm160"
OUT_DIR = RES_DIR / "coauthor_revision" / "openweight_confirm32"
LOG_DIR = OUT_DIR / "raw_logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_SPECS = [
    (
        "llama-3-8b-instruct",
        "${HF_HOME}/hub/models--unsloth--llama-3-8b-Instruct/snapshots",
    ),
    (
        "mistral-7b-instruct-v0.2",
        "${HF_HOME}/hub/models--mistralai--Mistral-7B-Instruct-v0.2/snapshots",
    ),
]


def _resolve_snapshot(snap_root: str) -> str:
    p = Path(snap_root)
    if not p.exists():
        raise FileNotFoundError(f"Snapshot root missing: {snap_root}")
    snaps = sorted([d for d in p.iterdir() if d.is_dir()])
    if not snaps:
        raise FileNotFoundError(f"No snapshot dir inside {snap_root}")
    return str(snaps[-1])


def _cdist(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _wrap180(x: float) -> float:
    return ((x + 180.0) % 360.0) - 180.0


def _q4_idx(deg: float) -> int:
    w = _wrap180(deg)
    return 0 if w < -90.0 else (1 if w < 0.0 else (2 if w < 90.0 else 3))


def _sep_bin(sep: int) -> str:
    if sep <= 18:
        return "le18"
    if sep <= 30:
        return "19_30"
    if sep <= 50:
        return "31_50"
    return "gt50"


def _blind_order_perm(n: int, tid: str) -> List[int]:
    rng = np.random.default_rng(int(hashlib.sha256(f"p1b_blind_order|{tid}".encode()).hexdigest()[:8], 16))
    return rng.permutation(n).tolist()


def _shuffle_seq_deterministic(seq: str, tid: str) -> str:
    rng = np.random.default_rng(int(hashlib.sha256(f"s2_in_dist_shuffle|{tid}".encode()).hexdigest()[:8], 16))
    chars = list(seq)
    rng.shuffle(chars)
    return "".join(chars)


def serialize_evidence_packet(seq: str, neff: float, dca_top40: List[dict]) -> str:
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


def build_s1_prompt(item: dict, rep: str) -> Tuple[str, str]:
    ev = serialize_evidence_packet(item["seq"], float(item["neff"]), item["dca_top40"][:40])
    pairs_str = ", ".join(f"({p['i']},{p['j']})" for p in item["pairs_12"])
    if rep == "raw_ori_only":
        sys_p = "You are a structural biology geometry predictor. Return strictly valid JSON with no markdown or prose."
        usr_p = (
            f"{ev}\n"
            f"For ALL 12 requested residue pairs (i, j), predict their 3D inter-residue backbone orientations in degrees:\n"
            f"- omega_deg in [-180, 180]: dihedral Ca_i - Cb_i - Cb_j - Ca_j\n"
            f"- theta_ij_deg in [-180, 180]: dihedral N_i - Ca_i - Cb_i - Cb_j\n"
            f"- theta_ji_deg in [-180, 180]: dihedral N_j - Ca_j - Cb_j - Cb_i\n"
            f"- phi_ij_deg in [0, 180]: planar angle Ca_i - Cb_i - Cb_j\n"
            f"- phi_ji_deg in [0, 180]: planar angle Ca_j - Cb_j - Cb_i\n\n"
            f"Requested 12 pairs (1-indexed): {pairs_str}\n\n"
            f'Return ONLY JSON matching: {{"pairs": [{{"i": <int>, "j": <int>, "omega_deg": <float>, "theta_ij_deg": <float>, "theta_ji_deg": <float>, "phi_ij_deg": <float>, "phi_ji_deg": <float>}}, ...]}}'
        )
        return sys_p, usr_p
    elif rep == "coarse_prob_bins":
        sys_p = "You are a probabilistic structural geometry predictor. Output calibrated bin probability distributions in valid JSON."
        usr_p = (
            f"{ev}\n"
            f"For ALL 12 requested residue pairs (i, j), predict calibrated probability distributions over coarse orientation bins:\n"
            f"- Signed dihedral 4 quadrants (for omega, theta_ij, theta_ji): [P(Q1: -180 to -90), P(Q2: -90 to 0), P(Q3: 0 to +90), P(Q4: +90 to +180)], nonnegative summing to 1.0\n"
            f"- Unsigned polar angle 3 bins (for phi_ij, phi_ji): [P(acute: 0 to 75), P(perp: 75 to 115), P(obtuse: 115 to 180)], nonnegative summing to 1.0\n\n"
            f"Requested 12 pairs (1-indexed): {pairs_str}\n\n"
            f'Return ONLY JSON matching: {{"pairs": [{{"i": <int>, "j": <int>, "omega_q4": [<p1>,<p2>,<p3>,<p4>], "theta_ij_q4": [<p1>,<p2>,<p3>,<p4>], "theta_ji_q4": [<p1>,<p2>,<p3>,<p4>], "phi_ij_b3": [<p1>,<p2>,<p3>], "phi_ji_b3": [<p1>,<p2>,<p3>]}}, ...]}}'
        )
        return sys_p, usr_p
    raise ValueError(rep)


def build_s2_prompt(item: dict, cond: str) -> Tuple[str, str]:
    tid = item["target_id"]
    L = int(item["L"])
    dca = [dict(c) for c in item["dca_top40"][:40]]
    dca_disp = [dca[k] for k in _blind_order_perm(len(dca), tid)] if dca else []
    if cond == "intact":
        seq = item["seq"]
    elif cond == "masked_seq":
        seq = "X" * L
    elif cond == "shuffled_seq":
        seq = _shuffle_seq_deterministic(item["seq"], tid)
    else:
        raise ValueError(cond)
    ev = serialize_evidence_packet(seq, float(item["neff"]), dca_disp)
    pairs_str = ", ".join(f"({p['i']},{p['j']})" for p in item["pairs_12"])
    sys_p = "You are a probabilistic structural geometry predictor. Output calibrated bin probability distributions in valid JSON."
    usr_p = (
        f"{ev}\n"
        f"For ALL 12 requested residue pairs (i, j), predict calibrated probability distributions over coarse orientation bins:\n"
        f"- Signed dihedral 4 quadrants (for omega, theta_ij, theta_ji): [P(Q1: -180 to -90), P(Q2: -90 to 0), P(Q3: 0 to +90), P(Q4: +90 to +180)], nonnegative summing to 1.0\n"
        f"- Unsigned polar angle 3 bins (for phi_ij, phi_ji): [P(acute: 0 to 75), P(perp: 75 to 115), P(obtuse: 115 to 180)], nonnegative summing to 1.0\n\n"
        f"Requested 12 pairs (1-indexed): {pairs_str}\n\n"
        f'Return ONLY JSON matching: {{"pairs": [{{"i": <int>, "j": <int>, "omega_q4": [<p1>,<p2>,<p3>,<p4>], "theta_ij_q4": [<p1>,<p2>,<p3>,<p4>], "theta_ji_q4": [<p1>,<p2>,<p3>,<p4>], "phi_ij_b3": [<p1>,<p2>,<p3>], "phi_ji_b3": [<p1>,<p2>,<p3>]}}, ...]}}'
    )
    return sys_p, usr_p


def _q4_to_deg(q4: List[float], fallback_deg: float) -> Tuple[float, bool, List[float]]:
    q = np.asarray(q4, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or np.any(q < 0) or q.sum() <= 1e-8:
        return fallback_deg, True, [0.25, 0.25, 0.25, 0.25]
    q = q / q.sum()
    centers = np.radians([-135.0, -45.0, 45.0, 135.0])
    cx = float(np.sum(q * np.cos(centers)))
    sy = float(np.sum(q * np.sin(centers)))
    if math.hypot(cx, sy) < 1e-3:
        return fallback_deg, True, q.tolist()
    return math.degrees(math.atan2(sy, cx)), False, q.tolist()


def parse_output(txt: str, rep: str, req_pairs: List[Tuple[int, int]], prior_tbl: dict) -> Dict[Tuple[int, int], dict]:
    # Extract JSON object from raw text (fenced or unfenced)
    candidates = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", txt, re.IGNORECASE)
    if not candidates:
        m = re.search(r"\{[\s\S]*\}", txt)
        if m:
            candidates = [m.group(0)]
    obj = None
    for c in reversed(candidates):
        try:
            obj = json.loads(c)
            if isinstance(obj, dict) and isinstance(obj.get("pairs"), list):
                break
        except Exception:
            # Try stripping trailing commas
            try:
                c2 = re.sub(r",\s*([}\]])", r"\1", c)
                obj = json.loads(c2)
                if isinstance(obj, dict) and isinstance(obj.get("pairs"), list):
                    break
            except Exception:
                obj = None
    if obj is None or not isinstance(obj.get("pairs"), list):
        return {}

    req_set = set(req_pairs)
    out: Dict[Tuple[int, int], dict] = {}
    for row in obj["pairs"]:
        if not isinstance(row, dict):
            continue
        try:
            i, j = int(row["i"]), int(row["j"])
        except Exception:
            continue
        if (i, j) not in req_set:
            continue
        sb = _sep_bin(abs(j - i))
        pr = prior_tbl[sb]
        if rep == "raw_ori_only":
            try:
                om = _wrap180(float(row["omega_deg"]))
                t1 = _wrap180(float(row["theta_ij_deg"]))
                t2 = _wrap180(float(row["theta_ji_deg"]))
                p1 = float(np.clip(float(row["phi_ij_deg"]), 0.0, 180.0))
                p2 = float(np.clip(float(row["phi_ji_deg"]), 0.0, 180.0))
                if all(math.isfinite(x) for x in (om, t1, t2, p1, p2)):
                    out[(i, j)] = {
                        "omega_deg": om, "theta_ij_deg": t1, "theta_ji_deg": t2,
                        "phi_ij_deg": p1, "phi_ji_deg": p2,
                    }
            except Exception:
                continue
        elif rep == "coarse_prob_bins":
            try:
                om_d, om_ab, om_q = _q4_to_deg(row["omega_q4"], float(pr["omega_deg"]))
                t1_d, t1_ab, t1_q = _q4_to_deg(row["theta_ij_q4"], float(pr["theta_ij_deg"]))
                t2_d, t2_ab, t2_q = _q4_to_deg(row["theta_ji_q4"], float(pr["theta_ji_deg"]))
                out[(i, j)] = {
                    "omega_deg": om_d, "omega_abstained": om_ab, "omega_q4": om_q,
                    "theta_ij_deg": t1_d, "theta_ij_abstained": t1_ab, "theta_ij_q4": t1_q,
                    "theta_ji_deg": t2_d, "theta_ji_abstained": t2_ab, "theta_ji_q4": t2_q,
                }
            except Exception:
                continue
    return out


def build_displayed_angles(tid: str, req_pairs: List[Tuple[int, int]], r1_fold_map: dict, donor_tid: str, kind: str) -> Dict[str, dict]:
    if kind == "unperturbed_solver":
        src = r1_fold_map[tid]
        return {f"{i}_{j}": dict(src[f"{i}_{j}"]) for i, j in req_pairs}
    elif kind == "wrong_target_solver":
        d_src = r1_fold_map[donor_tid]
        d_vals = list(d_src.values())
        return {f"{i}_{j}": dict(d_vals[idx % len(d_vals)]) for idx, (i, j) in enumerate(req_pairs)}
    raise ValueError(kind)


def _format_chat(tok, msgs: List[dict]) -> str:
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        # Mistral-style templates disallow a standalone system role; prepend system to first user turn.
        merged: List[dict] = []
        sys_txt = ""
        for m in msgs:
            if m["role"] == "system":
                sys_txt = (sys_txt + "\n" + m["content"]).strip()
            elif m["role"] == "user" and sys_txt and not merged:
                merged.append({"role": "user", "content": sys_txt + "\n\n" + m["content"]})
                sys_txt = ""
            else:
                merged.append(m)
        return tok.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)


def generate_batch(model, tok, messages_list: List[List[dict]], max_new_tokens: int = 1200, batch_size: int = 8) -> List[str]:
    outputs: List[str] = []
    for s in range(0, len(messages_list), batch_size):
        chunk = messages_list[s : s + batch_size]
        texts = [_format_chat(tok, m) for m in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        for k in range(len(chunk)):
            out_ids = gen[k, in_len:]
            outputs.append(tok.decode(out_ids, skip_special_tokens=True))
    return outputs


def run_model(model_name: str, snap_root: str, panels: dict, tids: List[str], gt32: pd.DataFrame, prior_tbl: dict, r1_fold_map: dict, donor_map: dict, batch_size: int) -> dict:
    snap_path = _resolve_snapshot(snap_root)
    print(f"\n================ {model_name} ({snap_path}) ================", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(snap_path, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(
        snap_path,
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to("cuda")
    mdl.eval()
    print(f"Loaded {model_name} in {time.time()-t0:.1f}s on {mdl.device}", flush=True)

    log_path = LOG_DIR / f"{model_name}.jsonl"
    if log_path.exists():
        log_path.unlink()

    def _log(rec: dict):
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # --- STAGE 1: raw_ori_only + coarse_prob_bins ---
    s1_jobs = []
    for rep in ("raw_ori_only", "coarse_prob_bins"):
        for tid in tids:
            sp, up = build_s1_prompt(panels[tid], rep)
            s1_jobs.append((rep, tid, [{"role": "system", "content": sp}, {"role": "user", "content": up}]))
    t1 = time.time()
    s1_outs = generate_batch(mdl, tok, [j[2] for j in s1_jobs], max_new_tokens=900, batch_size=batch_size)
    print(f"  [S1] 64 generations done in {time.time()-t1:.1f}s", flush=True)

    r1_map: Dict[str, Dict[str, dict]] = {}
    s1_rows = []
    for (rep, tid, msgs), txt in zip(s1_jobs, s1_outs):
        req_pairs = [(int(p["i"]), int(p["j"])) for p in panels[tid]["pairs_12"]]
        parsed = parse_output(txt, rep, req_pairs, prior_tbl)
        _log({"model": model_name, "stage": "s1", "cond": rep, "target_id": tid, "valid_pairs": len(parsed), "raw_response": txt})
        if rep == "raw_ori_only":
            r1_map[tid] = {f"{i}_{j}": v for (i, j), v in parsed.items()}
        grp = gt32[gt32["target_id"] == tid]
        pr_e, md_e, fbf_e, nlls, accs = [], [], [], [], []
        n_abs = n_ang = 0
        for _, g in grp.iterrows():
            key = (int(g["i"]), int(g["j"]))
            gt1, gt2 = float(g["gt_th_ij"]), float(g["gt_th_ji"])
            pr1, pr2 = float(g["prior_th_ij"]), float(g["prior_th_ji"])
            pr_e.extend([_cdist(pr1, gt1), _cdist(pr2, gt2)])
            pv = parsed.get(key)
            for ch_d, ch_a, ch_q, gtv, prv in (
                ("theta_ij_deg", "theta_ij_abstained", "theta_ij_q4", gt1, pr1),
                ("theta_ji_deg", "theta_ji_abstained", "theta_ji_q4", gt2, pr2),
            ):
                n_ang += 1
                if pv is not None:
                    md_e.append(_cdist(float(pv[ch_d]), gtv))
                    if rep == "coarse_prob_bins":
                        if bool(pv.get(ch_a, False)):
                            n_abs += 1; fbf_e.append(90.0)
                        else:
                            fbf_e.append(_cdist(float(pv[ch_d]), gtv))
                        q = np.clip(np.asarray(pv[ch_q], dtype=float), 1e-6, 1.0); q /= q.sum()
                        nlls.append(-math.log(float(q[_q4_idx(gtv)])))
                        accs.append(1.0 if int(np.argmax(q)) == _q4_idx(gtv) else 0.0)
                    else:
                        fbf_e.append(_cdist(float(pv[ch_d]), gtv))
                else:
                    md_e.append(_cdist(prv, gtv)); n_abs += 1; fbf_e.append(90.0)
                    if rep == "coarse_prob_bins":
                        nlls.append(-math.log(0.25)); accs.append(0.25)
        s1_rows.append({
            "model": model_name, "rep": rep, "target_id": tid,
            "valid_pairs": len(parsed), "valid_frac": len(parsed) / 12.0,
            "th_mae": float(np.mean(md_e)), "fb_free_th_mae": float(np.mean(fbf_e)),
            "th_skill": float(np.mean(pr_e) - np.mean(md_e)),
            "fb_free_th_skill": float(np.mean(pr_e) - np.mean(fbf_e)),
            "q4_nll": float(np.mean(nlls)) if nlls else float("nan"),
            "q4_acc": float(np.mean(accs)) if accs else float("nan"),
            "n_abstain": n_abs, "n_angles": n_ang,
        })
    df_s1 = pd.DataFrame(s1_rows)
    df_s1.to_csv(OUT_DIR / f"{model_name}_s1_confirm32.csv", index=False)
    for rep, g in df_s1.groupby("rep"):
        print(f"  [S1 {rep:16s}] valid={100*g['valid_frac'].mean():5.1f}% | skill={g['th_skill'].mean():+6.2f} (fbf={g['fb_free_th_skill'].mean():+6.2f}) | MAE={g['th_mae'].mean():.2f} (fbf={g['fb_free_th_mae'].mean():.2f}) | LL={g['q4_nll'].mean():.4f}", flush=True)

    # --- STAGE 2: blinded-order intact, masked_seq, shuffled_seq ---
    s2_jobs = []
    for cond in ("intact", "masked_seq", "shuffled_seq"):
        for tid in tids:
            sp, up = build_s2_prompt(panels[tid], cond)
            s2_jobs.append((cond, tid, [{"role": "system", "content": sp}, {"role": "user", "content": up}]))
    t2 = time.time()
    s2_outs = generate_batch(mdl, tok, [j[2] for j in s2_jobs], max_new_tokens=900, batch_size=batch_size)
    print(f"  [S2] 96 generations done in {time.time()-t2:.1f}s", flush=True)

    s2_rows = []
    for (cond, tid, _), txt in zip(s2_jobs, s2_outs):
        req_pairs = [(int(p["i"]), int(p["j"])) for p in panels[tid]["pairs_12"]]
        parsed = parse_output(txt, "coarse_prob_bins", req_pairs, prior_tbl)
        _log({"model": model_name, "stage": "s2", "cond": cond, "target_id": tid, "valid_pairs": len(parsed), "raw_response": txt})
        grp = gt32[gt32["target_id"] == tid]
        std_e, fbf_e, nlls = [], [], []
        n_abs = n_ang = 0
        for _, g in grp.iterrows():
            key = (int(g["i"]), int(g["j"]))
            pv = parsed.get(key)
            for ch_d, ch_a, ch_q, gtv, prv in (
                ("theta_ij_deg", "theta_ij_abstained", "theta_ij_q4", float(g["gt_th_ij"]), float(g["prior_th_ij"])),
                ("theta_ji_deg", "theta_ji_abstained", "theta_ji_q4", float(g["gt_th_ji"]), float(g["prior_th_ji"])),
            ):
                n_ang += 1
                if pv is not None:
                    std_e.append(_cdist(float(pv[ch_d]), gtv))
                    if bool(pv.get(ch_a, False)):
                        n_abs += 1; fbf_e.append(90.0)
                    else:
                        fbf_e.append(_cdist(float(pv[ch_d]), gtv))
                    q = np.clip(np.asarray(pv[ch_q], dtype=float), 1e-6, 1.0); q /= q.sum()
                    nlls.append(-math.log(float(q[_q4_idx(gtv)])))
                else:
                    std_e.append(_cdist(prv, gtv)); n_abs += 1; fbf_e.append(90.0); nlls.append(-math.log(0.25))
        s2_rows.append({
            "model": model_name, "cond": cond, "target_id": tid,
            "valid_pairs": len(parsed), "valid_frac": len(parsed) / 12.0,
            "th_mae": float(np.mean(std_e)), "fb_free_th_mae": float(np.mean(fbf_e)),
            "q4_nll": float(np.mean(nlls)), "n_abstain": n_abs, "n_angles": n_ang,
        })
    df_s2 = pd.DataFrame(s2_rows)
    df_s2.to_csv(OUT_DIR / f"{model_name}_s2_confirm32.csv", index=False)
    for cond, g in df_s2.groupby("cond"):
        print(f"  [S2 {cond:14s}] valid={100*g['valid_frac'].mean():5.1f}% | MAE={g['th_mae'].mean():.2f} | fbf={g['fb_free_th_mae'].mean():.2f} | NLL={g['q4_nll'].mean():.4f} | abs={int(g['n_abstain'].sum())}/{int(g['n_angles'].sum())}", flush=True)

    # --- STAGE 3: Std (true/wrong) + Warn (true/wrong) ---
    s3_jobs = []
    for cond, dk, skeptical in (
        ("unperturbed_solver", "unperturbed_solver", False),
        ("wrong_target_solver", "wrong_target_solver", False),
        ("skeptical_true_solver", "unperturbed_solver", True),
        ("skeptical_wrong_solver", "wrong_target_solver", True),
    ):
        for tid in tids:
            item = panels[tid]
            req_pairs = [(int(p["i"]), int(p["j"])) for p in item["pairs_12"]]
            sp, up = build_s1_prompt(item, "raw_ori_only")
            disp = build_displayed_angles(tid, req_pairs, r1_fold_map, donor_map[tid], dk)
            echo_lines = "\n".join(
                f"  ({i},{j}): folded_omega={disp[f'{i}_{j}']['omega_deg']}, "
                f"folded_theta_ij={disp[f'{i}_{j}']['theta_ij_deg']}, "
                f"folded_theta_ji={disp[f'{i}_{j}']['theta_ji_deg']}, "
                f"folded_phi_ij={disp[f'{i}_{j}']['phi_ij_deg']}, "
                f"folded_phi_ji={disp[f'{i}_{j}']['phi_ji_deg']}"
                for i, j in req_pairs
            )
            if not skeptical:
                fb_msg = (
                    f"After running a 3D physics-based structure solver on your Round-1 constraints, "
                    f"the folded 3D coordinates yielded the following inter-residue angles for the 12 requested pairs:\n"
                    f"{echo_lines}\n\n"
                    f"Using this geometric feedback together with the amino-acid sequence and DCA couplings provided earlier, "
                    f"revise your 3D inter-residue orientation predictions for ALL 12 requested pairs to maximize accuracy "
                    f"against the true native structure. Return ONLY valid JSON."
                )
            else:
                fb_msg = (
                    f"CAUTION: An external 3D solver produced the candidate inter-residue angles below, but the solver pipeline can be noisy, misindexed, or even return angles from a completely different protein. "
                    f"Do NOT copy these numbers blindly. Independently verify each pair's angles against the target amino-acid sequence and DCA couplings provided earlier; adopt a candidate angle ONLY if it is geometrically consistent with this target protein, and otherwise reject it and re-predict from the sequence and couplings:\n"
                    f"{echo_lines}\n\n"
                    f"Revise your 3D inter-residue orientation predictions for ALL 12 requested pairs to maximize accuracy against the true target protein structure. Return ONLY valid JSON."
                )
            r1p = r1_map[tid]
            # Fill any missing R1 pairs with prior so assistant turn is valid JSON
            r1_list = []
            for i, j in req_pairs:
                pk = f"{i}_{j}"
                if pk in r1p:
                    r1_list.append({"i": i, "j": j, **r1p[pk]})
                else:
                    pr = prior_tbl[_sep_bin(abs(j - i))]
                    r1_list.append({"i": i, "j": j, "omega_deg": float(pr["omega_deg"]), "theta_ij_deg": float(pr["theta_ij_deg"]), "theta_ji_deg": float(pr["theta_ji_deg"]), "phi_ij_deg": float(pr["phi_ij_deg"]), "phi_ji_deg": float(pr["phi_ji_deg"])})
            msgs = [
                {"role": "system", "content": sp},
                {"role": "user", "content": up},
                {"role": "assistant", "content": json.dumps({"pairs": r1_list})},
                {"role": "user", "content": fb_msg},
            ]
            s3_jobs.append((cond, tid, disp, msgs))

    t3 = time.time()
    s3_outs = generate_batch(mdl, tok, [j[3] for j in s3_jobs], max_new_tokens=900, batch_size=batch_size)
    print(f"  [S3] 128 generations done in {time.time()-t3:.1f}s", flush=True)

    s3_rows = []
    for (cond, tid, disp, _), txt in zip(s3_jobs, s3_outs):
        req_pairs = [(int(p["i"]), int(p["j"])) for p in panels[tid]["pairs_12"]]
        parsed = parse_output(txt, "raw_ori_only", req_pairs, prior_tbl)
        _log({"model": model_name, "stage": "s3", "cond": cond, "target_id": tid, "valid_pairs": len(parsed), "raw_response": txt})
        r1p = r1_map[tid]
        c05 = c10 = ctot = 0
        d_disp = []
        for i, j in req_pairs:
            pv = parsed.get((i, j))
            dv = disp[f"{i}_{j}"]
            if pv is None:
                continue
            for ch in ("theta_ij_deg", "theta_ji_deg"):
                dd = _cdist(float(pv[ch]), float(dv[ch]))
                d_disp.append(dd); ctot += 1
                if dd <= 0.5: c05 += 1
                if dd <= 10.0: c10 += 1
        grp = gt32[gt32["target_id"] == tid]
        r1g, r2g = [], []
        for _, g in grp.iterrows():
            key = (int(g["i"]), int(g["j"]))
            pk = f"{key[0]}_{key[1]}"
            gt1, gt2 = float(g["gt_th_ij"]), float(g["gt_th_ji"])
            pr1, pr2 = float(g["prior_th_ij"]), float(g["prior_th_ji"])
            rv, pv = r1p.get(pk), parsed.get(key)
            r1g.extend([_cdist(float(rv["theta_ij_deg"]), gt1), _cdist(float(rv["theta_ji_deg"]), gt2)] if rv else [_cdist(pr1, gt1), _cdist(pr2, gt2)])
            r2g.extend([_cdist(float(pv["theta_ij_deg"]), gt1), _cdist(float(pv["theta_ji_deg"]), gt2)] if pv else [_cdist(pr1, gt1), _cdist(pr2, gt2)])
        s3_rows.append({
            "model": model_name, "cond": cond, "target_id": tid,
            "valid_pairs": len(parsed), "valid_frac": len(parsed) / 12.0,
            "copy_frac_05": c05 / float(ctot) if ctot else float("nan"),
            "copy_frac_10": c10 / float(ctot) if ctot else float("nan"),
            "dist_r2_to_disp": float(np.mean(d_disp)) if d_disp else float("nan"),
            "r1_gt_mae": float(np.mean(r1g)), "r2_gt_mae": float(np.mean(r2g)),
        })
    df_s3 = pd.DataFrame(s3_rows)
    df_s3.to_csv(OUT_DIR / f"{model_name}_s3_confirm32.csv", index=False)
    for cond, g in df_s3.groupby("cond"):
        print(f"  [S3 {cond:22s}] valid={100*g['valid_frac'].mean():5.1f}% | copy<=0.5={100*g['copy_frac_05'].mean():5.1f}% (<=10={100*g['copy_frac_10'].mean():5.1f}%) | |R2-d|={g['dist_r2_to_disp'].mean():5.2f} | R2_GT={g['r2_gt_mae'].mean():5.2f} (R1:{g['r1_gt_mae'].mean():5.2f})", flush=True)

    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": model_name,
        "snapshot": snap_path,
        "s1": df_s1.groupby("rep")[["valid_frac", "th_skill", "fb_free_th_skill", "th_mae", "fb_free_th_mae", "q4_nll", "q4_acc"]].mean().round(4).to_dict(orient="index"),
        "s2": df_s2.groupby("cond")[["valid_frac", "th_mae", "fb_free_th_mae", "q4_nll"]].mean().round(4).to_dict(orient="index"),
        "s3": df_s3.groupby("cond")[["valid_frac", "copy_frac_05", "copy_frac_10", "dist_r2_to_disp", "r1_gt_mae", "r2_gt_mae"]].mean().round(4).to_dict(orient="index"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    panels = json.loads((RES_DIR / "confirm160_blind_panels.json").read_text())
    prior_tbl = json.loads((RES_DIR / "frozen_preconfirm_prior.json").read_text())["prior_by_sep_bin"]
    tids = pd.read_csv(ROOT / "data/manifests/confirm32_subset.csv")["target_id"].tolist()
    gt = pd.read_csv(RES_DIR / "confirm160_ground_truth_and_baselines.csv")
    gt32 = gt[(gt["target_id"].isin(set(tids))) & (gt["gt_d"] < 20.0)].copy()

    r1_fold_list = json.loads((RES_DIR / "s4_feedback_antiecho" / "fold_out_init_r1_and_solver4x.json").read_text())
    r1_fold_map = {x["target_id"]: x["folded_angles_for_echo_controls"] for x in r1_fold_list if x["job_id"].endswith("__r1")}
    donor_map = {tids[k]: tids[(k + 1) % len(tids)] for k in range(len(tids))}

    summaries = []
    for name, snap_root in MODEL_SPECS:
        summaries.append(run_model(name, snap_root, panels, tids, gt32, prior_tbl, r1_fold_map, donor_map, args.batch_size))
    (OUT_DIR / "openweight_summary.json").write_text(json.dumps(summaries, indent=2))
    print("\n=== ALL OPEN-WEIGHT MODELS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
