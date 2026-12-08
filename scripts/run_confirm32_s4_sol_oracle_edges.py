#!/usr/bin/env python3
"""Stage S4 Pillar 4 Helper: Query `gpt-6.2-sol` for ALL `oracle_1.0L` Intervention Edges on Confirm-32.

Batches 20 edges per call (with 1 schema retry + frozen pre-Confirm prior fallback logged explicitly
if any single edge still fails after retry) so `actual_sol` covers 100% of every Confirm-32 target's
`oracle_1.0L` intervention edges!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from llmfold.trifold.prereg_lock import verify_preregistration_lock
from run_confirm160_s3_orientation_assay import parse_and_convert, sep_bin_name

RES_DIR = ROOT / "results" / "confirm160"
PANELS_PATH = RES_DIR / "confirm160_blind_panels.json"
PRIOR_PATH = RES_DIR / "frozen_preconfirm_prior.json"
OUT_DIR = RES_DIR / "s4_oracle1L_sensitivity"
CACHE_DIR = OUT_DIR / "sol_edge_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _call_sol(messages: List[dict], seed: int = 42) -> Tuple[str, int]:
    payload = json.dumps({
        "model": "gpt-6.2-sol", "messages": messages, "temperature": 0.0, "max_tokens": 4500, "seed": seed,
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


def _query_chunk(item: dict, chunk_idx: int, chunk_pairs: List[Tuple[int, int]], prior_tbl: dict) -> dict:
    tid = item["target_id"]
    pairs_str = ", ".join(f"({i},{j})" for i, j in chunk_pairs)
    sys_p = "You are a structural biology geometry predictor. Predict ONLY 3D inter-residue orientations in valid JSON."
    usr_p = (
        f"{item['evidence_packet_text']}\n"
        f"Predict trRosetta 3D orientations (omega_deg, theta_ij_deg, theta_ji_deg in [-180,180]; phi_ij_deg, phi_ji_deg in [0,180]) "
        f"for ALL {len(chunk_pairs)} requested pairs: {pairs_str}\n\n"
        f'Return ONLY JSON: {{"pairs": [{{"i": <int>, "j": <int>, "omega_deg": <float>, "theta_ij_deg": <float>, "theta_ji_deg": <float>, "phi_ij_deg": <float>, "phi_ji_deg": <float>}}, ...]}}'
    )
    ph = hashlib.sha256((sys_p + usr_p).encode()).hexdigest()[:12]
    cf = CACHE_DIR / f"{tid}__ch{chunk_idx:02d}__{ph}.json"
    if cf.exists():
        return json.loads(cf.read_text())

    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    txt, toks = _call_sol(msgs, seed=42 + chunk_idx)
    parsed = parse_and_convert(txt, "raw_ori_only", chunk_pairs, prior_tbl)
    if len(parsed) < len(chunk_pairs):
        miss = [p for p in chunk_pairs if p not in parsed]
        mstr = ", ".join(f"({i},{j})" for i, j in miss)
        txt2, toks2 = _call_sol(
            msgs + [{"role": "assistant", "content": txt}, {"role": "user", "content": f"Return ONLY valid JSON for the missing pairs: {mstr}."}],
            seed=142 + chunk_idx,
        )
        toks += toks2
        parsed.update(parse_and_convert(txt2, "raw_ori_only", miss, prior_tbl))

    n_valid = len(parsed)
    for k in list(parsed.keys()):
        parsed[k]["source"] = "sol"
        parsed[k]["prior_fallback"] = False
    n_missing = 0
    for i1, j1 in chunk_pairs:
        if (i1, j1) not in parsed:
            pr = prior_tbl[sep_bin_name(j1 - i1)]
            parsed[(i1, j1)] = {
                "omega_deg": pr["omega_deg"], "theta_ij_deg": pr["theta_ij_deg"],
                "theta_ji_deg": pr["theta_ji_deg"], "phi_ij_deg": pr["phi_ij_deg"],
                "phi_ji_deg": pr["phi_ji_deg"], "source": "prior_imputed", "prior_fallback": True,
            }
            n_missing += 1

    rec = {
        "target_id": tid, "chunk_idx": chunk_idx, "n_req": len(chunk_pairs),
        "n_valid_sol": n_valid, "n_prior_fallback": n_missing, "tokens": toks,
        "parsed": {f"{i}_{j}": v for (i, j), v in parsed.items()},
    }
    cf.write_text(json.dumps(rec))
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-prereg-sha256", required=True)
    parser.add_argument("--edges-json", default=str(OUT_DIR / "confirm32_oracle1L_edges.json"))
    parser.add_argument("--chunk-size", type=int, default=20)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    verify_preregistration_lock(args.confirm_prereg_sha256)
    panels = json.loads(PANELS_PATH.read_text())
    prior_tbl = json.loads(PRIOR_PATH.read_text())["prior_by_sep_bin"]
    edge_cat = json.loads(Path(args.edges_json).read_text())

    tasks = []
    for tid, elist in sorted(edge_cat.items()):
        pairs = [(int(i), int(j)) for i, j in elist]
        for cidx, s0 in enumerate(range(0, len(pairs), args.chunk_size)):
            tasks.append((panels[tid], cidx, pairs[s0 : s0 + args.chunk_size]))

    print(f"=== S4 Pillar 4: Querying gpt-6.2-sol for {sum(len(v) for v in edge_cat.values())} oracle_1.0L edges ({len(tasks)} calls) ===", flush=True)
    merged: Dict[str, Dict[str, dict]] = {tid: {} for tid in edge_cat}
    tot_req, tot_val, tot_fb = 0, 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_query_chunk, it, cidx, ch, prior_tbl) for (it, cidx, ch) in tasks]
        for fut in as_completed(futs):
            rec = fut.result()
            merged[rec["target_id"]].update(rec["parsed"])
            tot_req += rec["n_req"]; tot_val += rec["n_valid_sol"]; tot_fb += rec["n_prior_fallback"]

    out_path = OUT_DIR / "confirm32_sol_oracle1L_preds.json"
    out_path.write_text(json.dumps(merged))
    print(f"[S4 Sol Oracle Edges DONE] valid={tot_val}/{tot_req} ({100*tot_val/max(1,tot_req):.1f}%), prior_fallback={tot_fb} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
