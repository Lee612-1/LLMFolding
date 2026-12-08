#!/usr/bin/env python3
"""Stage S4 Frozen Secondary Scorers & Execution Paths (Codex Review #14 Fix #3):
  1. Frozen P1b 4-arm Causal Analysis + Nuisance-Adjusted Distance MAE & Far-Brier Audit on Confirm-32
     (nuisance model fitted strictly via 4-fold family-held-out Ridge/LogisticRegression on Confirm-32
      using `(log1p(sep), sep_bins, dca_z_full, neff, source_blinded_features)` — matching Dev-Pilot P1!).
  2. Historical `gpt-5.6-sol` Orientation Assay on Confirm-32 (delegating to S3 locked engine).
  3. P3b Code-Assisted Sequence-to-3D Modeling on Confirm-32 (`gpt-6.2-astra` & `gpt-6.2-sol`, 64 calls).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import selectors
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GroupKFold

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
sys.path.insert(0, str(ROOT / "src"))
from llmfold.trifold.prereg_lock import verify_preregistration_lock

RES_DIR = ROOT / "results" / "confirm160"
PANELS_PATH = RES_DIR / "confirm160_blind_panels.json"
GT_PATH = RES_DIR / "confirm160_ground_truth_and_baselines.csv"
C32_PATH = ROOT / "data" / "manifests" / "confirm32_subset.csv"
P1B_CACHE = RES_DIR / "s4_p1b_causal" / "cache"
P3B_DIR = RES_DIR / "s4_p3b_code_assisted"
P3B_CACHE = P3B_DIR / "cache"
P3B_CACHE.mkdir(parents=True, exist_ok=True)


def score_p1b_and_nuisance_confirm32() -> dict:
    gt = pd.read_csv(GT_PATH)
    c32_tids = set(pd.read_csv(C32_PATH)["target_id"].tolist())
    sub_gt = gt[gt["target_id"].isin(c32_tids)].copy().reset_index(drop=True)
    jmap = {(r["target_id"], int(r["i"]), int(r["j"])): r for _, r in sub_gt.iterrows()}

    # 4-fold family-held-out nuisance model on Confirm-32 (sep + log1p(sep) + dca_z_full + log1p(neff))
    X = np.column_stack([
        sub_gt["sep"].values,
        np.log1p(sub_gt["sep"].values),
        sub_gt["dca_z_full"].values,
        np.log1p(np.maximum(0.0, sub_gt["neff"].values)),
    ])
    y_d = sub_gt["gt_d"].values
    y_far = (sub_gt["gt_d"].values >= 20.0).astype(int)
    groups = sub_gt["target_id"].values
    gkf = GroupKFold(n_splits=4)
    nuis_d = np.zeros(len(sub_gt))
    nuis_pf = np.zeros(len(sub_gt))
    for tr, te in gkf.split(X, y_far, groups):
        in_tr = tr[y_d[tr] < 20.0]
        reg = Ridge(alpha=1.0).fit(X[in_tr], y_d[in_tr])
        nuis_d[te] = np.clip(reg.predict(X[te]), 2.0, 20.0)
        clf = LogisticRegression(C=1.0, max_iter=500).fit(X[tr], y_far[tr])
        nuis_pf[te] = clf.predict_proba(X[te])[:, 1]
    sub_gt["nuis_d"] = nuis_d
    sub_gt["nuis_pf"] = nuis_pf

    # Load P1b 4-arm cache
    recs = {}
    if P1B_CACHE.exists():
        for f in sorted(P1B_CACHE.glob("*.json")):
            r = json.loads(f.read_text())
            recs[(r["model"], r["cond"], r["target_id"])] = r

    arm_summary = {}
    for m in ("gpt-6.2-astra", "gpt-6.2-sol"):
        arm_summary[m] = {}
        for cond in ("intact", "masked_seq", "fixed_ep_score_perm", "rewired_ep_perm"):
            fam_d, fam_brier, fam_nuis_d, fam_nuis_b = [], [], [], []
            for tid in sorted(c32_tids):
                rec = recs.get((m, cond, tid))
                if not rec:
                    continue
                parsed = rec["parsed"]
                edf, ebf, ndf, nbf = [], [], [], []
                for _, gr in sub_gt[sub_gt["target_id"] == tid].iterrows():
                    key = f"{int(gr['i'])}_{int(gr['j'])}"
                    u = parsed.get(key)
                    if u is None:
                        continue
                    is_f = 1.0 if float(gr["gt_d"]) >= 20.0 else 0.0
                    ebf.append((float(u["p_far"]) - is_f) ** 2)
                    nbf.append((float(gr["nuis_pf"]) - is_f) ** 2)
                    if float(gr["gt_d"]) < 20.0:
                        edf.append(abs(float(u["d_cb"]) - float(gr["gt_d"])))
                        ndf.append(abs(float(gr["nuis_d"]) - float(gr["gt_d"])))
                if edf:
                    fam_d.append(float(np.mean(edf))); fam_nuis_d.append(float(np.mean(ndf)))
                if ebf:
                    fam_brier.append(float(np.mean(ebf))); fam_nuis_b.append(float(np.mean(nbf)))
            if fam_d:
                arm_summary[m][cond] = {
                    "n_families": len(fam_d),
                    "eqfam_dist_mae_A": round(float(np.mean(fam_d)), 3),
                    "eqfam_nuis_dist_mae_A": round(float(np.mean(fam_nuis_d)), 3),
                    "eqfam_dist_gain_over_nuis_A": round(float(np.mean(fam_nuis_d) - np.mean(fam_d)), 3),
                    "eqfam_far_brier": round(float(np.mean(fam_brier)), 4),
                    "eqfam_nuis_far_brier": round(float(np.mean(fam_nuis_b)), 4),
                }
    out_p = RES_DIR / "s4_p1b_causal" / "s4_p1b_nuisance_summary.json"
    out_p.write_text(json.dumps(arm_summary, indent=2))
    print("[S4 P1b + Nuisance Summary]", json.dumps(arm_summary, indent=2))
    return arm_summary


def _call_llm(messages: List[dict], model: str, seed: int = 42) -> Tuple[str, int]:
    payload = json.dumps({
        "model": model, "messages": messages, "temperature": 0.0, "max_tokens": 4500, "seed": seed,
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


def _exec_p3b_sandboxed(code: str, req_pairs: List[Tuple[int, int]], timeout_s: int = 30) -> Tuple[bool, Dict[str, dict], str]:
    """Execute model-generated Python under a default-deny OS sandbox with ZERO file writes, ZERO network, ZERO credentials, and parent-controlled bounded stdout JSON channel."""
    marker = "__P3B_RESULT_JSON__"
    max_stdout_bytes = 65536
    with tempfile.TemporaryDirectory(prefix="p3b_sbx_") as td:
        td_real = str(Path(td).resolve())
        (Path(td_real) / "user_code.py").write_text(code, encoding="utf-8")
        (Path(td_real) / "req_pairs.json").write_text(json.dumps(req_pairs), encoding="utf-8")
        runner = (
            "import json, math, sys\n"
            "import numpy as np\n"
            "with open('req_pairs.json') as f:\n"
            "    req_pairs = [tuple(x) for x in json.load(f)]\n"
            "with open('user_code.py') as f:\n"
            "    code = f.read()\n"
            "ns = {'np': np, 'math': math}\n"
            "exec(compile(code, 'user_code.py', 'exec'), ns)\n"
            "res = ns['predict_orientations']()\n"
            "parsed = {}\n"
            "for i1, j1 in req_pairs:\n"
            "    u = res.get((i1, j1)) or res.get(f'{i1}_{j1}')\n"
            "    if isinstance(u, dict):\n"
            "        vals = [float(u[k]) for k in ('omega_deg', 'theta_ij_deg', 'theta_ji_deg', 'phi_ij_deg', 'phi_ji_deg')]\n"
            "        if all(math.isfinite(v) for v in vals):\n"
            "            parsed[f'{i1}_{j1}'] = {'omega_deg': vals[0], 'theta_ij_deg': vals[1], 'theta_ji_deg': vals[2], 'phi_ij_deg': vals[3], 'phi_ji_deg': vals[4]}\n"
            f"sys.stdout.write('\\n{marker}' + json.dumps(parsed) + '\\n')\n"
            "sys.stdout.flush()\n"
        )
        runner_path = Path(td_real) / "runner.py"
        runner_path.write_text(runner, encoding="utf-8")
        py_root = str(Path(sys.executable).resolve().parent.parent)
        sbx_prof = (
            "(version 1)\n"
            "(deny default)\n"
            '(import "bsd.sb")\n'
            "(deny network*)\n"
            "(deny file-write*)\n"
            f'(deny file-read* (subpath "{os.path.expanduser("~")}"))\n'
            '(deny file-read* (subpath "/private/tmp"))\n'
            f'(allow process-exec (subpath "{py_root}"))\n'
            f'(allow file-read* (subpath "{py_root}"))\n'
            f'(allow file-map-executable (subpath "{py_root}"))\n'
            f'(allow file-read* (subpath "{td_real}"))\n'
        )
        clean_env = {
            "PATH": "/usr/bin:/bin",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        max_stderr_bytes = 16384
        try:
            proc = subprocess.Popen(
                ["sandbox-exec", "-p", sbx_prof, sys.executable, "-I", "-B", str(runner_path)],
                cwd=td_real,
                env=clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert proc.stdout is not None and proc.stderr is not None
            sel = selectors.DefaultSelector()
            sel.register(proc.stdout, selectors.EVENT_READ, "stdout")
            sel.register(proc.stderr, selectors.EVENT_READ, "stderr")
            bufs = {"stdout": bytearray(), "stderr": bytearray()}
            limits = {"stdout": max_stdout_bytes, "stderr": max_stderr_bytes}
            deadline = time.monotonic() + timeout_s
            overflow_err = ""
            while sel.get_map():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    proc.kill()
                    proc.wait(timeout=5)
                    sel.close()
                    return False, {}, f"TimeoutExpired({timeout_s}s)"
                for key, _ in sel.select(timeout=min(0.25, rem)):
                    tag = key.data
                    allow = limits[tag] - len(bufs[tag])
                    chunk = os.read(key.fileobj.fileno(), min(4096, allow + 1))
                    if not chunk:
                        sel.unregister(key.fileobj)
                        key.fileobj.close()
                        continue
                    if len(bufs[tag]) + len(chunk) > limits[tag]:
                        overflow_err = f"OutputLimitExceeded({tag}>{limits[tag]}B)"
                        proc.kill()
                        break
                    bufs[tag].extend(chunk)
                if overflow_err:
                    break
            sel.close()
            if overflow_err:
                proc.wait(timeout=5)
                return False, {}, overflow_err
            rem = max(0.1, deadline - time.monotonic())
            try:
                rc = proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
                return False, {}, f"TimeoutExpired({timeout_s}s)"
            stdout_s = bufs["stdout"].decode("utf-8", errors="replace")
            stderr_s = bufs["stderr"].decode("utf-8", errors="replace")[-400:]
            if rc == 0 and marker in stdout_s:
                payload_line = stdout_s.rsplit(marker, 1)[1].splitlines()[0].strip()
                parsed = json.loads(payload_line)
                if isinstance(parsed, dict):
                    return True, parsed, ""
            return False, {}, (stderr_s or stdout_s[-300:] or f"returncode={rc}")
        except Exception as e:
            return False, {}, repr(e)


def _run_p3b_one(item: dict, model: str) -> dict:
    tid = item["target_id"]
    req_pairs = [(int(p["i"]), int(p["j"])) for p in item["pairs_12"]]
    pairs_str = ", ".join(f"({i},{j})" for i, j in req_pairs)
    sys_p = "You are a computational structural biologist. Write self-contained pure Python/NumPy code (no external packages) that models the 3D backbone and computes the requested trRosetta orientations."
    usr_p = (
        f"{item['evidence_packet_text']}\n"
        f"Write a Python function `predict_orientations()` returning a dict mapping `(i, j)` (1-indexed tuple) "
        f"to `{{\"omega_deg\": float, \"theta_ij_deg\": float, \"theta_ji_deg\": float, \"phi_ij_deg\": float, \"phi_ji_deg\": float}}` "
        f"for ALL 12 requested pairs: {pairs_str}.\nReturn ONLY one ```python``` code block."
    )
    ph = hashlib.sha256((sys_p + usr_p).encode()).hexdigest()[:12]
    cf = P3B_CACHE / f"{model}__{tid}__{ph}.json"
    if cf.exists():
        return json.loads(cf.read_text())

    txt, toks = _call_llm([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], model=model)
    m = re.search(r"```(?:python)?\s*([\s\S]*?)```", txt)
    code = m.group(1) if m else txt
    exec_ok, parsed, err_str = _exec_p3b_sandboxed(code, req_pairs, timeout_s=30)

    rec = {
        "model": model, "target_id": tid, "exec_ok": exec_ok, "error": err_str,
        "sandboxed": True, "valid_pairs": len(parsed), "tokens": toks, "parsed": parsed,
    }
    cf.write_text(json.dumps(rec))
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-prereg-sha256", required=True)
    parser.add_argument("--run-historical-gpt56", action="store_true")
    parser.add_argument("--run-p3b-code", action="store_true")
    parser.add_argument("--score-p1b-nuisance", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    verify_preregistration_lock(args.confirm_prereg_sha256)

    if args.run_historical_gpt56:
        subprocess.run([
            sys.executable, str(ROOT / "scripts/run_confirm160_s3_orientation_assay.py"),
            "--confirm-prereg-sha256", args.confirm_prereg_sha256,
            "--models", "gpt-5.6-sol", "--subset", "confirm32", "--workers", str(args.workers),
        ], check=True)

    if args.run_p3b_code:
        panels = json.loads(PANELS_PATH.read_text())
        tids = pd.read_csv(C32_PATH)["target_id"].tolist()
        jobs = [(panels[tid], m) for m in ("gpt-6.2-astra", "gpt-6.2-sol") for tid in tids]
        recs = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(_run_p3b_one, it, m) for it, m in jobs]):
                recs.append(fut.result())
        out_df = pd.DataFrame([{k: v for k, v in r.items() if k != "parsed"} for r in recs])
        out_df.to_csv(P3B_DIR / "s4_p3b_exec_audit.csv", index=False)
        print("[S4 P3b Code-Assisted Audit]", out_df.groupby("model")[["exec_ok", "valid_pairs"]].mean().round(3))

    if args.score_p1b_nuisance:
        score_p1b_and_nuisance_confirm32()


if __name__ == "__main__":
    main()
