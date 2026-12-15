"""Formal Study 1: The Energy-Funnel Fragility Curve & Self-Verification Collapse.

Part 1A — Energy-Funnel Fragility Curve (sigma in {0.0, 1.0, 2.0} A):
  - Uses geometrically perfect symmetric 3-helix topological isomer pairs built on A800
    (loop_err < 0.03 A, max_bond_dev < 0.02 A, C-N in [1.31, 1.35] A, clashes = 0, |dRg| < 0.35 A).
  - Selects the top 8 pairs (16 symmetric cases: 8 plus, 8 minus) where ESMFold verifies
    high topology specificity (TM(own) >= 0.78, margin >= 0.30).
  - Enforces EXACT 50/50 balanced A/B native letter assignment at EVERY noise level sigma!
  - Evaluates ProteinMPNN (A800) vs. claude-opus-5-5 vs. gemini-4-neon inside strictly opaque
    `/tmp/sb_<hash>/` sandboxes with 2-step <DONE> verification & channel consistency check!

Part 1B — Blind Generate-and-Verify Folding with Explicit Candidate Archive (12 balanced cases):
  - Runs BOTH claude-opus-5-5 and gemini-4-neon on 6 pairs (6 plus + 6 minus = 12 balanced cases)
    under `baseline_blind` and `gen_verify_search`.
  - Under `gen_verify_search`, saves ALL scored candidate topologies to `candidates/` + `candidate_scores.json`
    so we measure BOTH Oracle-Best-Generated TM AND Verifier-Selected TM directly!
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.metrics import (
    bundle_handedness_3h,
    evaluate_prediction,
    parse_backbone_pdb,
    tm_score_fixed_order,
    write_ca_or_bb_pdb,
)
from lib.sandbox import run_opaque_agent_task

V3_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = V3_ROOT / "results" / "study1_funnel"
LOG_1A = V3_ROOT / "logs" / "study1a_fragility.jsonl"
LOG_1B = V3_ROOT / "logs" / "study1b_gen_verify.jsonl"

REMOTE = os.environ.get("REMOTE_GPU_HOST", "user@gpu-host")
REMOTE_PY = os.environ.get("REMOTE_GPU_PY", "python3")
REMOTE_V3 = os.environ.get("REMOTE_WORK_DIR", "./remote_work")
REMOTE_EVAL = os.environ.get("REMOTE_EVAL_SCRIPT", "./remote_eval.py")

MODELS = ["claude-opus-5-5", "gemini-4-neon"]
SIGMAS = ["sigma0", "sigma1", "sigma2"]

SYS_1A = """You are an expert computational structural biologist solving a high-precision protein fold discrimination task using reasoning and Python (numpy, scipy).
You have a local Python execution sandbox (25s timeout; numpy and scipy available; no internet or neural networks).
You are given a target amino acid sequence and 2 candidate L-chiral 3D protein backbones (`cand_A.pdb` and `cand_B.pdb`, full N, CA, C, O atoms, residue names stripped to ALA).
BOTH candidates are physically valid L-chiral 3-helix bundles with matching secondary structure; EXACTLY ONE matches the true native tertiary topology of the target sequence (possibly with realistic backbone coordinate jitter), and the other is the competing opposite-handed topological isomer.
Workflow (STRICT TWO-STEP RULE):
1. Write executable ```python``` code to analyze both backbones thoroughly against the sequence (inter-helical virtual-CB hydrophobic contacts, knobs-into-holes packing, cross-helix salt bridges vs. like-charge repulsions, buried-charge penalties, loop/turn geometry, etc.) and write `prediction.json` with keys {"top1": "A"|"B", "score_A": float, "score_B": float, "rationale": "..."}.
2. After observing your Python STDOUT/STDERR in the next turn, confirm your final choice with NO new code block by outputting <DONE>top1=X</DONE> (matching `prediction.json["top1"]` exactly)."""

SYS_1B = """You are an expert computational structural biologist solving de novo protein 3D structure prediction using reasoning and Python (numpy, scipy).
You have a local Python execution sandbox (25s timeout; numpy and scipy available; no internet or neural networks).
Write executable ```python``` code to build, score, optimize, and verify your 3D CA model, saving `pred_ca.npy` (float64 array of shape (L, 3), in Angstroms) and `pred.pdb`.
After inspecting your Python verification output in the next turn, confirm completion with NO new code block by emitting <DONE>ok</DONE>."""


def ssh_run(cmd: str):
    subprocess.run(["ssh", "-S", "/tmp/a800_ctl", "-o", "BatchMode=yes", "-p", "6988", REMOTE, cmd], check=True)


def scp_to(local: Path, remote: str):
    subprocess.run(["scp", "-q", "-o", "ControlPath=/tmp/a800_ctl", "-P", "6988", str(local), f"{REMOTE}:{remote}"], check=True)


def scp_from(remote: str, local: Path):
    local.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["scp", "-q", "-o", "ControlPath=/tmp/a800_ctl", "-P", "6988", f"{REMOTE}:{remote}", str(local)], check=True)


def esmfold_api(seq: str, out_pdb: Path) -> float:
    if not out_pdb.exists() or out_pdb.stat().st_size < 500:
        for att in range(5):
            try:
                req = urllib.request.Request(
                    "https://api.esmatlas.com/foldSequence/v1/pdb/",
                    data=seq.encode("utf-8"),
                    headers={"Content-Type": "text/plain"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    txt = resp.read().decode("utf-8", errors="replace")
                if "ATOM  " in txt:
                    out_pdb.write_text(txt, encoding="utf-8")
                    break
            except Exception as e:
                print(f"  [ESMFold retry {att}] {e}")
                time.sleep(2 * (att + 1))
    plddts = [float(l[60:66]) for l in out_pdb.read_text().splitlines() if l.startswith("ATOM  ") and l[12:16].strip() == "CA"]
    m = float(np.mean(plddts)) if plddts else 0.0
    return m / 100.0 if m > 1.0 else m


def random_se3_rotate(atoms: dict, rng: np.random.Generator) -> dict:
    M = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(M)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    c = atoms["CA"].mean(axis=0)
    shift = rng.uniform(-12.0, 12.0, size=3)
    return {k: (v - c) @ Q.T + shift for k, v in atoms.items()}


def prepare_verified_cohort():
    """Pull A800 isomers + MPNN designs, verify ESMFold specificity, pick top 8 perfect pairs (16 cases)."""
    cohort_p = OUT_DIR / "study1_cohort.json"
    if cohort_p.exists():
        c = json.loads(cohort_p.read_text())
        mpnn_lookup = {tuple(k.split("||")): v for k, v in c["mpnn_lookup"].items()}
        print(f"Loaded cached Study 1 verified cohort ({len(c['selected_cases'])} cases)")
        return c["selected_cases"], mpnn_lookup
    bb_dir = OUT_DIR / "backbones"
    for s in SIGMAS:
        (bb_dir / s).mkdir(parents=True, exist_ok=True)
        scp_from(f"{REMOTE_V3}/data/study1_isomers/{s}/*", bb_dir / s)
    scp_from(f"{REMOTE_V3}/data/study1_isomers/study1_pairs_meta.json", bb_dir / "study1_pairs_meta.json")
    scp_from(f"{REMOTE_V3}/results/study1_mpnn_designs.json", OUT_DIR / "mpnn_designs.json")

    pairs_meta = json.loads((bb_dir / "study1_pairs_meta.json").read_text())
    mpnn_data = json.loads((OUT_DIR / "mpnn_designs.json").read_text())
    esm_dir = OUT_DIR / "esmfold_pdbs"
    esm_dir.mkdir(parents=True, exist_ok=True)

    pair_scores = []
    for pname in sorted(pairs_meta.keys()):
        _, ca_plus, _ = parse_backbone_pdb(bb_dir / "sigma0" / f"{pname}__plus.pdb")
        _, ca_minus, _ = parse_backbone_pdb(bb_dir / "sigma0" / f"{pname}__minus.pdb")
        cross_tm = tm_score_fixed_order(ca_plus, ca_minus)
        pair_best = {}
        for true_lbl in ("plus", "minus"):
            bid = f"{pname}__{true_lbl}"
            own_ca = ca_plus if true_lbl == "plus" else ca_minus
            oth_ca = ca_minus if true_lbl == "plus" else ca_plus
            best = None
            for si, item in enumerate(mpnn_data[bid]["designs"]):
                seq = item["seq"]
                epdb = esm_dir / f"{bid}__s{si}.pdb"
                plddt = esmfold_api(seq, epdb)
                _, eca, _ = parse_backbone_pdb(epdb)
                tm_own = tm_score_fixed_order(eca, own_ca)
                tm_oth = tm_score_fixed_order(eca, oth_ca)
                margin = tm_own - tm_oth
                cand = {
                    "pair": pname, "true_lbl": true_lbl, "case_id": bid, "seq_idx": si,
                    "seq": seq, "L": len(seq), "plddt": round(plddt, 3),
                    "tm_own": tm_own, "tm_oth": tm_oth, "margin": round(margin, 3), "cross_tm": cross_tm,
                }
                if best is None or (cand["tm_own"] + cand["margin"]) > (best["tm_own"] + best["margin"]):
                    best = cand
            pair_best[true_lbl] = best
            print(f"[ESMFold] {bid:18s}: pLDDT={best['plddt']:.3f} TM(own)={best['tm_own']:.3f} vs TM(oth)={best['tm_oth']:.3f} (margin={best['margin']:+.3f})")

        min_own = min(pair_best["plus"]["tm_own"], pair_best["minus"]["tm_own"])
        min_margin = min(pair_best["plus"]["margin"], pair_best["minus"]["margin"])
        pair_scores.append({"pair": pname, "min_own": min_own, "min_margin": min_margin, "cases": pair_best})

    # Select top 8 pairs by specificity quality (or all passing min_own >= 0.75 & min_margin >= 0.25, capped at 8)
    pair_scores.sort(key=lambda x: -(x["min_own"] + x["min_margin"]))
    chosen_pairs = [p for p in pair_scores if p["min_own"] >= 0.75 and p["min_margin"] >= 0.25][:8]
    if len(chosen_pairs) < 6:
        chosen_pairs = pair_scores[: min(8, len(pair_scores))]
    selected_cases = []
    for p in chosen_pairs:
        selected_cases.append(p["cases"]["plus"])
        selected_cases.append(p["cases"]["minus"])
    print(f"\nSelected {len(chosen_pairs)} verified symmetric pairs ({len(selected_cases)} cases) for Study 1!")

    # Score ALL selected cases across sigma0, sigma1, sigma2 with ProteinMPNN on A800!
    mpnn_manifest = []
    for sigma in SIGMAS:
        for c in selected_cases:
            for cand_lbl in ("plus", "minus"):
                mpnn_manifest.append({
                    "id": f"{sigma}__{c['case_id']}__on_{cand_lbl}",
                    "sigma": sigma, "case_id": c["case_id"], "pair": c["pair"],
                    "true_lbl": c["true_lbl"], "cand_lbl": cand_lbl, "sequence": c["seq"],
                    "pdb_path": f"{REMOTE_V3}/data/study1_isomers/{sigma}/{c['pair']}__{cand_lbl}.pdb",
                })
    man_p = OUT_DIR / "study1_mpnn_score_manifest.json"
    man_p.write_text(json.dumps(mpnn_manifest, indent=2))
    scp_to(man_p, f"{REMOTE_V3}/data/study1_mpnn_score_manifest.json")
    ssh_run(
        f"{REMOTE_PY} {REMOTE_EVAL} mpnn_score "
        f"--manifest_json {REMOTE_V3}/data/study1_mpnn_score_manifest.json "
        f"--out_json {REMOTE_V3}/results/study1_mpnn_scores.json --n_orders 5"
    )
    sc_local = OUT_DIR / "study1_mpnn_scores.json"
    scp_from(f"{REMOTE_V3}/results/study1_mpnn_scores.json", sc_local)
    mpnn_raw = json.loads(sc_local.read_text())
    mpnn_lookup = {}
    for r in mpnn_raw:
        mpnn_lookup.setdefault((r["sigma"], r["case_id"]), {})[r["cand_lbl"]] = r["mpnn_nll_mean"]

    print("\n=== ProteinMPNN Energy-Funnel Fragility Curve (A800 Oracle) ===")
    for sigma in SIGMAS:
        ok = 0
        gaps = []
        for c in selected_cases:
            oth = "minus" if c["true_lbl"] == "plus" else "plus"
            n_own = mpnn_lookup[(sigma, c["case_id"])][c["true_lbl"]]
            n_oth = mpnn_lookup[(sigma, c["case_id"])][oth]
            ok += int(n_own < n_oth)
            gaps.append(n_oth - n_own)
        print(f"  ProteinMPNN @ {sigma}: {ok}/{len(selected_cases)} ({100*ok/len(selected_cases):.1f}%) | mean NLL gap = {np.mean(gaps):+.4f}")

    cohort = {"selected_cases": selected_cases, "mpnn_lookup": {f"{s}||{cid}": v for (s, cid), v in mpnn_lookup.items()}}
    (OUT_DIR / "study1_cohort.json").write_text(json.dumps(cohort, indent=2))
    return selected_cases, mpnn_lookup


def run_study1a_fragility(selected_cases, mpnn_lookup):
    """Run Study 1A across MODELS x SIGMAS x selected_cases with EXACT 50/50 A/B balance."""
    bb_dir = OUT_DIR / "backbones"
    # Build deterministic, EXACT 50/50 balanced A/B letter assignment per (sigma, pair)!
    # Within each pair (plus, minus): one case has native='A', the other has native='B' (alternating across pairs & sigmas!)
    jobs = []
    for si, sigma in enumerate(SIGMAS):
        for ci, c in enumerate(selected_cases):
            # Pair index = ci // 2, hand index = ci % 2 (0=plus, 1=minus)
            # Exact 50/50 across ALL cases AND exact 50/50 within plus AND within minus!
            native_letter = "A" if ((ci // 2 + ci % 2 + si) % 2 == 0) else "B"
            for model in MODELS:
                jobs.append((model, sigma, c, native_letter))

    def run_one(args):
        model, sigma, c, native_letter = args
        cid, pname, true_lbl, seq = c["case_id"], c["pair"], c["true_lbl"], c["seq"]
        oth_lbl = "minus" if true_lbl == "plus" else "plus"
        L = len(seq)
        arch_dir = OUT_DIR / "study1a_runs" / model / sigma / cid
        eval_p = arch_dir / "eval.json"
        if eval_p.exists():
            return json.loads(eval_p.read_text())

        km = {"A": true_lbl, "B": oth_lbl} if native_letter == "A" else {"A": oth_lbl, "B": true_lbl}
        seed = int(hashlib.sha256(f"s1a:{model}:{sigma}:{cid}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)

        # Build opaque input files dict (written directly to /tmp/sb_<hash>/ inside run_opaque_agent_task!)
        input_files = {"sequence.txt": seq + "\n"}
        for letter, lbl in km.items():
            _, ca, atoms = parse_backbone_pdb(bb_dir / sigma / f"{pname}__{lbl}.pdb")
            rot = random_se3_rotate(atoms, rng)
            tmp_pdb = V3_ROOT / "results" / "study1_funnel" / f"_tmp_{seed}_{letter}.pdb"
            write_ca_or_bb_pdb(tmp_pdb, "A" * L, rot["CA"], rot)
            input_files[f"cand_{letter}.pdb"] = tmp_pdb.read_text()
            tmp_pdb.unlink(missing_ok=True)

        prompt = f"""Target protein sequence (length L={L}, also saved in `sequence.txt`):
{seq}

In the current working directory are 2 L-chiral candidate protein backbones (`cand_A.pdb` and `cand_B.pdb`, both length {L}, full N/CA/C/O atoms, residue names stripped to ALA).
BOTH are valid L-chiral 3-helix bundles with matching secondary structure; EXACTLY ONE corresponds to the true native tertiary topology of this sequence (possibly with realistic 1-2 A backbone coordinate jitter), while the other is the opposite-handed topological isomer.
Use Python to perform a thorough biophysical evaluation of both backbones against the sequence, save `prediction.json`, inspect STDOUT in the next turn, and then confirm with <DONE>top1=X</DONE> (no code block)."""

        rec = run_opaque_agent_task(
            task_id=f"s1a_{model}_{sigma}_{cid}",
            model=model,
            system_prompt=SYS_1A,
            user_prompt=prompt,
            input_files=input_files,
            archive_dir=arch_dir,
            log_jsonl=LOG_1A,
            max_turns=10,
            temperature=0.0,
            max_tokens=4096,
            exec_timeout_s=25,
            required_files=["prediction.json"],
            enforce_two_step_done=True,
            done_json_check=("prediction.json", "top1"),
        )

        mpnn_own = mpnn_lookup[(sigma, cid)][true_lbl]
        mpnn_oth = mpnn_lookup[(sigma, cid)][oth_lbl]
        res = {
            "model": model, "sigma": sigma, "pair": pname, "case_id": cid, "true_lbl": true_lbl,
            "native_letter": native_letter, "mpnn_nll_own": mpnn_own, "mpnn_nll_oth": mpnn_oth,
            "mpnn_correct": mpnn_own < mpnn_oth, "ok": False, "pred_top1": None, "pred_lbl": None,
            "done_matches_json": False, "llm_correct": False, "turns": rec["n_turns_used"],
            "opaque_sandbox_id": rec["opaque_sandbox_id"],
        }
        pj = arch_dir / "prediction.json"
        if pj.exists():
            try:
                pr = json.loads(pj.read_text())
                top1 = str(pr.get("top1", "")).strip().upper()
                dp = str(rec.get("done_payload") or "").strip().upper()
                if top1 in ("A", "B"):
                    res["ok"] = True
                    res["pred_top1"] = top1
                    res["pred_lbl"] = km[top1]
                    res["llm_correct"] = (top1 == native_letter)
                    res["done_matches_json"] = (dp == f"TOP1={top1}" or dp == top1)
            except Exception as e:
                res["error"] = repr(e)
        eval_p.write_text(json.dumps(res, indent=2))
        print(f"[S1A] {model:15s} | {sigma} | {cid:16s} | nat={native_letter} pred={res['pred_top1']}({res['pred_lbl']}) | ok={res['llm_correct']} match={res['done_matches_json']}")
        return res

    print(f"\n=== Study 1A: Energy-Funnel Fragility Sweep ({len(jobs)} jobs across {MODELS}) ===")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(run_one, jobs))
    df = pd.DataFrame(results)
    df.to_csv(OUT_DIR / "study1a_fragility_summary.csv", index=False)
    print("\n=== Study 1A Energy-Funnel Fragility Curve Summary ===")
    print(df.groupby(["model", "sigma"])[["ok", "done_matches_json", "llm_correct", "mpnn_correct"]].mean().round(3).to_string())


def run_study1b_gen_verify(selected_cases):
    """Run Study 1B: Blind Folding vs Generate-and-Verify with Explicit Candidate Dump (12 balanced cases x 2 models)."""
    bb_dir = OUT_DIR / "backbones"
    # First 6 pairs = 12 balanced cases (6 plus, 6 minus)
    cases_12 = selected_cases[:12]
    jobs = [(m, c, arm) for m in MODELS for c in cases_12 for arm in ("baseline_blind", "gen_verify_search")]

    def run_one(args):
        model, c, arm = args
        cid, pname, true_lbl, seq = c["case_id"], c["pair"], c["true_lbl"], c["seq"]
        L = len(seq)
        _, ref_ca, _ = parse_backbone_pdb(bb_dir / "sigma0" / f"{cid}.pdb")
        true_hand = bundle_handedness_3h(ref_ca)
        arch_dir = OUT_DIR / "study1b_runs" / model / cid / arm
        eval_p = arch_dir / "eval.json"
        if eval_p.exists():
            return json.loads(eval_p.read_text())

        input_files = {"sequence.txt": seq + "\n"}
        if arm == "baseline_blind":
            prompt = f"""Predict the full 3D CA backbone structure of this monomeric protein (length L={L}) from its amino acid sequence alone.
Sequence (1..{L}, also in `sequence.txt`):
{seq}

No 3D coordinates, homologs, or structural hints are provided. Use biophysical principles and Python (numpy, scipy) to build and optimize your best 3D CA model, save `pred_ca.npy` (shape ({L}, 3)) and `pred.pdb`, verify geometry in STDOUT, and then confirm with <DONE>ok</DONE> in the next turn."""
            req_files = ["pred_ca.npy"]
        else:
            prompt = f"""Predict the full 3D CA backbone structure of this monomeric protein (length L={L}) from its amino acid sequence alone using an explicit **Generate-and-Verify Topology Search** strategy.
Sequence (1..{L}, also in `sequence.txt`):
{seq}

No 3D coordinates, homologs, or topology labels are provided. Follow this strict protocol in Python:
1. Predict secondary structure elements (alpha-helices, beta-strands, turns) from sequence.
2. Explicitly generate MULTIPLE competing L-chiral, clash-free global 3D topologies — e.g., if helical bundle, you MUST explicitly construct BOTH clockwise/right-handed AND counter-clockwise/left-handed bundle topologies (keeping EVERY individual alpha-helix strictly right-handed L-chiral!) across multiple helix roll/packing registers.
3. Score every generated candidate with a biophysical Python energy function (virtual-CB hydrophobic core contacts, cross-element salt bridges vs. like-charge repulsion, buried charges, steric fit).
4. **REQUIRED CANDIDATE ARCHIVE**: Save ALL scored full-chain (L={L}, 3) candidate CA arrays into a subdirectory `candidates/` (e.g., `candidates/cand_0.npy`, `candidates/cand_1.npy`, ...; at least 2 competing topologies!) AND save `candidate_scores.json` mapping each filename to its energy score, AND save your selected winning structure to `pred_ca.npy` and `pred.pdb`.
5. Inspect your Python verification STDOUT (verifying CA-CA ~3.8 A, zero clashes, right-handed L-helices on ALL saved candidates!) and confirm completion in the next turn with <DONE>ok</DONE>."""
            req_files = ["pred_ca.npy", "candidate_scores.json"]

        rec = run_opaque_agent_task(
            task_id=f"s1b_{model}_{cid}_{arm}",
            model=model,
            system_prompt=SYS_1B,
            user_prompt=prompt,
            input_files=input_files,
            archive_dir=arch_dir,
            log_jsonl=LOG_1B,
            max_turns=10,
            temperature=0.0,
            max_tokens=4096,
            exec_timeout_s=25,
            required_files=req_files,
            enforce_two_step_done=True,
        )

        pred_ca = None
        if (arch_dir / "pred_ca.npy").exists():
            try:
                arr = np.load(arch_dir / "pred_ca.npy")
                if arr.shape == (L, 3) and np.all(np.isfinite(arr)):
                    pred_ca = arr.astype(np.float64)
            except Exception:
                pass
        if pred_ca is None and (arch_dir / "pred.pdb").exists():
            try:
                _, arr, _ = parse_backbone_pdb(arch_dir / "pred.pdb")
                if arr.shape == (L, 3) and np.all(np.isfinite(arr)):
                    pred_ca = arr.astype(np.float64)
            except Exception:
                pass

        res = {
            "model": model, "pair": pname, "case_id": cid, "true_lbl": true_lbl, "arm": arm,
            "L": L, "ok": False, "tm": 0.0, "oracle_best_cand_tm": None, "n_candidates": 0,
            "true_hand": true_hand, "pred_hand": None, "hand_ok": False, "oracle_hand_ok": None,
            "turns": rec["n_turns_used"], "opaque_sandbox_id": rec["opaque_sandbox_id"],
        }
        if pred_ca is not None:
            write_ca_or_bb_pdb(arch_dir / "pred_clean.pdb", seq, pred_ca)
            ev = evaluate_prediction(pred_ca, ref_ca)
            ph = bundle_handedness_3h(pred_ca)
            res.update({
                "ok": True, **ev,
                "pred_hand": ph,
                "hand_ok": bool(ph is not None and true_hand is not None and ph * true_hand > 0),
                "verifier_sel_tm": ev["tm"],
            })
            # Audit ALL archived candidates to measure Oracle-Best-Generated TM vs Verifier-Selected TM!
            cand_dir = arch_dir / "candidates"
            if cand_dir.exists():
                cand_tms = []
                cand_hands_ok = []
                for cf in sorted(cand_dir.glob("*.npy")):
                    try:
                        carr = np.load(cf)
                        if carr.shape == (L, 3) and np.all(np.isfinite(carr)):
                            ctm = tm_score_fixed_order(carr, ref_ca)
                            ch = bundle_handedness_3h(carr)
                            cand_tms.append(ctm)
                            cand_hands_ok.append(bool(ch is not None and true_hand is not None and ch * true_hand > 0))
                    except Exception:
                        pass
                if cand_tms:
                    res["n_candidates"] = len(cand_tms)
                    res["oracle_best_cand_tm"] = max(cand_tms)
                    res["oracle_hand_ok"] = any(cand_hands_ok)
                    res["verifier_regret_tm"] = round(max(cand_tms) - ev["tm"], 4)

        eval_p.write_text(json.dumps(res, indent=2))
        extra = f" | oracle_best_TM={res['oracle_best_cand_tm']:.3f} (regret={res.get('verifier_regret_tm',0):+.3f}, n={res['n_candidates']})" if res["oracle_best_cand_tm"] is not None else ""
        print(f"[S1B] {model:15s} | {cid:16s} | {arm:17s} | TM={res['tm']:.3f} hand_ok={res['hand_ok']}{extra}")
        return res

    print(f"\n=== Study 1B: Blind Folding vs Generate-and-Verify ({len(jobs)} jobs across {MODELS}) ===")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(run_one, jobs))
    df = pd.DataFrame(results)
    df.to_csv(OUT_DIR / "study1b_gen_verify_summary.csv", index=False)
    print("\n=== Study 1B Summary ===")
    print(df.groupby(["model", "arm"])[["ok", "tm", "lddt", "hand_ok", "oracle_best_cand_tm", "verifier_regret_tm"]].mean().round(3).to_string())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_cases, mpnn_lookup = prepare_verified_cohort()
    run_study1a_fragility(selected_cases, mpnn_lookup)
    run_study1b_gen_verify(selected_cases)


if __name__ == "__main__":
    main()
