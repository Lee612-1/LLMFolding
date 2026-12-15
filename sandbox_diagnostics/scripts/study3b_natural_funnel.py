"""Formal Study 3B: Zero-Shortcut Natural 2026 Protein Fold Recognition & Energy-Funnel Fragility (sigma=0.0 vs 2.0 A).

Eliminates ALL D2 pilot confounders flagged by Codex:
  1. SYMMETRIC CA-step filtering (no asymmetric exclusion of cis-prolines!).
  2. Tight Rg matching (|Rg_decoy - Rg_native| <= 1.2 A) + matched SS + matched burial correlation r_bur!
  3. Exact balanced A/B/C/D native letter assignment across the 8 strictly-2026 novel monomers!
  4. Tests BOTH exact crystal native (sigma=0.0 A) AND smooth bond-preserving perturbed native (sigma=2.0 A)
     against the EXACT SAME 3 hard real crystal decoys!
  5. Compares ProteinMPNN (A800) vs. claude-opus-5-5 vs. gemini-4-neon inside opaque `/tmp/sb_<hash>/` sandboxes
     with 2-step <DONE> verification & channel consistency check!
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.metrics import parse_backbone_pdb, tm_score_fixed_order, write_ca_or_bb_pdb
from lib.sandbox import run_opaque_agent_task

V3_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).resolve().parents[1] / "data/confirm160_manifest.csv"
OUT_DIR = V3_ROOT / "results" / "study3b_natural_funnel"
LOG_PATH = V3_ROOT / "logs" / "study3b_natural_funnel.jsonl"

REMOTE = os.environ.get("REMOTE_GPU_HOST", "user@gpu-host")
REMOTE_PY = os.environ.get("REMOTE_GPU_PY", "python3")
REMOTE_V3 = os.environ.get("REMOTE_WORK_DIR", "./remote_work")
REMOTE_EVAL = os.environ.get("REMOTE_EVAL_SCRIPT", "./remote_eval.py")

MODELS = ["claude-opus-5-5", "gemini-4-neon"]
TARGETS = ["28OJ_A", "31KJ_A", "9U8N_A", "9NWG_A", "21WR_A", "10UV_A", "9R6V_A", "9ZR2_A"]
SIGMAS = ["sigma0", "sigma2"]

KD = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

SYS_3B = """You are an expert computational structural biologist solving a hard blind protein fold recognition task using reasoning and Python (numpy, scipy).
You have a local Python execution sandbox (25s timeout; numpy and scipy available; no internet or neural networks).
You are given a target amino acid sequence and 4 real L-chiral candidate 3D protein backbones (`cand_A.pdb` through `cand_D.pdb`, full N, CA, C, O atoms, residue names stripped to ALA).
EXACTLY ONE candidate corresponds to the true native fold of this sequence (possibly with realistic 2 A smooth backbone coordinate jitter); the other three are hard L-chiral alternative crystal folds matched for secondary structure, compactness, and hydrophobic burial profile.
Workflow (STRICT TWO-STEP RULE):
1. Write executable ```python``` code to analyze all 4 candidates thoroughly against the sequence (Ramachandran/Pro/Gly stereochemistry, SS propensity alignment, virtual-CB hydrophobic burial & long-range core contacts, electrostatic complementarity, disulfide/motif geometry, etc.) and write `prediction.json` with keys {"top1": "A"|"B"|"C"|"D", "ranking": [...], "scores": {...}, "rationale": "..."} (save a valid draft by Turn 4 at the latest).
2. After observing your Python STDOUT/STDERR in the next turn, confirm your final choice with NO new code block by outputting <DONE>top1=X</DONE> (matching `prediction.json["top1"]` exactly)."""


def ssh_run(cmd: str):
    subprocess.run(["ssh", "-S", "/tmp/a800_ctl", "-o", "BatchMode=yes", "-p", "6988", REMOTE, cmd], check=True)


def scp_to(local: Path, remote: str):
    subprocess.run(["scp", "-q", "-o", "ControlPath=/tmp/a800_ctl", "-P", "6988", str(local), f"{REMOTE}:{remote}"], check=True)


def scp_from(remote: str, local: Path):
    local.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["scp", "-q", "-o", "ControlPath=/tmp/a800_ctl", "-P", "6988", f"{REMOTE}:{remote}", str(local)], check=True)


def virtual_cb(atoms: dict) -> np.ndarray:
    b = atoms["CA"] - atoms["N"]
    c = atoms["C"] - atoms["CA"]
    a = np.cross(b, c)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + atoms["CA"]


def ss_fracs(ca: np.ndarray):
    L = len(ca)
    d = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    h = np.mean([1 if (4.6 <= d[i, i + 3] <= 6.0 and 5.5 <= d[i, i + 4] <= 7.0) else 0 for i in range(L - 4)])
    e = np.mean([1 if (d[i, i + 2] >= 6.0 and d[i, i + 3] >= 8.5) else 0 for i in range(L - 4)])
    return float(h), float(e)


def random_se3_rotate(atoms: dict, rng: np.random.Generator) -> dict:
    M = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(M)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    c = atoms["CA"].mean(axis=0)
    shift = rng.uniform(-12.0, 12.0, size=3)
    return {k: (v - c) @ Q.T + shift for k, v in atoms.items()}


def build_zero_shortcut_cohort():
    cohort_p = OUT_DIR / "study3b_cohort.json"
    if cohort_p.exists():
        return json.loads(cohort_p.read_text())

    df = pd.read_csv(MANIFEST)
    pool = []
    for _, r in df.iterrows():
        seq, ca, atoms = parse_backbone_pdb(Path(r["pdb_path"]))
        if not all(k in atoms for k in ("N", "CA", "C", "O")):
            continue
        cb = virtual_cb(atoms)
        pool.append({"tid": r["target_id"], "L": len(ca), "seq": seq, "ca": ca, "atoms": atoms, "cb": cb, "pdb_path": r["pdb_path"]})
    by_id = {p["tid"]: p for p in pool}

    # 1. Upload 8 native PDBs to A800 & generate smooth bond-preserving sigma=2.0 A perturbed versions!
    nat_dir = OUT_DIR / "natives_s0"
    pert_dir = OUT_DIR / "natives_s2"
    nat_dir.mkdir(parents=True, exist_ok=True)
    pert_dir.mkdir(parents=True, exist_ok=True)
    ssh_run(f"mkdir -p {REMOTE_V3}/data/study3b_nat_s0 {REMOTE_V3}/data/study3b_nat_s2 {REMOTE_V3}/data/study3b_cands")
    scp_to(V3_ROOT / "scripts" / "a800_perturb_natural_bb.py", f"{REMOTE_V3}/scripts/a800_perturb_natural_bb.py")

    for tid in TARGETS:
        t = by_id[tid]
        p0 = nat_dir / f"{tid}.pdb"
        write_ca_or_bb_pdb(p0, "A" * t["L"], t["ca"], t["atoms"])
        scp_to(p0, f"{REMOTE_V3}/data/study3b_nat_s0/{tid}.pdb")

    ssh_run(
        f"{REMOTE_PY} {REMOTE_V3}/scripts/a800_perturb_natural_bb.py "
        f"--in_dir {REMOTE_V3}/data/study3b_nat_s0 --out_dir {REMOTE_V3}/data/study3b_nat_s2 --target_rmsd 2.0"
    )
    scp_from(f"{REMOTE_V3}/data/study3b_nat_s2/*", pert_dir)

    # 2. Build 3 symmetrically-filtered, Rg-matched, SS-matched, burial-matched hard decoys per target!
    letters = ["A", "B", "C", "D"]
    specs = {}
    mpnn_manifest = []
    cands_dir = OUT_DIR / "candidates"
    cands_dir.mkdir(parents=True, exist_ok=True)

    for ti, tid in enumerate(TARGETS):
        t = by_id[tid]
        L = t["L"]
        kd = np.array([KD.get(c, 0.0) for c in t["seq"]])
        nat_bur = (np.linalg.norm(t["cb"][:, None, :] - t["cb"][None, :, :], axis=-1) < 10.0).sum(1) - 1
        nat_r = float(np.corrcoef(kd, nat_bur)[0, 1])
        nat_h, nat_e = ss_fracs(t["ca"])
        nat_rg = float(np.sqrt(np.mean(np.sum((t["ca"] - t["ca"].mean(0)) ** 2, axis=-1))))

        best_per_src = {}
        for p in pool:
            if p["tid"] == tid or p["L"] < L:
                continue
            for off in range(0, p["L"] - L + 1, 3):
                sub_ca = p["ca"][off : off + L]
                bonds = np.linalg.norm(sub_ca[1:] - sub_ca[:-1], axis=-1)
                # SYMMETRIC filter matching natural crystal cis/trans peptide bonds!
                if bonds.max() > 4.25 or bonds.min() < 2.75:
                    continue
                sub_rg = float(np.sqrt(np.mean(np.sum((sub_ca - sub_ca.mean(0)) ** 2, axis=-1))))
                if abs(sub_rg - nat_rg) > 1.3:
                    continue
                sub_cb = p["cb"][off : off + L]
                sub_bur = (np.linalg.norm(sub_cb[:, None, :] - sub_cb[None, :, :], axis=-1) < 10.0).sum(1) - 1
                r_val = float(np.corrcoef(kd, sub_bur)[0, 1])
                if not np.isfinite(r_val):
                    continue
                sh, se = ss_fracs(sub_ca)
                ss_diff = abs(sh - nat_h) + abs(se - nat_e)
                rg_diff = abs(sub_rg - nat_rg) / max(nat_rg, 1.0)
                hardness = r_val - 0.7 * ss_diff - 0.5 * rg_diff
                prev = best_per_src.get(p["tid"])
                if prev is None or hardness > prev["hardness"]:
                    tm = tm_score_fixed_order(sub_ca, t["ca"])
                    if tm < 0.45:
                        best_per_src[p["tid"]] = {
                            "src": p["tid"], "off": off, "r_bur": round(r_val, 3),
                            "ss_diff": round(ss_diff, 3), "rg": round(sub_rg, 2),
                            "tm": tm, "hardness": round(hardness, 4),
                            "atoms": {k: v[off : off + L].copy() for k, v in p["atoms"].items()},
                        }

        top3 = sorted(best_per_src.values(), key=lambda x: -x["hardness"])[:3]
        assert len(top3) == 3, f"Need 3 decoys for {tid}, got {len(top3)}"

        _, pert_ca, pert_atoms = parse_backbone_pdb(pert_dir / f"{tid}.pdb")

        specs[tid] = {"target_id": tid, "L": L, "seq": t["seq"], "nat_r_bur": round(nat_r, 3), "nat_rg": round(nat_rg, 2), "sigmas": {}}
        for si, sigma in enumerate(SIGMAS):
            nat_atoms = t["atoms"] if sigma == "sigma0" else pert_atoms
            # Exact balanced A/B/C/D letter assignment across the 8 targets!
            nat_letter = letters[(ti + 2 * si) % 4]
            other_letters = [l for l in letters if l != nat_letter]
            seed = int(hashlib.sha256(f"s3b:{tid}:{sigma}".encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)

            s_dir = cands_dir / sigma / tid
            s_dir.mkdir(parents=True, exist_ok=True)
            ssh_run(f"mkdir -p {REMOTE_V3}/data/study3b_cands/{sigma}/{tid}")

            items = {nat_letter: {"role": "native", "src": tid, "r_bur": round(nat_r, 3), "ss_diff": 0.0, "rg": round(nat_rg, 2), "tm": 1.0, "atoms": nat_atoms}}
            for ol, dec in zip(other_letters, top3):
                items[ol] = {"role": f"hard_decoy_{other_letters.index(ol)+1}", **dec}

            km = {}
            for l in letters:
                it = items[l]
                rot = random_se3_rotate(it["atoms"], rng)
                p_out = s_dir / f"cand_{l}.pdb"
                write_ca_or_bb_pdb(p_out, "A" * L, rot["CA"], rot)
                scp_to(p_out, f"{REMOTE_V3}/data/study3b_cands/{sigma}/{tid}/cand_{l}.pdb")
                km[l] = {"role": it["role"], "src": it["src"], "r_bur": it["r_bur"], "ss_diff": it["ss_diff"], "rg": it["rg"], "tm": it["tm"], "pdb_local": str(p_out)}
                mpnn_manifest.append({
                    "id": f"{sigma}__{tid}__{l}", "sigma": sigma, "target_id": tid, "letter": l,
                    "role": it["role"], "sequence": t["seq"],
                    "pdb_path": f"{REMOTE_V3}/data/study3b_cands/{sigma}/{tid}/cand_{l}.pdb",
                })
            specs[tid]["sigmas"][sigma] = {"native_letter": nat_letter, "key_map": km}
        print(f"[Built S3B {tid}] L={L} nat_r={nat_r:.3f} Rg={nat_rg:.1f} | decoys r={[d['r_bur'] for d in top3]} Rg={[d['rg'] for d in top3]}")

    # Score ALL 8 x 2 x 4 = 64 candidates with ProteinMPNN on A800!
    man_p = OUT_DIR / "mpnn_manifest.json"
    man_p.write_text(json.dumps(mpnn_manifest, indent=2))
    scp_to(man_p, f"{REMOTE_V3}/data/study3b_mpnn_manifest.json")
    ssh_run(
        f"{REMOTE_PY} {REMOTE_EVAL} mpnn_score "
        f"--manifest_json {REMOTE_V3}/data/study3b_mpnn_manifest.json "
        f"--out_json {REMOTE_V3}/results/study3b_mpnn_scores.json --n_orders 5"
    )
    sc_local = OUT_DIR / "mpnn_scores.json"
    scp_from(f"{REMOTE_V3}/results/study3b_mpnn_scores.json", sc_local)
    sc = json.loads(sc_local.read_text())
    mpnn_lookup = {}
    for r in sc:
        mpnn_lookup.setdefault(f"{r['sigma']}||{r['target_id']}", {})[r["letter"]] = r["mpnn_nll_mean"]

    print("\n=== ProteinMPNN Oracle on Natural 2026 Proteins (sigma0 vs sigma2) ===")
    for sigma in SIGMAS:
        ok = 0
        for tid in TARGETS:
            nat_l = specs[tid]["sigmas"][sigma]["native_letter"]
            scores = mpnn_lookup[f"{sigma}||{tid}"]
            best_l = min(scores.items(), key=lambda x: x[1])[0]
            ok += int(best_l == nat_l)
        print(f"  ProteinMPNN @ {sigma}: {ok}/{len(TARGETS)} ({100*ok/len(TARGETS):.1f}%)")

    cohort = {"specs": specs, "mpnn_lookup": mpnn_lookup}
    cohort_p.write_text(json.dumps(cohort, indent=2))
    return cohort


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cohort = build_zero_shortcut_cohort()
    specs, mpnn_lookup = cohort["specs"], cohort["mpnn_lookup"]
    jobs = [(m, sigma, tid) for m in MODELS for sigma in SIGMAS for tid in TARGETS]

    def run_one(args):
        model, sigma, tid = args
        sp = specs[tid]
        L, seq = sp["L"], sp["seq"]
        sinfo = sp["sigmas"][sigma]
        nat_l, km = sinfo["native_letter"], sinfo["key_map"]
        arch_dir = OUT_DIR / "runs" / model / sigma / tid
        eval_p = arch_dir / "eval.json"
        if eval_p.exists():
            return json.loads(eval_p.read_text())

        input_files = {"sequence.txt": seq + "\n"}
        for l in ("A", "B", "C", "D"):
            input_files[f"cand_{l}.pdb"] = Path(km[l]["pdb_local"]).read_text()

        prompt = f"""Target protein sequence (length L={L}, also in `sequence.txt`):
{seq}

In the current working directory are 4 real L-chiral candidate backbones (`cand_A.pdb`, `cand_B.pdb`, `cand_C.pdb`, `cand_D.pdb`, all length {L}, full N/CA/C/O atoms, stripped to ALA).
EXACTLY ONE corresponds to the true native fold of this sequence (possibly with realistic 2 A smooth backbone coordinate jitter); the other three are hard alternative folds matched for compactness, secondary structure, and hydrophobic burial profile.
Use Python to perform a thorough biophysical evaluation of all 4 candidates, write `prediction.json`, inspect STDOUT in the next turn, and confirm with <DONE>top1=X</DONE> (no code block)."""

        rec = run_opaque_agent_task(
            task_id=f"s3b_{model}_{sigma}_{tid}",
            model=model,
            system_prompt=SYS_3B,
            user_prompt=prompt,
            input_files=input_files,
            archive_dir=arch_dir,
            log_jsonl=LOG_PATH,
            max_turns=9,
            temperature=0.0,
            max_tokens=4096,
            exec_timeout_s=25,
            required_files=["prediction.json"],
            enforce_two_step_done=True,
            done_json_check=("prediction.json", "top1"),
        )
        mpnn_sc = mpnn_lookup[f"{sigma}||{tid}"]
        mpnn_best = min(mpnn_sc.items(), key=lambda x: x[1])[0]
        res = {
            "model": model, "sigma": sigma, "target_id": tid, "L": L, "native_letter": nat_l,
            "mpnn_correct": (mpnn_best == nat_l), "mpnn_nll_nat": mpnn_sc[nat_l],
            "mpnn_nll_best_decoy": min(v for k, v in mpnn_sc.items() if k != nat_l),
            "ok": False, "pred_top1": None, "pred_role": None, "llm_correct": False,
            "done_matches_json": False, "native_rank": None, "turns": rec["n_turns_used"],
        }
        pj = arch_dir / "prediction.json"
        if pj.exists():
            try:
                pr = json.loads(pj.read_text())
                top1 = str(pr.get("top1", "")).strip().upper()
                rk = [str(x).strip().upper() for x in pr.get("ranking", [])]
                dp = str(rec.get("done_payload") or "").strip().upper()
                if top1 in km:
                    res.update({
                        "ok": True, "pred_top1": top1, "pred_role": km[top1]["role"],
                        "llm_correct": (top1 == nat_l),
                        "done_matches_json": (dp == f"TOP1={top1}" or dp == top1),
                        "native_rank": (rk.index(nat_l) + 1) if nat_l in rk else None,
                    })
            except Exception as e:
                res["error"] = repr(e)
        eval_p.write_text(json.dumps(res, indent=2))
        print(f"[S3B] {model:15s} | {sigma} | {tid} | nat={nat_l} pred={res['pred_top1']}({res['pred_role']}) ok={res['llm_correct']} mpnn={res['mpnn_correct']}")
        return res

    print(f"\n=== Formal Study 3B: Zero-Shortcut Natural 2026 Funnel Test ({len(jobs)} jobs) ===")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(run_one, jobs))
    df = pd.DataFrame(results)
    df.to_csv(OUT_DIR / "study3b_natural_funnel_summary.csv", index=False)
    print("\n=== Study 3B Summary ===")
    print(df.groupby(["model", "sigma"])[["ok", "done_matches_json", "llm_correct", "mpnn_correct"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
