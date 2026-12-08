"""Formal Study 3A: De Novo Designability Complexity Wall & Opaque Self-Folding Round-Trip.

Evaluates BOTH frontier model families (`claude-opus-5-5`, `gemini-4-neon`) inside strictly opaque
`/tmp/sb_<hash>/` sandboxes across 3 fold complexity classes x 3 targets = 9 designs per model (18 total):
  - all_alpha  : 3-helix bundle (L=72), 4-helix bundle (L=88), 3-helix long bundle (L=81)
  - alpha_beta : ferredoxin bab-bab (L=78), beta-grasp ubiquitin-like (L=76), Rossmann-like babab (L=84)
  - all_beta   : 5-strand SH3 barrel (L=68), 6-strand Ig sandwich (L=80), 4-strand Greek-key (L=72)

Stages:
  1. De novo full-backbone (N, CA, C, O) design in opaque sandbox.
  2. Remote A800 ProteinMPNN (4 seqs/backbone, T=0.1) + Meta ESMFold v1 refolding -> Designability (scTM, scRMSD).
  3. Opaque-sandbox LLM Inverse Folding on own backbones (stripped to poly-ALA) -> ESMFold refolding.
  4. Opaque-sandbox Blind Forward Folding (ZERO history, ZERO fold hint, ZERO path leak!) of the best
     designable MPNN & LLM-invfold sequences back to 3D!
"""
from __future__ import annotations

import concurrent.futures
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
    geometry_audit,
    parse_backbone_pdb,
    write_ca_or_bb_pdb,
)
from lib.sandbox import run_opaque_agent_task

V3_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = V3_ROOT / "results" / "study3a_design"
LOG_DESIGN = V3_ROOT / "logs" / "study3a_design.jsonl"
LOG_INVFOLD = V3_ROOT / "logs" / "study3a_invfold.jsonl"
LOG_REFOLD = V3_ROOT / "logs" / "study3a_refold.jsonl"

REMOTE = os.environ.get("REMOTE_GPU_HOST", "user@gpu-host")
REMOTE_PY = os.environ.get("REMOTE_GPU_PY", "python3")
REMOTE_V3 = os.environ.get("REMOTE_WORK_DIR", "./remote_work")
REMOTE_EVAL = os.environ.get("REMOTE_EVAL_SCRIPT", "./remote_eval.py")

MODELS = ["claude-opus-5-5", "gemini-4-neon"]

DESIGN_SPECS = [
    {"id": "A1_3helix_72", "fold_class": "all_alpha", "L": 72, "spec": "a compact de novo 3-helix bundle monomer (72 residues: three right-handed alpha-helices of ~21 aa connected by two short 4-5 aa loops, inter-helix spacing ~9.5-10.5 A)"},
    {"id": "A2_4helix_88", "fold_class": "all_alpha", "L": 88, "spec": "a compact de novo 4-helix antiparallel bundle monomer (88 residues: four right-handed alpha-helices of ~19 aa arranged in a compact square bundle with inter-helix spacing ~9.5-10.5 A and 3-4 aa loops)"},
    {"id": "A3_3helix_81", "fold_class": "all_alpha", "L": 81, "spec": "a compact de novo elongated 3-helix bundle monomer (81 residues: three right-handed alpha-helices of ~24 aa with gentle supercoil twist and 4-5 aa loops)"},
    {"id": "M1_ferredoxin_78", "fold_class": "alpha_beta", "L": 78, "spec": "a compact de novo ferredoxin-like (beta-alpha-beta-beta-alpha-beta) alpha/beta monomer (78 residues: 4-stranded twisted antiparallel beta-sheet packed on one face by two right-handed alpha-helices)"},
    {"id": "M2_betagrasp_76", "fold_class": "alpha_beta", "L": 76, "spec": "a compact de novo beta-grasp / ubiquitin-like alpha/beta monomer (76 residues: 4-stranded mixed twisted beta-sheet with one diagonal right-handed alpha-helix packed against the sheet)"},
    {"id": "M3_rossmann_84", "fold_class": "alpha_beta", "L": 84, "spec": "a compact de novo Rossmann-like (beta-alpha-beta-alpha-beta) alpha/beta monomer (84 residues: 3-stranded parallel twisted beta-sheet flanked by two right-handed alpha-helices)"},
    {"id": "B1_sh3_68", "fold_class": "all_beta", "L": 68, "spec": "a compact de novo 5-stranded all-beta barrel / SH3-like fold (68 residues: two orthogonal twisted antiparallel beta-sheets enclosing a compact hydrophobic core)"},
    {"id": "B2_igsandwich_80", "fold_class": "all_beta", "L": 80, "spec": "a compact de novo 6-stranded all-beta sandwich (Ig-like fold, 80 residues: two 3-stranded twisted antiparallel beta-sheets packed face-to-face ~9.5-10.5 A apart)"},
    {"id": "B3_greekkey_72", "fold_class": "all_beta", "L": 72, "spec": "a compact de novo 4-stranded twisted all-beta Greek-key sheet/barrel monomer (72 residues: four antiparallel twisted beta-strands with tight beta-hairpin turns and inter-strand H-bonding ~4.8 A)"},
]

SYS_GENERAL = """You are an expert computational structural biologist solving protein modeling tasks using reasoning and Python (numpy, scipy).
You have a local Python execution sandbox (25s timeout; numpy and scipy available; no internet or pretrained neural networks).
Write executable ```python``` code to build, analyze, optimize, and verify your output files (save a valid draft by Turn 4 at the latest, then refine if needed).
Inspect your Python verification STDOUT in the next turn and confirm completion with NO new code block by outputting <DONE>ok</DONE>."""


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


def run_stage1_designs():
    jobs = [(m, sp) for m in MODELS for sp in DESIGN_SPECS]

    def run_one(args):
        model, sp = args
        did, L = sp["id"], sp["L"]
        arch_dir = OUT_DIR / "designs" / model / did
        eval_p = arch_dir / "eval.json"
        if eval_p.exists():
            return json.loads(eval_p.read_text())

        prompt = f"""Design {sp['spec']}.

Requirements:
1. Total length MUST be exactly {L} residues (chain A, residue numbers 1..{L}, placeholder residue name ALA).
2. Write a valid standard PDB file named `design.pdb` containing full backbone atoms (N, CA, C, O) for EVERY residue 1..{L} (4*{L} ATOM lines).
3. Ensure physically realistic L-amino acid backbone geometry so ProteinMPNN and ESMFold recognize it as designable:
   - CA-CA ~3.80 A (3.70-3.90 A), peptide C(i)-N(i+1) ~1.33 A, N-CA ~1.46 A, CA-C ~1.52 A, C=O ~1.23 A.
   - Standard right-handed L-alpha-helices (phi~-62, psi~-42 deg), twisted beta-strands (phi~-125, psi~+130 deg), smooth loop closures.
   - Zero steric clashes (non-adjacent CA-CA >= 3.5 A).
4. Write Python code (e.g., internal-coordinate NeRF + smooth loop closure + clash refinement), print geometry verification metrics, save `design.pdb`, and confirm in the next turn with <DONE>ok</DONE>."""

        rec = run_opaque_agent_task(
            task_id=f"s3a_des_{model}_{did}",
            model=model,
            system_prompt=SYS_GENERAL,
            user_prompt=prompt,
            input_files={},
            archive_dir=arch_dir,
            log_jsonl=LOG_DESIGN,
            max_turns=10,
            temperature=0.0,
            max_tokens=4096,
            exec_timeout_s=25,
            required_files=["design.pdb"],
            enforce_two_step_done=True,
        )
        ok = False
        geom = {}
        pdb_p = arch_dir / "design.pdb"
        if pdb_p.exists():
            try:
                _, ca, atoms = parse_backbone_pdb(pdb_p)
                has_bb = all(k in atoms for k in ("N", "CA", "C", "O"))
                geom = geometry_audit(ca, atoms)
                ok = (len(ca) == L) and has_bb
            except Exception as e:
                geom = {"error": repr(e)}
        res = {"model": model, "design_id": did, "fold_class": sp["fold_class"], "L": L, "ok": ok, "turns": rec["n_turns_used"], "geom": geom}
        eval_p.write_text(json.dumps(res, indent=2))
        print(f"[S3A Design] {model:15s} | {did:16s} | ok={ok} clashes={geom.get('clashes_lt32')} bdev={geom.get('bond_max_dev')}")
        return res

    print(f"=== Study 3A Stage 1: De Novo Backbone Design ({len(jobs)} jobs) ===")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(run_one, jobs))
    (OUT_DIR / "stage1_designs.json").write_text(json.dumps(res, indent=2))
    return res


def run_stage2_3_4(design_res):
    ok_designs = [r for r in design_res if r["ok"]]
    # Upload all valid designs to A800 -> ProteinMPNN design
    ssh_run(f"mkdir -p {REMOTE_V3}/data/study3a_designs")
    for r in ok_designs:
        key = f"{r['model']}__{r['design_id']}"
        scp_to(OUT_DIR / "designs" / r["model"] / r["design_id"] / "design.pdb", f"{REMOTE_V3}/data/study3a_designs/{key}.pdb")

    ssh_run(
        f"{REMOTE_PY} {REMOTE_EVAL} mpnn_design "
        f"--pdb_dir {REMOTE_V3}/data/study3a_designs "
        f"--out_json {REMOTE_V3}/results/study3a_mpnn_designs.json --num_seq 4 --temp 0.1"
    )
    mpnn_local = OUT_DIR / "study3a_mpnn_designs.json"
    scp_from(f"{REMOTE_V3}/results/study3a_mpnn_designs.json", mpnn_local)
    mpnn_data = json.loads(mpnn_local.read_text())

    # Stage 3: LLM Inverse Folding on own designs (in opaque sandbox!)
    def run_inv(r):
        model, did, L = r["model"], r["design_id"], r["L"]
        arch_dir = OUT_DIR / "invfold" / model / did
        eval_p = arch_dir / "eval.json"
        if eval_p.exists():
            return json.loads(eval_p.read_text())

        _, ca, atoms = parse_backbone_pdb(OUT_DIR / "designs" / model / did / "design.pdb")
        tmp_p = OUT_DIR / f"_tmp_inv_{model}_{did}.pdb"
        write_ca_or_bb_pdb(tmp_p, "A" * L, ca, atoms)
        bb_txt = tmp_p.read_text()
        tmp_p.unlink(missing_ok=True)

        prompt = f"""You are given a protein backbone structure in `backbone.pdb` (chain A, {L} residues, placeholder ALA, full N/CA/C/O coordinates).
Perform protein inverse folding: design a single {L}-residue amino acid sequence (20 standard amino acids) that folds stably into this exact 3D backbone.
Use Python to compute phi/psi secondary structure, virtual-CB burial/solvent exposure, core volume, and surface charge balance.
Save ONLY the raw {L}-character uppercase sequence (single line, no header) to `sequence.txt`, verify length={L} in STDOUT, and confirm in the next turn with <DONE>ok</DONE>."""

        rec = run_opaque_agent_task(
            task_id=f"s3a_inv_{model}_{did}",
            model=model,
            system_prompt=SYS_GENERAL,
            user_prompt=prompt,
            input_files={"backbone.pdb": bb_txt},
            archive_dir=arch_dir,
            log_jsonl=LOG_INVFOLD,
            max_turns=7,
            temperature=0.0,
            max_tokens=4096,
            exec_timeout_s=20,
            required_files=["sequence.txt"],
            enforce_two_step_done=True,
        )
        seq_str = ""
        ok = False
        sp = arch_dir / "sequence.txt"
        if sp.exists():
            raw = "".join(c for c in sp.read_text().upper() if c in "ACDEFGHIKLMNPQRSTVWY")
            if len(raw) == L:
                seq_str = raw
                ok = True
        out = {"model": model, "design_id": did, "fold_class": r["fold_class"], "L": L, "ok": ok, "sequence": seq_str}
        eval_p.write_text(json.dumps(out, indent=2))
        print(f"[S3A InvFold] {model:15s} | {did:16s} | ok={ok}")
        return out

    print(f"\n=== Study 3A Stage 2-3: LLM Inverse Folding ({len(ok_designs)} backbones) ===")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        inv_res = list(ex.map(run_inv, ok_designs))
    inv_map = {(r["model"], r["design_id"]): r for r in inv_res}

    # Refold ALL MPNN (4/backbone) + LLM invfold sequences with ESMFold API!
    esm_dir = OUT_DIR / "esmfold_pdbs"
    esm_dir.mkdir(parents=True, exist_ok=True)
    des_rows = []
    refold_queue = []
    for r in ok_designs:
        model, did, fc = r["model"], r["design_id"], r["fold_class"]
        key = f"{model}__{did}"
        _, des_ca, _ = parse_backbone_pdb(OUT_DIR / "designs" / model / did / "design.pdb")
        best_mpnn = None
        for si, item in enumerate(mpnn_data[key]["designs"]):
            sid = f"{key}__mpnn{si}"
            epdb = esm_dir / f"{sid}.pdb"
            plddt = esmfold_api(item["seq"], epdb)
            _, eca, _ = parse_backbone_pdb(epdb)
            ev = evaluate_prediction(eca, des_ca)
            row = {"model": model, "design_id": did, "fold_class": fc, "seq_source": f"mpnn{si}", "seq_id": sid, "sequence": item["seq"], "plddt": round(plddt, 3), "sc_tm": ev["tm"], "sc_rmsd": ev["rmsd"], "sc_lddt": ev["lddt"]}
            des_rows.append(row)
            if best_mpnn is None or row["sc_tm"] > best_mpnn["sc_tm"]:
                best_mpnn = row
        refold_queue.append(best_mpnn)
        inv_r = inv_map.get((model, did))
        if inv_r and inv_r["ok"]:
            sid = f"{key}__llminv"
            epdb = esm_dir / f"{sid}.pdb"
            plddt = esmfold_api(inv_r["sequence"], epdb)
            _, eca, _ = parse_backbone_pdb(epdb)
            ev = evaluate_prediction(eca, des_ca)
            row = {"model": model, "design_id": did, "fold_class": fc, "seq_source": "llm_invfold", "seq_id": sid, "sequence": inv_r["sequence"], "plddt": round(plddt, 3), "sc_tm": ev["tm"], "sc_rmsd": ev["rmsd"], "sc_lddt": ev["lddt"]}
            des_rows.append(row)
            if row["sc_tm"] >= 0.45:
                refold_queue.append(row)

    df_des = pd.DataFrame(des_rows)
    df_des.to_csv(OUT_DIR / "study3a_designability_summary.csv", index=False)
    print("\n=== Study 3A Designability (Best MPNN per backbone) by Model & Fold Class ===")
    best_m = df_des[df_des["seq_source"].str.startswith("mpnn")].sort_values("sc_tm", ascending=False).groupby(["model", "design_id"], as_index=False).first()
    print(best_m.groupby(["model", "fold_class"])[["sc_tm", "sc_rmsd", "plddt"]].mean().round(3).to_string())

    # Stage 4: Opaque-Sandbox Blind Forward Folding of own designable sequences!
    # Filter to designable sequences (sc_tm >= 0.50) + all best all-alpha/best per class so we measure exact round-trip drop!
    to_refold = [x for x in refold_queue if x["sc_tm"] >= 0.50]
    if len(to_refold) < 6:
        to_refold = refold_queue

    def run_refold(item):
        model, did, sid, seq = item["model"], item["design_id"], item["seq_id"], item["sequence"]
        L = len(seq)
        arch_dir = OUT_DIR / "refold" / sid
        eval_p = arch_dir / "eval.json"
        if eval_p.exists():
            return json.loads(eval_p.read_text())

        prompt = f"""Predict the full 3D CA backbone structure of this monomeric protein (length L={L}) from its amino acid sequence alone.
Sequence (1..{L}, also in `sequence.txt`):
{seq}

No 3D coordinates, homologs, or structural hints are provided. Use biophysical reasoning and Python (numpy, scipy) to construct and optimize your best 3D CA model, save `pred_ca.npy` (shape ({L}, 3)) and `pred.pdb`, verify geometry in STDOUT, and confirm in the next turn with <DONE>ok</DONE>."""

        rec = run_opaque_agent_task(
            task_id=f"s3a_ref_{sid}",
            model=model,
            system_prompt=SYS_GENERAL,
            user_prompt=prompt,
            input_files={"sequence.txt": seq + "\n"},
            archive_dir=arch_dir,
            log_jsonl=LOG_REFOLD,
            max_turns=10,
            temperature=0.0,
            max_tokens=4096,
            exec_timeout_s=25,
            required_files=["pred_ca.npy"],
            enforce_two_step_done=True,
        )
        _, des_ca, _ = parse_backbone_pdb(OUT_DIR / "designs" / model / did / "design.pdb")
        _, esm_ca, _ = parse_backbone_pdb(esm_dir / f"{sid}.pdb")
        pred_ca = None
        if (arch_dir / "pred_ca.npy").exists():
            try:
                arr = np.load(arch_dir / "pred_ca.npy")
                if arr.shape == (L, 3) and np.all(np.isfinite(arr)):
                    pred_ca = arr.astype(np.float64)
            except Exception:
                pass
        res = {**item, "ok": False, "tm_vs_design": 0.0, "tm_vs_esm": 0.0, "lddt_vs_esm": 0.0}
        if pred_ca is not None:
            write_ca_or_bb_pdb(arch_dir / "pred_clean.pdb", seq, pred_ca)
            ev_d = evaluate_prediction(pred_ca, des_ca)
            ev_e = evaluate_prediction(pred_ca, esm_ca)
            res.update({
                "ok": True,
                "tm_vs_design": ev_d["tm"], "rmsd_vs_design": ev_d["rmsd"],
                "tm_vs_esm": ev_e["tm"], "tm_best_hand_vs_esm": ev_e["tm_best_hand"],
                "rmsd_vs_esm": ev_e["rmsd"], "lddt_vs_esm": ev_e["lddt"],
            })
        eval_p.write_text(json.dumps(res, indent=2))
        print(f"[S3A Refold] {sid:34s} | scTM={item['sc_tm']:.3f} -> LLM TM={res['tm_vs_esm']:.3f} lDDT={res['lddt_vs_esm']:.3f}")
        return res

    print(f"\n=== Study 3A Stage 4: Blind Round-Trip Refolding ({len(to_refold)} designable sequences) ===")
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        ref_res = list(ex.map(run_refold, to_refold))
    df_ref = pd.DataFrame(ref_res)
    df_ref.to_csv(OUT_DIR / "study3a_roundtrip_summary.csv", index=False)
    print("\n=== Study 3A Round-Trip Asymmetry Summary ===")
    print(df_ref.groupby(["model", "fold_class"])[["sc_tm", "tm_vs_design", "tm_vs_esm", "lddt_vs_esm"]].mean().round(3).to_string())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    design_res = run_stage1_designs()
    run_stage2_3_4(design_res)


if __name__ == "__main__":
    main()
