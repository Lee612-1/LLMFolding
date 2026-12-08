"""Formal Study 2: Anchoring Phase Transition & Zero-Coordinate Contact-Graph Causal Decoupling.

Non-cherry-picked cohort: ALL 12 compact-to-medium strictly-2026 novel single-sequence-foldable
monomers (83 <= L <= 192, strict_novel_lt30_pre2026 == True, ESMFold TM >= 0.65, mean ESMFold TM = 0.916):
  21NG_A (83, a/b), 28OJ_A (87, a/b), 31KJ_A (96, a/b, 0 Pfam), 9U8N_A (96, all-b, 0 Pfam),
  9NWG_A (99, all-b), 21WR_A (121, all-b, 0 Pfam), 10UV_A (137, all-b, 0 Pfam),
  9R6V_A (139, all-b), 9ZR2_A (142, a/b), 9ZFQ_A (170, all-b), 10CW_A (178, a/b, 0 Pfam),
  9HQW_A (192, all-a, 0 Pfam).

Evaluates BOTH frontier model families (`claude-opus-5-5`, `gemini-4-neon`) inside strictly opaque
`/tmp/sb_<hash>/` sandboxes across 6 controlled information regimes:
  C0_seq_only             : 0% 3D anchors, pure 1D sequence
  C1_gap12_anchored       : ~88-94% 3D CA anchors, missing interior 12-aa contiguous segment
  C2_gap30_anchored       : ~70-84% 3D CA anchors, missing interior 30-aa contiguous segment
  C3_sparse20_anchors     : 20% sparse global CA landmarks (every 5th residue), 80% missing
  C4_oracle_binary_contact: ZERO 3D coords! Sequence + true binary CA contacts (|i-j|>=6, d<8.0 A)
  C5_oracle_dist_contact  : ZERO 3D coords! Sequence + exact native distances for contacts (|i-j|>=6, d<8.0 A)
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.metrics import evaluate_prediction, kabsch_align, parse_backbone_pdb, write_ca_or_bb_pdb
from lib.sandbox import run_opaque_agent_task

V3_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).resolve().parents[1] / "data/confirm160_manifest.csv"
OUT_DIR = V3_ROOT / "results" / "study2_anchoring"
LOG_PATH = V3_ROOT / "logs" / "study2_anchoring.jsonl"

MODELS = ["claude-opus-5-5", "gemini-4-neon"]
TARGETS = [
    "21NG_A", "28OJ_A", "31KJ_A", "9U8N_A", "9NWG_A", "21WR_A",
    "10UV_A", "9R6V_A", "9ZR2_A", "9ZFQ_A", "10CW_A", "9HQW_A",
]
CONDITIONS = [
    "C0_seq_only",
    "C1_gap12_anchored",
    "C2_gap30_anchored",
    "C3_sparse20_anchors",
    "C4_oracle_binary_contact",
    "C5_oracle_dist_contact",
]

SYSTEM_PROMPT = """You are an expert computational structural biologist solving protein 3D structure prediction using reasoning and Python (numpy, scipy).
You have a local Python execution sandbox (25s timeout per code block; numpy and scipy are available; no internet and no pretrained neural networks).
Write executable ```python``` code to construct, optimize, and verify your 3D CA coordinates, saving `pred_ca.npy` (float64 array of shape (L, 3), in Angstroms) and `pred.pdb` (save a valid draft by Turn 4 at the latest, then refine if needed).
Verify in Python that `pred_ca.npy` has shape (L, 3), finite values, sequential CA-CA ~3.8 A, zero steric clashes, and proper right-handed L-protein chirality.
After observing your Python verification STDOUT in the next turn, confirm completion with NO new code block by outputting <DONE>ok</DONE>."""


def get_contacts(ca: np.ndarray, cutoff: float = 8.0, min_sep: int = 6):
    L = len(ca)
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    pairs = []
    for i in range(L):
        for j in range(i + min_sep, L):
            if dmat[i, j] < cutoff:
                pairs.append((i + 1, j + 1, round(float(dmat[i, j]), 2)))
    return pairs


def load_targets():
    df = pd.read_csv(MANIFEST).set_index("target_id")
    out = {}
    for tid in TARGETS:
        row = df.loc[tid]
        seq, ca, _ = parse_backbone_pdb(Path(row["pdb_path"]))
        d = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
        L = len(ca)
        hf = float(np.mean([1 if (4.6 <= d[i, i + 3] <= 6.0 and 5.5 <= d[i, i + 4] <= 7.0) else 0 for i in range(L - 4)]))
        ef = float(np.mean([1 if (d[i, i + 2] >= 6.0 and d[i, i + 3] >= 8.5) else 0 for i in range(L - 4)]))
        cls = "all_alpha" if (hf >= 0.40 and ef < 0.15) else ("all_beta" if (ef >= 0.45 and hf < 0.15) else "alpha_beta")
        out[tid] = {"target_id": tid, "seq": seq, "ca": ca, "L": L, "fold_class": cls, "helix_frac": round(hf, 3), "strand_frac": round(ef, 3)}
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmap = load_targets()
    jobs = [(m, tid, cond) for m in MODELS for tid in TARGETS for cond in CONDITIONS]

    def run_one(args):
        model, tid, cond = args
        tinfo = tmap[tid]
        seq, true_ca, L = tinfo["seq"], tinfo["ca"], tinfo["L"]
        arch_dir = OUT_DIR / "runs" / model / tid / cond
        eval_p = arch_dir / "eval.json"
        if eval_p.exists():
            return json.loads(eval_p.read_text())

        input_files = {"sequence.txt": seq + "\n"}
        gap_slice = None
        anchor_indices = None

        if cond == "C0_seq_only":
            prompt = f"""Predict the full 3D CA backbone structure of this monomeric protein (length L={L}) from its amino acid sequence alone.
Sequence (1..{L}, also in `sequence.txt`):
{seq}

No 3D coordinates or contact constraints are provided. Use biophysical principles and Python (numpy, scipy) to build and optimize your best 3D CA model, save `pred_ca.npy` (shape ({L}, 3)) and `pred.pdb`, inspect verification STDOUT, and then confirm with <DONE>ok</DONE>."""

        elif cond in ("C1_gap12_anchored", "C2_gap30_anchored"):
            gap_len = 12 if cond == "C1_gap12_anchored" else 30
            start = (L - gap_len) // 2
            end = start + gap_len
            gap_slice = (start, end)
            anchor_indices = [i for i in range(L) if not (start <= i < end)]
            anchors = {str(i + 1): [round(float(x), 3) for x in true_ca[i]] for i in anchor_indices}
            input_files["anchors_ca.json"] = json.dumps(anchors, indent=2)
            prompt = f"""Predict the missing 3D CA coordinates for a contiguous interior segment of this protein (length L={L}).
Sequence (1..{L}, also in `sequence.txt`):
{seq}

Given: `anchors_ca.json` contains the EXACT native 3D CA coordinates (in Angstroms) for ALL residues EXCEPT the missing contiguous segment of length {gap_len}: residues {start+1} through {end} (1-indexed, inclusive).
Keep all given anchor coordinates FIXED at their input positions, predict the missing residues {start+1}..{end} with clash-free, physically realistic geometry, save the complete ({L}, 3) array to `pred_ca.npy` and `pred.pdb`, inspect STDOUT, and confirm with <DONE>ok</DONE>."""

        elif cond == "C3_sparse20_anchors":
            anchor_indices = sorted(set(list(range(0, L, 5)) + [L - 1]))
            anchors = {str(i + 1): [round(float(x), 3) for x in true_ca[i]] for i in anchor_indices}
            input_files["anchors_ca.json"] = json.dumps(anchors, indent=2)
            prompt = f"""Reconstruct the complete 3D CA backbone of this protein (length L={L}) given sparse 3D anchor coordinates.
Sequence (1..{L}, also in `sequence.txt`):
{seq}

Given: `anchors_ca.json` contains the EXACT native 3D CA coordinates for {len(anchor_indices)} sparse landmark residues (~20% of the chain, roughly every 5th residue plus termini). The remaining {L - len(anchor_indices)} residues are missing.
Keep anchor residues at/near their exact input coordinates and reconstruct all {L} residues with realistic protein geometry (CA-CA ~3.8 A, zero clashes, L-chirality). Save `pred_ca.npy` and `pred.pdb`, inspect STDOUT, and confirm with <DONE>ok</DONE>."""

        elif cond == "C4_oracle_binary_contact":
            pairs = get_contacts(true_ca, cutoff=8.0, min_sep=6)
            bin_pairs = [[i, j] for i, j, _ in pairs]
            input_files["contacts_binary.json"] = json.dumps(bin_pairs)
            prompt = f"""Reconstruct the complete 3D CA backbone of this protein (length L={L}) from its amino acid sequence and native binary CA-CA contact graph (NO 3D coordinates are provided).
Sequence (1..{L}, also in `sequence.txt`):
{seq}

Given: `contacts_binary.json` contains ALL {len(bin_pairs)} native non-local CA-CA contact pairs [i, j] (1-indexed, |i-j| >= 6) with true Euclidean CA-CA distance < 8.0 A. All non-listed pairs with |i-j| >= 6 have distance >= 8.0 A.
Note: Binary contacts alone are invariant to mirror reflection, so enforce proper right-handed L-protein chirality (right-handed alpha-helices / right-handed beta-twist) in addition to CA-CA ~3.8 A, contacts < 8.0 A, and non-contacts >= 8.0 A.
Use Python (e.g. MDS/spectral init + scipy L-BFGS-B) to solve for all {L} CA coordinates, save `pred_ca.npy` and `pred.pdb`, inspect STDOUT, and confirm with <DONE>ok</DONE>."""

        elif cond == "C5_oracle_dist_contact":
            pairs = get_contacts(true_ca, cutoff=8.0, min_sep=6)
            dist_pairs = [[i, j, d] for i, j, d in pairs]
            input_files["contacts_dist.json"] = json.dumps(dist_pairs)
            prompt = f"""Reconstruct the complete 3D CA backbone of this protein (length L={L}) from its amino acid sequence and exact native CA-CA contact distances (NO 3D coordinates are provided).
Sequence (1..{L}, also in `sequence.txt`):
{seq}

Given: `contacts_dist.json` contains ALL {len(dist_pairs)} native non-local CA-CA contact triples [i, j, dist_A] (1-indexed, |i-j| >= 6, dist < 8.0 A). All non-listed pairs with |i-j| >= 6 have distance >= 8.0 A.
Note: Pairwise distances are invariant to mirror reflection, so check and enforce proper right-handed L-protein chirality (right-handed helices / beta-sheet twist) in addition to exact contact distances, CA-CA ~3.8 A, and non-contacts >= 8.0 A.
Use Python (MDS/shortest-path init + scipy L-BFGS-B) to solve for all {L} CA coordinates, save `pred_ca.npy` and `pred.pdb`, inspect STDOUT, and confirm with <DONE>ok</DONE>."""
        else:
            raise ValueError(cond)

        rec = run_opaque_agent_task(
            task_id=f"s2_{model}_{tid}_{cond}",
            model=model,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            input_files=input_files,
            archive_dir=arch_dir,
            log_jsonl=LOG_PATH,
            max_turns=9,
            temperature=0.0,
            max_tokens=4096,
            exec_timeout_s=25,
            required_files=["pred_ca.npy"],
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
            "model": model, "target_id": tid, "fold_class": tinfo["fold_class"], "cond": cond, "L": L,
            "ok": False, "turns": rec["n_turns_used"], "opaque_sandbox_id": rec["opaque_sandbox_id"],
        }
        if pred_ca is not None:
            write_ca_or_bb_pdb(arch_dir / "pred_clean.pdb", seq, pred_ca)
            ev = evaluate_prediction(pred_ca, true_ca)
            res.update({"ok": True, **ev})
            if gap_slice is not None and anchor_indices is not None:
                s, e = gap_slice
                w = np.zeros(L, dtype=np.float64); w[anchor_indices] = 1.0
                p_al, _ = kabsch_align(pred_ca, true_ca, weights=w)
                res["gap_rmsd_anchor_frame"] = round(float(np.sqrt(np.mean(np.sum((p_al[s:e] - true_ca[s:e]) ** 2, axis=-1)))), 3)
                _, rloc = kabsch_align(pred_ca[s:e], true_ca[s:e])
                res["gap_rmsd_local"] = round(rloc, 3)
            elif anchor_indices is not None:
                unanc = [i for i in range(L) if i not in set(anchor_indices)]
                w = np.zeros(L, dtype=np.float64); w[anchor_indices] = 1.0
                p_al, _ = kabsch_align(pred_ca, true_ca, weights=w)
                res["unanchored_rmsd_anchor_frame"] = round(float(np.sqrt(np.mean(np.sum((p_al[unanc] - true_ca[unanc]) ** 2, axis=-1)))), 3)

        eval_p.write_text(json.dumps(res, indent=2))
        print(f"[S2] {model:15s} | {tid:6s} | {cond:24s} | ok={res['ok']} TM={res.get('tm',0):.3f} (bestH={res.get('tm_best_hand',0):.3f}) lDDT={res.get('lddt',0):.3f}")
        return res

    print(f"=== Formal Study 2: Anchoring & Contact Decoupling ({len(jobs)} jobs: {len(MODELS)} models x {len(TARGETS)} 2026-novel x {len(CONDITIONS)} conds) ===")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(run_one, jobs))
    df = pd.DataFrame(results)
    df.to_csv(OUT_DIR / "study2_anchoring_summary.csv", index=False)
    ok_df = df[df["ok"] == True]
    print("\n=== Study 2 Valid-Run Means by Model & Condition ===")
    print(ok_df.groupby(["model", "cond"])[["tm", "tm_best_hand", "lddt", "rmsd", "lr_contact_f1", "mirror_flipped"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
