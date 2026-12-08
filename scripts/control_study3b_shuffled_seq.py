"""Control B2 (Major 4 Causal Control): Sequence-Shuffled Negative Control on Study 3B (sigma0).

Tests BOTH frontier families (`claude-opus-5-5`, `gemini-4-neon`) on the EXACT same 8 x 4 crystal
backbones from Study 3B (sigma0), replacing the true amino acid sequence with a deterministic
randomly shuffled permutation (identical length L and exact amino-acid composition, destroyed
sequence-to-structure register!).
If models were merely spotting 'whole monomer vs. cropped fragment' structural artifacts,
accuracy would remain high (~94%); if models genuinely match sequence-to-structure compatibility,
accuracy must drop dramatically toward 25% chance!
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.sandbox import run_opaque_agent_task

V3_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = V3_ROOT / "results" / "study3b_natural_funnel" / "shuffled_control"
LOG_PATH = V3_ROOT / "logs" / "study3b_shuffled_control.jsonl"
MODELS = ["claude-opus-5-5", "gemini-4-neon"]

SYS_PROMPT = """You are an expert computational structural biologist evaluating candidate protein folds using biophysical principles and Python (numpy, scipy).
You have a local Python execution sandbox (25s timeout; numpy and scipy available; no internet or pretrained neural networks).
Write executable ```python``` code to analyze the candidate structures against the sequence, save `prediction.json` with keys `top1` ("A", "B", "C", or "D"), `ranking` (list of 4 letters), and `scores` (dict of A..D).
Inspect your Python STDOUT in the next turn and confirm your final choice with NO new code block by outputting <DONE>A</DONE>, <DONE>B</DONE>, <DONE>C</DONE>, or <DONE>D</DONE>."""


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    coh = json.loads((V3_ROOT / "results/study3b_natural_funnel/study3b_cohort.json").read_text())
    specs = coh["specs"]

    jobs = []
    for m in MODELS:
        for tid, td in specs.items():
            jobs.append((m, tid, td))

    def run_one(args):
        model, tid, td = args
        L = td["L"]
        orig_seq = td["seq"]
        rng = np.random.default_rng(abs(hash(("shuffle_s3b_v1", tid))) % (2**32))
        chars = list(orig_seq)
        rng.shuffle(chars)
        shuf_seq = "".join(chars)
        si = td["sigmas"]["sigma0"]
        nat_l = si["native_letter"]

        arch_dir = OUT_DIR / model / tid
        eval_p = arch_dir / "eval.json"
        if eval_p.exists():
            return json.loads(eval_p.read_text())

        in_files = {"sequence.txt": shuf_seq + "\n"}
        for l in ("A", "B", "C", "D"):
            in_files[f"cand_{l}.pdb"] = Path(si["key_map"][l]["pdb_local"]).read_text()

        prompt = f"""You are given a monomeric protein amino acid sequence (length L={L}, in `sequence.txt`):
{shuf_seq}

And four candidate 3D backbone structures (`cand_A.pdb`, `cand_B.pdb`, `cand_C.pdb`, `cand_D.pdb`; placeholder ALA residues, matched in length and compactness).
Determine which single candidate backbone best matches this amino acid sequence using Python biophysical scoring (secondary-structure propensity, hydrophobic core burial, amphipathic packing, local contacts).
Save `prediction.json` with `top1` ("A"/"B"/"C"/"D"), `ranking`, and `scores`, inspect STDOUT, and confirm in the next turn with <DONE>A</DONE>, <DONE>B</DONE>, <DONE>C</DONE>, or <DONE>D</DONE>."""

        rec = run_opaque_agent_task(
            task_id=f"s3b_shuf_{model}_{tid}",
            model=model,
            system_prompt=SYS_PROMPT,
            user_prompt=prompt,
            input_files=in_files,
            archive_dir=arch_dir,
            log_jsonl=LOG_PATH,
            max_turns=6,
            temperature=0.0,
            max_tokens=4096,
            exec_timeout_s=25,
            required_files=["prediction.json"],
            done_json_check=("prediction.json", "top1"),
            enforce_two_step_done=True,
        )
        ok = False
        pred = None
        done_match = False
        jp = arch_dir / "prediction.json"
        if jp.exists():
            try:
                jd = json.loads(jp.read_text())
                p = str(jd.get("top1", "")).strip().upper()
                if p in ("A", "B", "C", "D"):
                    pred = p
                    ok = True
                    done_match = (str(rec.get("done_payload") or "").strip().upper() == p)
            except Exception:
                pass
        res = {
            "model": model, "target_id": tid, "L": L,
            "native_letter": nat_l, "pred_top1": pred,
            "ok": ok, "done_match": done_match,
            "picked_native": (pred == nat_l) if ok else False,
            "turns": rec["n_turns_used"],
        }
        eval_p.write_text(json.dumps(res, indent=2))
        print(f"[Shuffled Ctrl] {model:16s} | {tid} | nat={nat_l} pred={pred} picked_nat={res['picked_native']}")
        return res

    print(f"=== Control B2: Shuffled-Sequence Negative Control ({len(jobs)} jobs) ===")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(run_one, jobs))
    df = pd.DataFrame(res)
    df.to_csv(OUT_DIR / "study3b_shuffled_summary.csv", index=False)
    for m in MODELS:
        sub = df[(df["model"] == m) & (df["ok"] == True)]
        k = int(sub["picked_native"].sum())
        n = len(sub)
        print(f"  {m:16s}: picked native under SHUFFLED seq = {k}/{n} ({100*k/n:.1f}%)")
    tot = df[df["ok"] == True]
    k, n = int(tot["picked_native"].sum()), len(tot)
    print(f"  POOLED SHUFFLED (chance=25%): {k}/{n} ({100*k/n:.1f}%) | binom p vs 25% = {stats.binomtest(k, n, 0.25, alternative='greater').pvalue:.4f}")


if __name__ == "__main__":
    main()
