"""Faithful reproduction of OpenAI GPT-6 Report (Section 4.1 & 8.1) intrinsic monomer folding baseline.

Settings matching Section 8.1:
- Input: amino acid sequence ONLY (no PDB ID, no title, no hints).
- Tools: general Python execution (numpy, scipy, torch, Biopython) inside an isolated
  offline directory with zero network access and zero pretrained protein models.
- Output: backbone PDB file `pred.pdb` containing (N, CA, C, O) atoms for all L residues.
- Supports both:
  - `mode="vanilla"`: clean neutral task prompt faithful to Section 4.1.
  - `mode="enhanced"`: strong biophysical/algorithmic prompt engineering baseline to
    isolate prompt effects from TriFold's architectural contributions.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from llmfold.eval.metrics import load_backbone_pdb
from llmfold.llm.client import LLMClient, UsageTracker
from llmfold.utils.sandbox import run_sandboxed_python

RUN_PYTHON_TOOL = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": (
            "Execute a Python 3 script in the isolated local working directory. "
            "Standard libraries plus numpy, scipy, torch, and Biopython are installed. "
            "Network access is disabled. Files written to the current directory persist across calls."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python 3 source code to execute.",
                }
            },
            "required": ["code"],
        },
    },
}

VANILLA_SYSTEM_PROMPT = (
    "You are an expert structural biologist and computational physicist solving monomer "
    "protein structure prediction from amino acid sequence alone. "
    "You have access to a local offline Python execution tool (`run_python` with numpy, scipy, "
    "torch, and Biopython). You do NOT have internet access or pretrained protein models. "
    "Your goal is to predict accurate 3D coordinates of all backbone atoms (N, CA, C, O) for "
    "every residue in the input sequence and save the final structure to `pred.pdb` in the "
    "current working directory. Ensure `pred.pdb` has valid PDB ATOM records for N, CA, C, O "
    "for all residues 1..L with proper peptide bond geometry and no NaN values. "
    "Once `pred.pdb` is written and verified, stop calling tools and summarize your final fold."
)

ENHANCED_SYSTEM_PROMPT = (
    VANILLA_SYSTEM_PROMPT
    + "\n\nRecommended scientific workflow:\n"
    "1. Analyze the sequence carefully for secondary structure elements (alpha-helices, beta-strands, "
    "turns), amphipathic periodicity, conserved motifs, hydrophobic core residues, and likely fold topology.\n"
    "2. Express your structural plan as explicit geometric constraints (ideal backbone bond lengths/angles, "
    "Ramachandran dihedral basins, H-bond distances ~2.9 A for helices and beta-strand pairings, "
    "hydrophobic core packing, and steric clash repulsion).\n"
    "3. Use numerical optimization / multi-start sampling in Python (numpy/scipy/torch) to generate "
    "multiple candidate folds, refine local geometry, check consensus across candidates, and eliminate clashes.\n"
    "4. Verify peptide C-N bond lengths (~1.33 A), CA-CA spacing (~3.8 A), zero steric clashes, and exact "
    "residue count before finalizing `pred.pdb`."
)


def run_openai_baseline(
    client: LLMClient,
    target_id: str,
    sequence: str,
    workdir: Path,
    mode: str = "vanilla",
    reasoning_effort: str = "medium",
    max_turns: int = 10,
    max_completion_tokens: int = 8192,
    python_timeout_s: int = 60,
    msa_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the OpenAI-style intrinsic coding agent on a single monomer target.

    Executes inside a fresh anonymous temp directory (no target/PDB ID in path)
    so the agent cannot infer target identity from CWD or error messages.
    If `msa_path` is provided, copies the header-stripped sequence-only alignment
    into the anonymous working directory as `msa.a3m` for a fair matched MSA control.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    final_pdb = workdir / "pred.pdb"
    if final_pdb.exists():
        final_pdb.unlink()

    anon_dir = Path(tempfile.mkdtemp(prefix="fold_work_"))
    pred_pdb = anon_dir / "pred.pdb"
    has_msa = False
    if msa_path is not None and Path(msa_path).exists():
        shutil.copy2(Path(msa_path), anon_dir / "msa.a3m")
        has_msa = True

    L = len(sequence)
    sys_prompt = VANILLA_SYSTEM_PROMPT if mode == "vanilla" else ENHANCED_SYSTEM_PROMPT
    if has_msa:
        sys_prompt = sys_prompt.replace(
            "from amino acid sequence alone.",
            "from amino acid sequence and an anonymized, header-stripped multiple sequence alignment (`msa.a3m`).",
        )
    msa_note = (
        "\n\nAn anonymized, header-stripped multiple sequence alignment (pure homologous sequences, "
        "no protein names or templates) is provided in the current working directory as `msa.a3m` "
        "(FASTA/A3M format, first entry `>seq_0` is the query sequence). You may analyze `msa.a3m` "
        "in Python (e.g., conservation, coevolution / direct coupling analysis) to aid structure prediction."
        if has_msa
        else ""
    )
    user_prompt = (
        f"Predict the 3D backbone structure (atoms N, CA, C, O) of the following monomeric protein "
        f"(length {L} residues) from its amino acid sequence"
        f"{' and the provided anonymous MSA (`msa.a3m`)' if has_msa else ' alone'}:\n\n"
        f"{sequence}{msa_note}\n\n"
        f"Write the final predicted backbone structure to `pred.pdb` (chain A, residues 1 to {L}, "
        f"4 backbone atoms N, CA, C, O per residue) and verify it with Python before concluding."
    )

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]

    tracker = UsageTracker()
    python_runs = 0
    python_errors = 0
    t_start = time.time()
    trace: List[Dict[str, Any]] = []

    for turn in range(1, max_turns + 1):
        # If penultimate turn and no pred.pdb yet, gently nudge to write pred.pdb
        if turn == max_turns and not pred_pdb.exists():
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "This is your final turn. Please immediately write your best complete "
                        f"{L}-residue backbone (N, CA, C, O) to `pred.pdb` via `run_python`."
                    ),
                }
            )

        resp = client.chat(
            messages=messages,
            tools=[RUN_PYTHON_TOOL],
            reasoning_effort=reasoning_effort,
            max_completion_tokens=max_completion_tokens,
            tracker=tracker,
            tag=f"{mode}_turn{turn}",
        )

        assistant_msg: Dict[str, Any] = {"role": "assistant", "content": resp["content"] or ""}
        if resp["tool_calls"]:
            assistant_msg["tool_calls"] = resp["tool_calls"]
        messages.append(assistant_msg)
        trace.append(
            {
                "turn": turn,
                "content_preview": (resp["content"] or "")[:500],
                "num_tool_calls": len(resp["tool_calls"]),
                "completion_tokens": resp["completion_tokens"],
            }
        )

        if not resp["tool_calls"]:
            # Check if pred.pdb exists and is valid; if not and turns remain, ask to save it
            if pred_pdb.exists():
                try:
                    load_backbone_pdb(pred_pdb, expected_seq=sequence)
                    break
                except Exception as e:
                    if turn < max_turns:
                        safe_err = str(e).replace(str(anon_dir), ".")
                        messages.append(
                            {
                                "role": "user",
                                "content": f"`pred.pdb` failed validation ({safe_err}). Please fix it using `run_python`.",
                            }
                        )
                        continue
                    break
            else:
                if turn < max_turns:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"`pred.pdb` was not found in the working directory. "
                                f"Please use `run_python` to generate and save a valid {L}-residue `pred.pdb`."
                            ),
                        }
                    )
                    continue
                break

        for tc in resp["tool_calls"]:
            fn_name = tc["function"]["name"]
            if fn_name != "run_python":
                tool_out = f"Unknown tool: {fn_name}"
            else:
                try:
                    args = json.loads(tc["function"]["arguments"])
                    code = args.get("code", "")
                except Exception as e:
                    code = ""
                    tool_out = f"Failed to parse tool arguments: {e}"
                if code:
                    python_runs += 1
                    rc, out, err = run_sandboxed_python(code, workdir=anon_dir, timeout_s=python_timeout_s)
                    if rc != 0:
                        python_errors += 1
                    tool_out = f"Exit code: {rc}\nSTDOUT:\n{out}\nSTDERR:\n{err}"[:12000]
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": tool_out,
                }
            )

    valid = False
    error_msg = None
    if pred_pdb.exists():
        shutil.copy2(pred_pdb, final_pdb)
        try:
            load_backbone_pdb(final_pdb, expected_seq=sequence)
            valid = True
        except Exception as e:
            error_msg = str(e)
    else:
        error_msg = "pred.pdb not generated"

    # Clean up anonymous temp directory
    shutil.rmtree(anon_dir, ignore_errors=True)

    wall_s = round(time.time() - t_start, 3)
    result = {
        "target_id": target_id,
        "method": f"baseline_{mode}",
        "model": client.model,
        "reasoning_effort": reasoning_effort,
        "valid": valid,
        "valid_pdb": valid,
        "error": error_msg,
        "pred_pdb": str(final_pdb) if final_pdb.exists() else None,
        "python_runs": python_runs,
        "python_errors": python_errors,
        "turns": len(trace),
        "elapsed_s": wall_s,
        "total_wall_time_s": wall_s,
        "usage": tracker.to_dict(),
        "trace": trace,
    }
    (workdir / "run_meta.json").write_text(json.dumps(result, indent=2))
    return result
