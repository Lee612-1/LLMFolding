"""TriFold Agent: General-Purpose LLM + Offline Python + AlphaFold-Inspired `trifold_kit`.

Runs inside the EXACT same anonymous, zero-network Python sandbox as `openai_baseline.py`
with ZERO pretrained protein neural networks, ZERO external databases, and matched turn/token
budgets. The sole architectural upgrade is providing `trifold_kit` — our pure-math/classical-
physics differentiable folding toolkit (Sequence Biophysics, Triangle Bound Smoothing,
Dual-Enantiomer SE(3) Rigid Residue-Gas, Levitt-1976 / Miyazawa-Jernigan-1996 Packing,
Quantitative 3D Diagnostics, and Ensemble Consensus Polish) — plus a structured 3-cycle
AlphaFold-inspired reasoning protocol.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from llmfold.baselines.openai_baseline import RUN_PYTHON_TOOL
from llmfold.eval.metrics import load_backbone_pdb
from llmfold.llm.client import LLMClient, UsageTracker
from llmfold.utils.sandbox import run_sandboxed_python

SRC_ROOT = str(Path(__file__).resolve().parents[2])  # .../src so `import llmfold.trifold.trifold_kit as tk` works


@dataclass
class TriFoldAgentConfig:
    solver_type: str = "se3"                # "se3" or "torsion" (ablation)
    use_triangle_smoothing: bool = True     # ablation flag
    use_mj96: bool = True                   # ablation flag (Levitt SC + Miyazawa-Jernigan 1996)
    use_hierarchical_se3: bool = True       # ablation flag (Level-1 Rigid-SSE SE3 -> Level-2 Residue-Gas)
    use_recycling_protocol: bool = True     # ablation flag (multi-round vs 1-shot)
    reasoning_effort: str = "medium"
    max_turns: int = 10
    max_completion_tokens: int = 8192
    python_timeout_s: int = 90
    tag: str = "trifold_agent"


def _build_system_prompt(cfg: TriFoldAgentConfig) -> str:
    solver_note = (
        f"IMPORTANT: Always pass `solver_type={cfg.solver_type!r}`, "
        f"`use_triangle_smoothing={cfg.use_triangle_smoothing}`, `use_mj96={cfg.use_mj96}`, "
        f"and `use_hierarchical_se3={cfg.use_hierarchical_se3}` to `tk.fold_se3(...)`."
    )
    recycle_note = (
        "Follow this 3-phase AlphaFold-inspired workflow (target 3–5 concise Python calls total):\n"
        "  Phase 1 (Sequence Biophysics & Multi-Hypothesis Topology Planning):\n"
        "    - Call `tk.analyze_sequence(seq)` to inspect exact 1-indexed sequence, hydropathy, Eisenberg "
        "alpha/beta hydrophobic moments, Chou-Fasman hints, tight turns, Cys/Pro/Gly, and repeat lags.\n"
        "    - Formulate 2–3 concrete structural hypotheses (e.g., primary fold topology + alternative "
        "handedness / strand order / helical packing arrangement). Whenever you can specify the 3D "
        "arrangement of SSEs, build a clean coarse right-handed 3D `init_ca` scaffold in Python "
        "(using `tk.make_helix_ca`, `tk.make_strand_ca`, smooth loop interpolation, and Richardson's "
        "right-handed beta-alpha-beta crossover / sheet twist rules) and pass `init_ca=ca, init_ca_weight=0.5` "
        "alongside explicit `sse`, `beta_pairings` (note: multi-strand sheets auto-select H-bond parity!), "
        "`sse_contacts`, and 20–50 dense `contacts` (hydrophobic core CB pairs + barrel separation bounds).\n"
        "  Phase 2 (Triangle Smoothing + Differentiable SE(3) Folding & Quantitative Recycling):\n"
        "    - Fold each hypothesis using `tk.fold_se3(...)` (set `test_both_enantiomers=False` if you are "
        "explicitly testing both left- and right-handed `init_ca` topologies yourself, or `True` otherwise).\n"
        "    - Inspect `res['diagnostics']` across hypotheses (`biophysical_score`, `mj96_energy_per_res`, "
        "`cf_ss_compat`, `nonlocal_hbonds`, `backbone_clashes`, `sidechain_clashes`, `exposed_hydrophobics`, "
        "`sse_packing`, `triangle_contradictions`, `violated_contacts`, `low_confidence_regions`, "
        "`ensemble_consensus_TM`).\n"
        "    - RECYCLE (Round 2–3): Based on those exact 3D diagnostics, revise your winning topology "
        "(fix violated contacts, triangle contradictions, beta-sheet registers, exposed core hydrophobes, "
        "or flipped handedness/crossing angles) and re-fold!\n"
        "  Phase 3 (Ensemble Consensus Polish & Final Verification):\n"
        "    - Polish top converged candidates with `tk.consensus_polish(...)`, pick the highest-quality "
        "physical fold, save to `pred.pdb` via `tk.save_pdb(best_bb, seq, 'pred.pdb')`, and conclude."
        if cfg.use_recycling_protocol
        else "Single-shot mode (no iterative recycling): analyze the sequence, run `tk.fold_se3(...)` ONCE "
        "for your primary hypothesis, save the resulting `best_bb` to `pred.pdb` via `tk.save_pdb(...)`, and stop."
    )

    return (
        "You are an expert structural biologist solving monomer protein structure prediction from "
        "amino acid sequence alone. You have an offline Python execution tool (`run_python` with "
        "numpy, scipy, torch, Biopython) AND our zero-NN, classical-physics differentiable folding "
        "library `llmfold.trifold.trifold_kit` (import as `import llmfold.trifold.trifold_kit as tk`). "
        "You have NO internet access and NO pretrained protein models.\n\n"
        "Available `tk` API:\n"
        "- `tk.analyze_sequence(seq)` -> prints 1-indexed sequence + Kyte-Doolittle, Eisenberg alpha/beta "
        "moments, Chou-Fasman propensities, Pro/Gly/Cys/turn landmarks, repeat lags.\n"
        "- `tk.make_helix_ca(n_res, start_xyz, axis_dir, phase_deg=0)` / `tk.make_strand_ca(n_res, start_xyz, axis_dir, pleat_dir)`\n"
        "- `tk.fold_se3(seq, sse=[{'id':'H1','type':'H','start':1,'end':15,'confidence':0.9}, ...], "
        "beta_pairings=[{'strand1':'E1','strand2':'E2','orientation':'antiparallel','pairs':[[2,18],...],'confidence':0.85}], "
        "sse_contacts=[{'sse1':'H1','sse2':'H2','packing':'antiparallel','ca_dist':9.8,'confidence':0.8}], "
        "contacts=[{'i':5,'j':30,'d_min':4.5,'d_max':7.5,'atom':'CB','weight':1.0,'kind':'hydrophobic'}], "
        "buried_residues=[...], rg_scale=1.0, init_ca=None, init_ca_weight=0.0, batch_size=6, "
        "test_both_enantiomers=True, ...)` -> returns dict with `best_bb` (L,4,3), `all_bb` (B,L,4,3), "
        "`rank_score`, `consensus_tm`, `diagnostics`.\n"
        "- `tk.diagnose(bb, seq, sse=...)` -> returns biophysical_score, mj96_energy_per_res, cf_ss_compat, "
        "nonlocal_hbonds, clashes, rama_allowed_frac, exposed_hydrophobics, sse_packing.\n"
        "- `tk.consensus_polish(bb_list, seq, sse=..., beta_pairings=..., contacts=...)` -> refines consensus core.\n"
        "- `tk.save_pdb(bb, seq, 'pred.pdb')` -> writes valid (N, CA, C, O) backbone PDB.\n\n"
        f"{solver_note}\n\n"
        f"{recycle_note}\n\n"
        "Do NOT waste tokens rewriting a custom optimizer from scratch — spend your intelligence on "
        "accurate protein biology, SSE boundaries, beta-sheet registers, amphipathic core packing, "
        "chiral topology/handedness, and diagnostic recycling! Always finish by writing a verified `pred.pdb`."
    )


def run_trifold_agent(
    client: LLMClient,
    target_id: str,
    sequence: str,
    workdir: Path,
    cfg: Optional[TriFoldAgentConfig] = None,
) -> Dict[str, Any]:
    """Run the TriFold Agent on a single monomer target in an anonymous offline sandbox."""
    cfg = cfg or TriFoldAgentConfig()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    final_pdb = workdir / "pred.pdb"
    if final_pdb.exists():
        final_pdb.unlink()

    anon_dir = Path(tempfile.mkdtemp(prefix="trifold_work_"))
    pred_pdb = anon_dir / "pred.pdb"
    L = len(sequence)

    max_turns = 4 if not cfg.use_recycling_protocol else cfg.max_turns
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": _build_system_prompt(cfg)},
        {
            "role": "user",
            "content": (
                f"Predict the 3D backbone structure (atoms N, CA, C, O) of this monomeric protein "
                f"(length {L} residues) from sequence alone using `llmfold.trifold.trifold_kit` (`tk`):\n\n"
                f"{sequence}\n\n"
                f"Save your final best structure to `pred.pdb` (residues 1..{L}, chain A) and conclude."
            ),
        },
    ]

    tracker = UsageTracker()
    python_runs = 0
    python_errors = 0
    t_start = time.time()
    trace: List[Dict[str, Any]] = []

    for turn in range(1, max_turns + 1):
        if turn == max_turns and not pred_pdb.exists():
            messages.append(
                {
                    "role": "user",
                    "content": f"Final turn: immediately save your best {L}-residue backbone to `pred.pdb` using `tk.save_pdb(...)`.",
                }
            )

        resp = client.chat(
            messages=messages,
            tools=[RUN_PYTHON_TOOL],
            reasoning_effort=cfg.reasoning_effort,
            max_completion_tokens=cfg.max_completion_tokens,
            tracker=tracker,
            tag=f"{cfg.tag}_turn{turn}",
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
            if pred_pdb.exists():
                try:
                    load_backbone_pdb(pred_pdb, expected_seq=sequence)
                    break
                except Exception as e:
                    if turn < max_turns:
                        safe_err = str(e).replace(str(anon_dir), ".")
                        messages.append(
                            {"role": "user", "content": f"`pred.pdb` failed validation ({safe_err}). Please fix via `run_python`."}
                        )
                        continue
                    break
            else:
                if turn < max_turns:
                    messages.append(
                        {"role": "user", "content": f"`pred.pdb` not found. Please save it via `tk.save_pdb(bb, seq, 'pred.pdb')`."}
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
                    rc, out, err = run_sandboxed_python(
                        code,
                        workdir=anon_dir,
                        timeout_s=cfg.python_timeout_s,
                        extra_pythonpath=SRC_ROOT,
                    )
                    if rc != 0:
                        python_errors += 1
                    tool_out = f"Exit code: {rc}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": tool_out})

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

    shutil.rmtree(anon_dir, ignore_errors=True)

    result = {
        "target_id": target_id,
        "method": cfg.tag,
        "model": client.model,
        "config": {
            "solver_type": cfg.solver_type,
            "use_triangle_smoothing": cfg.use_triangle_smoothing,
            "use_mj96": cfg.use_mj96,
            "use_recycling_protocol": cfg.use_recycling_protocol,
            "reasoning_effort": cfg.reasoning_effort,
            "max_turns": max_turns,
        },
        "valid": valid,
        "error": error_msg,
        "pred_pdb": str(final_pdb) if final_pdb.exists() else None,
        "python_runs": python_runs,
        "python_errors": python_errors,
        "turns": len(trace),
        "total_wall_time_s": round(time.time() - t_start, 3),
        "usage": tracker.to_dict(),
        "trace": trace,
    }
    (workdir / "run_meta.json").write_text(json.dumps(result, indent=2))
    return result
