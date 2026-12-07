"""TriFold-Pro Agent: Physics-Grounded Inverse-Folding-Guided Combinatorial All-Atom Folding.

Combines:
  1. Automatic Combinatorial Fold-Space Enumeration (`search_fold_space`): enumerates 40-120
     loop-feasible, right-handed chiral topologies (left/right helix bundles, Chothia twisted
     beta-sheets, Richardson right-handed beta-alpha-beta crossovers, CW/CCW tilted beta-barrels,
     2-sheet beta-sandwiches, and all-parallel alpha/beta sheets) from LLM-predicted SSEs,
  2. Free-Form Dual-Manifold Dense Restraint Folding (`fold_dense`): Differentiable NeRF Torsion
     (2L DOF) + Hierarchical SE(3) (6M -> 6L DOF) over triangle-smoothed bounds,
  3. Classical All-Atom Side-Chain Rotamer Packing & Differentiable FastRelax (Dunbrack rotamers +
     LJ 12-6 + hard-wall steric ramp + Lazaridis-Karplus 1999 solvation + directional H-bonds +
     disulfides + electrostatics),
  4. Qualitative LLM Inverse-Folding Critique & AlphaFold-style multi-round recycling.

Runs inside an isolated anonymous, zero-network Python sandbox with ZERO pretrained bio-NNs!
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

SRC_ROOT = str(Path(__file__).resolve().parents[2])


@dataclass
class TriFoldProConfig:
    solver_mode: str = "hybrid"             # "hybrid", "se3", "torsion"
    use_triangle_smoothing: bool = True
    use_mj96: bool = True
    use_allatom_rank: bool = True
    use_parametric_builders: bool = True
    reasoning_effort: str = "medium"
    max_turns: int = 10
    max_completion_tokens: int = 16384
    python_timeout_s: int = 240
    tag: str = "trifold_pro"


def _build_pro_system_prompt(cfg: TriFoldProConfig) -> str:
    search_section = (
        "2. Automatic Combinatorial Chiral Fold-Space Search:\n"
        "   - `pk.search_fold_space(seq, sse, contacts=None, preferred_architecture=None, top_k=10)`\n"
        "     Given your predicted `sse` list `[{'id':'E1','type':'E','start':2,'end':8}, ...]` and optional dense `contacts`, automatically:\n"
        "       * Enumerates 40–120 loop-feasible chiral topologies (left & right helix bundles, all feasible\n"
        "         twisted beta-sheet strand orders & orientations including all-parallel sheets, Richardson\n"
        "         right-handed beta-alpha-beta crossovers, CW & CCW tilted beta-barrels, 2-sheet beta-sandwiches),\n"
        "       * Screens all candidates by loop feasibility, Richardson chirality, contact satisfaction & biophysics,\n"
        "       * Relaxes Top-K diverse topologies with chirality-preserving SE(3) + Differentiable FastRelax,\n"
        "       * Prints a detailed Top-K Leaderboard and returns list of candidate dicts!\n"
        "     `preferred_architecture`: optional filter `'bundle' | 'barrel' | 'sandwich' | 'sheet' | 'alpha_beta' | None`.\n"
        "3. Custom Parametric Builders (for custom topologies, multi-domain, or fine angle/register tweaks):\n"
        "   - `pk.build_helix_bundle(helices, bundle_radius=5.4, handedness='left'|'right', seq=seq)`\n"
        "   - `pk.build_twisted_sheet(strands, twist_per_strand_deg=18.0, curve_radius=0.0, seq=seq, core_face='+z'|'-z')`\n"
        "   - `pk.place_helix_on_sheet(start, end, offset_z=9.8, crossing_angle_deg=20.0, direction=+1|-1, seq=seq)`\n"
        "   - `pk.build_beta_barrel(strands, shear=8.0, seq=seq)` / `pk.assemble_chain_ca(L, placed)`\n"
        "   - `pk.sweep_scaffolds(seq, candidates)` -> rapid sweep over custom parametric scaffolds.\n"
        if cfg.use_parametric_builders
        else "2. Basic SSE Primitives (Combinatorial FoldSearch & parametric builders disabled for ablation):\n"
        "   - `pk.make_helix_ca(n_res, start_xyz, axis_dir, phase_deg=0.0)` / `pk.make_strand_ca(...)` / `pk.assemble_chain_ca(L, placed_dict)`\n"
    )

    phase2_text = (
        "- **Phase 2 (Turns 2–3 — Dual-Engine Parallel Search + IMMEDIATE Checkpoint)**:\n"
        "  1. First run `res_fs = pk.search_fold_space(seq, sse, contacts=contacts, preferred_architecture=arch, top_k=10)` "
        "and **IMMEDIATELY checkpoint `res_fs[0]['best_bb']` to `'pred.pdb'`** via `pk.save_pdb(...)`!\n"
        "  2. Then run `res_dn = pk.fold_dense(seq, sse=sse, beta_pairings=beta_pairings, contacts=contacts, init_ca=custom_or_top_ca)` "
        "(free-form Dual-Manifold folding with zero rigid cylinder/flat-sheet distortion — crucial for orthogonal sheets, C2-symmetric bundles, docked long loops, or multi-domain folds!).\n"
        "  Compare BOTH engines' best models and keep the stronger one in `pred.pdb`!"
        if cfg.use_parametric_builders
        else "- **Phase 2 (Turn 2 — Free-Form Dense Restraint Folding + IMMEDIATE Checkpoint)**:\n"
        "  Run `res_dn = pk.fold_dense(seq, sse=sse, beta_pairings=beta_pairings, contacts=contacts)` (you may also test an explicit custom `init_ca` built from `make_helix_ca`/`make_strand_ca`) "
        "and **IMMEDIATELY checkpoint `res_dn['best_bb']` to `'pred.pdb'`** via `pk.save_pdb(...)`!"
    )

    rank_metric_hint = (
        "`E_aa/res`, `e_lj_rep`, `consTM`, `contacts` satisfied, `violated_llm_contacts`, `top_favorable_contacts`, `worst_energy_residues`, and `exposed_hydrophobics`"
        if cfg.use_allatom_rank
        else "`biophysical_score`, `consTM`, `contacts` satisfied, `violated_llm_contacts`, `Rama`, `clash`, and `exposed_hydrophobics`"
    )

    return f"""You are a world-class structural biologist solving de novo monomer protein folding from amino acid sequence alone.
You have an offline Python sandbox (`run_python` with numpy, scipy, torch, Biopython) and our zero-NN, classical-physics folding library `llmfold.trifold.pro_kit` (import as `import llmfold.trifold.pro_kit as pk`). You have NO internet access and NO pretrained protein neural models.

=== AVAILABLE `pk` API ===
1. Sequence Biophysics:
   - `pk.analyze_sequence(seq)` -> prints exact 1-indexed sequence, Kyte-Doolittle, Eisenberg alpha/beta hydrophobic moments, Chou-Fasman hints, Pro/Gly/Cys/turns, internal repeat lags, Flory Rg.
{search_section}4. Free-Form Dense Restraint Folding & Deep Refinement:
   - `pk.fold_dense(seq, sse=..., beta_pairings=..., contacts=..., sse_contacts=..., init_ca=None, ...)` -> runs parallel Differentiable Folding trajectories on your dense `beta_pairings` + `25–60` hydrophobic-core/loop `contacts`, ranks by physical energy + contact satisfaction + ensemble consensus (`consTM`), and prints exact `violated_llm_contacts` for recycling!
   - `pk.build_c2_symmetric(half_placed, seq_pairs, axis='z')` -> exact 180° C2-symmetry helper for internal repeat proteins (check `analyze_sequence` repeat lags!).
   - `pk.refine_candidate(seq, cand, extra_contacts=[...], n_perturb=6)` -> deep chirality-preserving refinement merging prior contacts with `extra_contacts`!
   - `pk.relax_allatom(bb, seq, sse=..., beta_pairings=..., contacts=..., n_perturb=6)` / `pk.save_pdb(bb, seq, 'pred.pdb')`.

=== HIGH-ACCURACY 4-PHASE PROTOCOL (TARGET 5–7 TURNS TOTAL!) ===
- **Phase 1 (Turn 1 — Precision SSE, Symmetry/Fold Family & Dense Pairwise Geometry Plan)**:
  Call `pk.analyze_sequence(seq)`. Carefully analyze:
  1. Exact helix (`H`, including short $3_{{10}}$ turns) and beta-strand (`E`) boundaries,
  2. Internal repeats / C2 pseudosymmetry (from repeat lags & sequence duplication -> use `pk.build_c2_symmetric` if present!),
  3. Structural fold architecture (e.g., left/right 3- or 4-helix coiled-coil bundle, mixed parallel/antiparallel alpha+beta sheet, orthogonal or tilted beta-barrel, 2-sheet beta-sandwich, alpha/beta/alpha Rossmann sandwich, tandem repeat),
  4. **Dense Pairwise Geometry**: Derive **25–60 explicit pairwise `contacts`** (`CB-CB` / `CA-CA` 4.5–8.5 Å) between buried hydrophobic/aromatic residues (`W/F/Y/I/L/V/M`), Cys-Cys disulfides, salt bridges, AND **long-loop docking contacts** (docking long loops or termini onto the hydrophobic core!), PLUS explicit residue-level **`beta_pairings`**!
{phase2_text}
- **Phase 3 (Turns 3–5 — Inverse-Folding Structural Critique & AlphaFold-Style Recycling)**:
  Inspect top candidates using {rank_metric_hint}:
  * Ask: *"Does this 3D scaffold's buried core genuinely match sequence S's aromatic/aliphatic residues (`W/F/Y/I/L/V`) while exposing charged residues (`D/E/K/R`)? Is the handedness, strand order (antiparallel vs mixed parallel), Richardson crossover chirality, and helix crossing angle biophysically sound? Are long loops docked cleanly?"*
  * Revise SSEs/pairings/contacts/custom scaffold to fix violations or exposed core hydrophobics, and run a second focused `pk.fold_dense(...)` / `pk.refine_candidate(...)`!
- **Phase 4 (Final Turn — Verification & Save)**:
  Verify clean geometry (`Rama > 0.85`, near-zero clashes, strong physical score & contact satisfaction), save the strictly best model to **`pred.pdb`** via `pk.save_pdb(final_bb, seq, 'pred.pdb')`, and conclude!
"""


def _is_valid_pdb(path: Path, expected_seq: str) -> bool:
    if not path.exists():
        return False
    try:
        load_backbone_pdb(path, expected_seq=expected_seq)
        return True
    except Exception:
        return False


def run_trifold_pro(
    client: LLMClient,
    target_id: str,
    sequence: str,
    workdir: Path,
    cfg: Optional[TriFoldProConfig] = None,
) -> Dict[str, Any]:
    """Run TriFold-Pro inside an anonymous, zero-network Python sandbox with hard-enforced ablations."""
    cfg = cfg or TriFoldProConfig()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    final_pdb = workdir / "pred.pdb"
    if final_pdb.exists():
        final_pdb.unlink()

    anon_dir = Path(tempfile.mkdtemp(prefix="trifold_pro_"))
    pred_pdb = anon_dir / "pred.pdb"
    L = len(sequence)

    ablation_env = {
        "TRIFOLD_PRO_SOLVER_MODE": str(cfg.solver_mode),
        "TRIFOLD_PRO_USE_TRI": "1" if cfg.use_triangle_smoothing else "0",
        "TRIFOLD_PRO_USE_MJ96": "1" if cfg.use_mj96 else "0",
        "TRIFOLD_PRO_USE_ALLATOM": "1" if cfg.use_allatom_rank else "0",
        "TRIFOLD_PRO_USE_PARAM": "1" if cfg.use_parametric_builders else "0",
    }

    phase2_user = (
        "(2) `pk.search_fold_space(...)` + immediate `pred.pdb` checkpoint + `pk.fold_dense(...)`, "
        if cfg.use_parametric_builders
        else "(2) `pk.fold_dense(...)` + immediate `pred.pdb` checkpoint, "
    )

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": _build_pro_system_prompt(cfg)},
        {
            "role": "user",
            "content": (
                f"Predict the 3D backbone structure (atoms N, CA, C, O) of this monomeric protein "
                f"(length {L} residues) from amino acid sequence alone using `llmfold.trifold.pro_kit` (`pk`):\n\n"
                f"{sequence}\n\n"
                f"Follow the 4-phase protocol: (1) `pk.analyze_sequence(seq)` -> precision SSEs, repeat/symmetry check & 25–60 dense core/loop `contacts` + `beta_pairings`, "
                f"{phase2_user}"
                f"(3) inverse-folding structural critique & recycling (`pk.fold_dense` / `pk.refine_candidate`), "
                f"(4) save final best fold to `pred.pdb` (chain A, residues 1..{L}) and conclude cleanly."
            ),
        },
    ]

    tracker = UsageTracker()
    python_runs = 0
    python_errors = 0
    t_start = time.time()
    trace: List[Dict[str, Any]] = []

    for turn in range(1, cfg.max_turns + 2):
        has_valid = _is_valid_pdb(pred_pdb, sequence)
        if turn == cfg.max_turns - 1:
            messages.append(
                {
                    "role": "user",
                    "content": "2 turns remaining: finalize your best refined model and ensure a valid `pred.pdb` is saved via `pk.save_pdb(...)`.",
                }
            )
        elif turn >= cfg.max_turns and not has_valid:
            messages.append(
                {
                    "role": "user",
                    "content": f"FINAL TURN: a valid {L}-residue `pred.pdb` does not exist yet! Immediately call `run_python` to save your best backbone via `pk.save_pdb(bb, seq, 'pred.pdb')`.",
                }
            )
        elif turn > cfg.max_turns and has_valid:
            break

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
                    if turn <= cfg.max_turns:
                        safe_err = str(e).replace(str(anon_dir), ".")
                        messages.append(
                            {"role": "user", "content": f"`pred.pdb` failed validation ({safe_err}). Please fix via `run_python`."}
                        )
                        continue
                    break
            else:
                if turn <= cfg.max_turns:
                    messages.append(
                        {"role": "user", "content": f"`pred.pdb` not found. Please save it via `pk.save_pdb(bb, seq, 'pred.pdb')`."}
                    )
                    continue
                break

        for tc in resp["tool_calls"]:
            fn_name = tc["function"]["name"]
            tool_out = "Empty tool call."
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
                        extra_env=ablation_env,
                    )
                    if rc != 0:
                        python_errors += 1
                    tool_out = f"Exit code: {rc}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": tool_out})

    valid = False
    error_msg = None
    if pred_pdb.exists():
        try:
            load_backbone_pdb(pred_pdb, expected_seq=sequence)
            shutil.copy2(pred_pdb, final_pdb)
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
        "ablation_env": ablation_env,
        "valid": valid,
        "error": error_msg,
        "pred_pdb": str(final_pdb) if valid and final_pdb.exists() else None,
        "python_runs": python_runs,
        "python_errors": python_errors,
        "turns": len(trace),
        "total_wall_time_s": round(time.time() - t_start, 3),
        "usage": tracker.to_dict(),
        "trace": trace,
    }
    (workdir / "run_meta.json").write_text(json.dumps(result, indent=2))
    return result
