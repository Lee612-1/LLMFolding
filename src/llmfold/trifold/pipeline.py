"""End-to-end TriFold Pipeline: Sequence Biophysics -> LLM Pair-Head -> Triangle DG ->
SE(3) Rigid Residue-Gas -> Multi-Hypothesis Iterative Recycling -> Physics+Consensus Selection.

Also includes `run_physics_only_baseline` (zero LLM, pure classical physics + SE(3))
for strict scientific control.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from llmfold.eval.metrics import write_backbone_pdb
from llmfold.llm.client import LLMClient, UsageTracker
from llmfold.trifold.pair_reasoner import (
    TRIFOLD_SYSTEM_PROMPT,
    build_recycle_prompt,
    build_round1_prompt,
    parse_hypotheses_json,
)
from llmfold.trifold.schema import FoldBelief, SSEElement
from llmfold.trifold.seq_physics import analyze_sequence, format_sequence_profile
from llmfold.trifold.se3_solver import FoldTrajectoryResult, solve_se3_residue_gas
from llmfold.trifold.torsion_solver import solve_torsion_space
from llmfold.trifold.triangle_dg import DistanceGeometryResult, run_triangle_dg


@dataclass
class TriFoldConfig:
    num_hypotheses: int = 2
    num_recycles: int = 2                # total rounds (1 = no recycling, 2 = 1 recycle, 3 = 2 recycles)
    batch_size: int = 6                  # parallel trajectories per hypothesis
    solver_type: str = "se3"             # "se3" (default) or "torsion" (ablation)
    use_triangle_smoothing: bool = True
    use_sse_layout_seeds: bool = True
    use_seq_physics: bool = True
    use_hydrophobic_physics: bool = True
    use_hbond_orient: bool = True
    use_stage0_chiral: bool = True
    reasoning_effort: str = "medium"
    max_completion_tokens: int = 8192
    seed: int = 42
    tag: str = "trifold"


def _solve_belief(
    belief: FoldBelief,
    seq: str,
    cfg: TriFoldConfig,
    seed: int,
) -> Tuple[DistanceGeometryResult, FoldTrajectoryResult]:
    dg = run_triangle_dg(
        belief=belief,
        seq=seq,
        num_samples=cfg.batch_size,
        seed=seed,
        use_triangle_smoothing=cfg.use_triangle_smoothing,
        use_sse_layout_seeds=cfg.use_sse_layout_seeds,
    )
    if cfg.solver_type == "torsion":
        res = solve_torsion_space(
            belief=belief,
            dg=dg,
            seq=seq,
            use_hydrophobic_physics=cfg.use_hydrophobic_physics,
            use_hbond_orient=cfg.use_hbond_orient,
            use_macro_fape=cfg.use_sse_layout_seeds,
            seed=seed,
        )
    else:
        res = solve_se3_residue_gas(
            belief=belief,
            dg=dg,
            seq=seq,
            use_hydrophobic_physics=cfg.use_hydrophobic_physics,
            use_hbond_orient=cfg.use_hbond_orient,
            use_stage0_chiral=cfg.use_stage0_chiral,
            use_macro_fape=cfg.use_sse_layout_seeds,
        )
    return dg, res


def run_trifold(
    client: LLMClient,
    target_id: str,
    sequence: str,
    workdir: Path,
    cfg: Optional[TriFoldConfig] = None,
) -> Dict[str, Any]:
    """Run full TriFold folding pipeline on a single monomeric protein target."""
    cfg = cfg or TriFoldConfig()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    pred_pdb = workdir / "pred.pdb"
    if pred_pdb.exists():
        pred_pdb.unlink()

    t_start = time.time()
    tracker = UsageTracker()
    L = len(sequence)

    # Step 1: Pure classical sequence-intrinsic biophysics
    analysis = analyze_sequence(sequence)
    profile_text = format_sequence_profile(sequence, analysis)

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": TRIFOLD_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_round1_prompt(
                seq=sequence,
                profile_text=profile_text,
                num_hypotheses=cfg.num_hypotheses,
                use_seq_physics=cfg.use_seq_physics,
            ),
        },
    ]

    all_candidates: List[Dict[str, Any]] = []
    round_logs: List[Dict[str, Any]] = []
    best_overall: Optional[Dict[str, Any]] = None

    for rnd in range(1, cfg.num_recycles + 1):
        resp = client.chat(
            messages=messages,
            reasoning_effort=cfg.reasoning_effort,
            max_completion_tokens=cfg.max_completion_tokens,
            tracker=tracker,
            tag=f"{cfg.tag}_round{rnd}",
        )
        raw_content = resp["content"] or ""
        messages.append({"role": "assistant", "content": raw_content})

        beliefs, reasoning_summary = parse_hypotheses_json(raw_content, seq_len=L)
        if not beliefs:
            # One gentle retry if JSON formatting hiccuped
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your output could not be parsed as valid JSON ({reasoning_summary}). "
                        "Please return ONLY a valid JSON object inside ```json ... ``` following the schema."
                    ),
                }
            )
            resp2 = client.chat(
                messages=messages,
                reasoning_effort="low",
                max_completion_tokens=cfg.max_completion_tokens,
                tracker=tracker,
                tag=f"{cfg.tag}_round{rnd}_retry",
            )
            raw_content = resp2["content"] or ""
            messages.append({"role": "assistant", "content": raw_content})
            beliefs, reasoning_summary = parse_hypotheses_json(raw_content, seq_len=L)

        # Cap number of evaluated hypotheses to cfg.num_hypotheses
        beliefs = beliefs[: cfg.num_hypotheses]
        round_diags: List[Dict[str, Any]] = []

        for h_idx, belief in enumerate(beliefs):
            t_solve = time.time()
            dg, traj = _solve_belief(belief, sequence, cfg, seed=cfg.seed + rnd * 100 + h_idx * 17)
            solve_dt = round(time.time() - t_solve, 3)

            cand_pdb = workdir / f"round{rnd}_{belief.hypothesis_id}.pdb"
            write_backbone_pdb(traj.best_bb, sequence, cand_pdb)

            # Zero-NN selection score across rounds & hypotheses
            # Slight bonus (+0.15 * (rnd - 1)) only if recycled model genuinely improved or maintained physics
            sel_score = float(traj.composite_rank_score)
            rec = {
                "round": rnd,
                "hypothesis_id": belief.hypothesis_id,
                "fold_summary": belief.fold_summary,
                "belief_summary": belief.to_compact_summary(),
                "solve_time_s": solve_dt,
                "composite_rank_score": sel_score,
                "total_energy": traj.total_energy,
                "energy_breakdown": traj.energy_breakdown,
                "diagnostics": traj.restraint_diagnostics,
                "pdb_path": str(cand_pdb),
                "bb": traj.best_bb,
            }
            all_candidates.append(rec)
            round_diags.append(
                {
                    "hypothesis_id": belief.hypothesis_id,
                    "fold_summary": belief.fold_summary,
                    "composite_rank_score": round(sel_score, 3),
                    "energy_breakdown": traj.energy_breakdown,
                    "diagnostics": traj.restraint_diagnostics,
                }
            )

            if best_overall is None or sel_score > best_overall["composite_rank_score"]:
                best_overall = rec

        round_logs.append(
            {
                "round": rnd,
                "reasoning_summary": reasoning_summary[:600],
                "num_beliefs_parsed": len(beliefs),
                "hypotheses": [
                    {k: v for k, v in r.items() if k != "bb"}
                    for r in all_candidates
                    if r["round"] == rnd
                ],
            }
        )

        # Prepare next Recycling round if more recycles remain
        if rnd < cfg.num_recycles and round_diags:
            next_k = max(1, min(cfg.num_hypotheses, 2))
            messages.append(
                {
                    "role": "user",
                    "content": build_recycle_prompt(
                        round_idx=rnd + 1,
                        seq=sequence,
                        prev_summaries=round_diags,
                        num_out_hypotheses=next_k,
                    ),
                }
            )

    valid = False
    error_msg = None
    if best_overall is not None:
        write_backbone_pdb(best_overall["bb"], sequence, pred_pdb)
        valid = True
    else:
        error_msg = "No valid FoldBelief hypotheses were produced across all rounds."

    result = {
        "target_id": target_id,
        "method": cfg.tag,
        "model": client.model,
        "config": {
            "num_hypotheses": cfg.num_hypotheses,
            "num_recycles": cfg.num_recycles,
            "batch_size": cfg.batch_size,
            "solver_type": cfg.solver_type,
            "use_triangle_smoothing": cfg.use_triangle_smoothing,
            "use_sse_layout_seeds": cfg.use_sse_layout_seeds,
            "use_seq_physics": cfg.use_seq_physics,
            "use_hydrophobic_physics": cfg.use_hydrophobic_physics,
            "use_hbond_orient": cfg.use_hbond_orient,
            "use_stage0_chiral": cfg.use_stage0_chiral,
            "reasoning_effort": cfg.reasoning_effort,
        },
        "valid": valid,
        "error": error_msg,
        "pred_pdb": str(pred_pdb) if pred_pdb.exists() else None,
        "selected_round": best_overall["round"] if best_overall else None,
        "selected_hypothesis": best_overall["hypothesis_id"] if best_overall else None,
        "selected_rank_score": best_overall["composite_rank_score"] if best_overall else None,
        "total_wall_time_s": round(time.time() - t_start, 3),
        "usage": tracker.to_dict(),
        "rounds": round_logs,
    }
    (workdir / "run_meta.json").write_text(json.dumps(result, indent=2))
    return result


def run_physics_only_baseline(
    target_id: str,
    sequence: str,
    workdir: Path,
    batch_size: int = 6,
    seed: int = 42,
) -> Dict[str, Any]:
    """Zero-LLM classical physics control: Chou-Fasman SSE hints + SE(3) solver (NO LLM)."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    pred_pdb = workdir / "pred.pdb"
    t0 = time.time()

    analysis = analyze_sequence(sequence)
    ss_str = analysis["ss_hint_str"]
    L = len(sequence)
    sse_list: List[SSEElement] = []
    i = 0
    while i < L:
        if ss_str[i] in ("H", "E"):
            st = ss_str[i]
            j = i
            while j < L and ss_str[j] == st:
                j += 1
            if (j - i) >= (4 if st == "H" else 3):
                sse_list.append(SSEElement(id=f"{st}{len(sse_list)+1}", ss_type=st, start=i + 1, end=j, confidence=0.6))
            i = j
        else:
            i += 1

    belief = FoldBelief(hypothesis_id="physics_only", fold_summary="classical physics control", sse=sse_list)
    dg = run_triangle_dg(belief, sequence, num_samples=batch_size, seed=seed, use_sse_layout_seeds=False)
    traj = solve_se3_residue_gas(belief, dg, sequence)
    write_backbone_pdb(traj.best_bb, sequence, pred_pdb)

    result = {
        "target_id": target_id,
        "method": "baseline_physics_only",
        "model": "none",
        "valid": True,
        "error": None,
        "pred_pdb": str(pred_pdb),
        "total_wall_time_s": round(time.time() - t0, 3),
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "api_calls": 0, "wall_time_s": 0.0},
        "diagnostics": traj.restraint_diagnostics,
    }
    (workdir / "run_meta.json").write_text(json.dumps(result, indent=2))
    return result
