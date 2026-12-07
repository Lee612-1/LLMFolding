"""CoEvo-TriFold Agent: Classical Potts-DCA Coevolution + LLM Biophysical Denoising
+ Robust-Cauchy Torsion Folding + All-Atom FastRelax + AlphaFold-Style Recycling.

Runs strictly inside an isolated, zero-network anonymous sandbox:
  - ZERO pretrained protein neural networks,
  - ZERO PDB templates or structure databases,
  - Input: amino acid sequence + header-stripped pure-sequence alignment (`msa.a3m`, `>seq_0`, `>seq_1`, ...).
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
class CoEvoConfig:
    solver_mode: str = "torsion"            # "torsion" (default) or "se3" (ablation)
    use_cauchy: bool = True                 # True (Robust-Cauchy) vs False (Quadratic ablation)
    use_allatom_rank: bool = True           # True (All-Atom FastRelax) vs False (ablation)
    use_mj96: bool = True                   # True vs False (ablation)
    use_triangle_smoothing: bool = True     # True (safe high-confidence Z>=3.5 FW) vs False (ablation)
    enable_recycling: bool = True           # True (2-round denoising recycling) vs False (single-round ablation)
    reasoning_effort: str = "medium"
    max_turns: int = 8
    max_completion_tokens: int = 12288
    python_timeout_s: int = 240
    tag: str = "coevo_trifold"


def _build_coevo_system_prompt(cfg: CoEvoConfig) -> str:
    recycle_phase = (
        "- **Phase 3 (Turns 3–4 — Structural Critique, Outlier Pruning & AlphaFold-Style Recycling)**:\n"
        "  Inspect `res1` diagnostics (`E_aa/res`, `consTM`, `contact_sat`, `violated_llm_contacts`, `exposed_hydrophobics`).\n"
        "  * **Denoise false-positive/oligomeric DCA couplings**: On deep MSAs, 10–25% of raw Potts couplings are false positives,\n"
        "    exposed surface artifacts (`[GAP?]`, `[LIKE-CHG?]`), or homodimer interface contacts. Any contact severely violated\n"
        "    (`d > 11.5 A`) against the converged consensus fold (`consTM >= 0.55`) — especially moderate Z-score (`Z < 4.0`) or\n"
        "    surface/loop pairs — should be added to `exclude_pairs`!\n"
        "  * **Refine SSEs & beta-registers**: Tighten frayed helix/strand ends or fix any 1-residue register shift revealed by\n"
        "    the 3D fold, and add any missing conserved hydrophobic core / disulfide pairs.\n"
        "  * Run `res2 = ck.refine_coevo(seq, res1, sse=sse2, beta_pairings=bp2, contacts=contacts2)` (warm-starts 4/16 starts\n"
        "    from `res1` + 12 fresh starts!). Keep whichever model has superior `consTM`, `E_aa/res`, `Rama`, and `clash`!\n"
        if cfg.enable_recycling
        else "- **Phase 3 (Single-Round Ablation)**: Recycling is disabled for this ablation run — verify `res1` geometry and finalize `pred.pdb` immediately!\n"
    )

    return f"""You are a world-class structural biologist solving monomer protein structure prediction using classical statistical-physics coevolution (Potts-model Direct Coupling Analysis) and biophysical reasoning.
You have an offline Python sandbox (`run_python` with numpy, scipy, torch, Biopython), an anonymized header-stripped sequence alignment `msa.a3m` in the current directory (`>seq_0` is the query), and our zero-NN folding library `llmfold.trifold.coevo_kit` (import as `import llmfold.trifold.coevo_kit as ck`). You have NO internet access, NO PDB templates, and NO pretrained protein neural models.

=== AVAILABLE `ck` API & EXACT SCHEMAS (DO NOT WASTE TURNS INSPECTING SIGNATURES!) ===
1. Classical Statistical-Physics Coevolution & Sequence Biophysics:
   - `dca = ck.analyze_coevolution(seq, 'msa.a3m')` -> Runs classical GREMLIN L-BFGS Potts plmDCA (mfDCA on shallow MSAs), computes `Neff` & regime (`DEEP`, `MODERATE`, `SHALLOW_ORPHAN`), prints top APC Z-score couplings with tags (`[CORE]`, `[SALT]`, `[CYS-CYS]`, `[GAP?]`, `[LIKE-CHG?]`), detected `[AP]`/`[PA]` beta-sheet runs, Global Potts `H3/4` helix indicator, conserved core, and Fold-Class Cue!
   - `ana = ck.analyze_sequence(seq)` -> Prints exact 1-indexed sequence, Kyte-Doolittle, Eisenberg alpha/beta moments, Pro/Gly/Cys/turns, repeats, Flory Rg.
2. Exact Input Schemas & Contact Denoising:
   - `sse = [{{'id':'E1','type':'E','start':2,'end':9}}, {{'id':'H1','type':'H','start':23,'end':34}}, ...]` (1-indexed inclusive; trust Global Potts `H3/4` + `[AP]`/`[PA]` beta bands over Chou-Fasman — if Fold-Class Cue says ALL-BETA, do NOT hallucinate alpha-helices!)
   - `bp = [{{'strand1':'E1','strand2':'E2','orientation':'antiparallel','pairs':[[2,16],[3,15],[4,14],[5,13],[6,12]]}}, ...]`
   - `contacts = ck.select_dca_contacts(dca, sse=sse, z_min=2.4, max_n=None, exclude_pairs=[(i,j),...], extra_contacts=[{{'i':10,'j':45,'d_min':3.5,'d_max':7.5,'atom':'CB','weight':1.3}}])`
3. Robust-Cauchy Differentiable Folding & Recycling:
   - `res1 = ck.fold_coevo(seq, sse=sse, beta_pairings=bp, contacts=contacts, dca=dca, n_starts=16)`
     Runs 16 parallel Phantom-Chain GNC Robust-Cauchy Torsion trajectories with Full-Matrix Potts Non-Contact Repulsion (`dca=dca`) + Chothia twist + Dual-Enantiomer check + All-Atom FastRelax on Top-4, prints `E_aa/res`, `consTM`, `contact_sat`, `Rama`, `clash`, `violated_llm_contacts`, and `exposed_hydrophobics`!
   - `res2 = ck.refine_coevo(seq, res1, sse=sse2, beta_pairings=bp2, contacts=contacts2, dca=dca, n_starts=16)` -> AlphaFold-style recycling round!
   - `ck.search_fold_space(seq, sse, contacts=contacts, top_k=8)` -> Combinatorial chiral topology search (useful when `Neff < 80`, OR on compact all-alpha bundles if `fold_coevo` has low `consTM < 0.45` due to oligomeric/DNA-binding DCA noise!).
   - `ck.save_pdb(bb, seq, 'pred.pdb')` -> Guaranteed-valid standard (N, CA, C, O) backbone PDB writer.

=== DISCIPLINED SCIENTIFIC PROTOCOL (TARGET 4–6 TURNS!) ===
- **Phase 1 (Turn 1 — Joint Coevolution + Sequence Analysis)**:
  Call `dca = ck.analyze_coevolution(seq, 'msa.a3m')` and `ana = ck.analyze_sequence(seq)` in ONE script! (Note: Python processes do not persist memory across separate tool calls, so in Turn 2 re-load `dca = ck.analyze_coevolution(seq, 'msa.a3m', print_report=False)` cleanly — it only takes ~2s!)
- **Phase 2 (Turn 2 — Regime-Adaptive Restraint Synthesis, Folding & IMMEDIATE Checkpoint)**:
  * **If `DEEP` (`Neff >= 100`)**:
    1. Synthesize concise, high-accuracy **`sse`** combining sequence biophysics (`ana`) + Global Potts `H3/4` + `[AP]`/`[PA]` beta-sheet bands! **Never merge two strands across a Pro/Gly/turn motif** — keep each beta-strand concise (`4–9` residues) so turns remain flexible!
    2. Extract explicit residue-level **`beta_pairings`** directly from the strongest contiguous `[AP]` (antiparallel) and `[PA]` (parallel) Potts bands (only include well-supported core rung pairs with strong Z-scores; do NOT over-extend into turns!).
    3. Build denoised **`contacts = ck.select_dca_contacts(dca, sse=sse, z_min=2.4, exclude_pairs=..., extra_contacts=...)`**:
       - Exclude obvious `[GAP?]` / `[LIKE-CHG?]` / exposed surface artifacts,
       - Add invariant conserved hydrophobic-core or Cys-Cys disulfide pairs (`extra_contacts`) if strongly supported!
    4. Run `res1 = ck.fold_coevo(seq, sse=sse, beta_pairings=bp, contacts=contacts, dca=dca, n_starts=16)` and **IMMEDIATELY checkpoint `ck.save_pdb(res1['best_bb'], seq, 'pred.pdb')`**! (If the protein is a compact all-alpha fold and `res1['consensus_tm'] < 0.45`, also test `ck.search_fold_space(seq, sse, contacts=contacts, preferred_architecture='bundle', top_k=8)` and compare by `E_aa/res`!)
  * **If `MODERATE` (`30 <= Neff < 100`)**:
    - Use stricter `z_min=3.4` (`max_n=int(0.40*L)`) augmented by rich biophysical `extra_contacts` + `beta_pairings`, run BOTH `ck.fold_coevo(...)` and `ck.search_fold_space(seq, sse, contacts=contacts, top_k=8)`, and checkpoint the best model to `pred.pdb`!
  * **If `SHALLOW_ORPHAN` (`Neff < 30`)**:
    - Do NOT feed noisy DCA couplings! Rely on sequence biophysics (`ana`) to derive SSEs, `beta_pairings`, and 25–55 dense hydrophobic-core contacts, run `ck.search_fold_space(seq, sse, contacts=contacts, top_k=8)` + `ck.fold_coevo(seq, sse=sse, beta_pairings=bp, contacts=contacts, use_triangle_smoothing=True)`, and checkpoint the best model to `pred.pdb`!
{recycle_phase}- **Phase 4 (Final Turn — Verification & Save)**:
  Verify clean geometry (`Rama > 0.85`, near-zero clashes, high `consTM`, strong `E_aa/res`), save the strictly best model to **`pred.pdb`** via `ck.save_pdb(final_bb, seq, 'pred.pdb')`, and conclude cleanly!
"""


def _is_valid_pdb(path: Path, expected_seq: str) -> bool:
    if not path.exists():
        return False
    try:
        load_backbone_pdb(path, expected_seq=expected_seq)
        return True
    except Exception:
        return False


def run_coevo_trifold(
    client: LLMClient,
    target_id: str,
    sequence: str,
    msa_path: Path,
    workdir: Path,
    cfg: Optional[CoEvoConfig] = None,
) -> Dict[str, Any]:
    """Run CoEvo-TriFold inside an isolated, zero-network anonymous sandbox with header-stripped `msa.a3m`."""
    cfg = cfg or CoEvoConfig()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    final_pdb = workdir / "pred.pdb"
    if final_pdb.exists():
        final_pdb.unlink()

    anon_dir = Path(tempfile.mkdtemp(prefix="coevo_trifold_"))
    pred_pdb = anon_dir / "pred.pdb"
    msa_src = Path(msa_path)
    if not msa_src.exists():
        raise FileNotFoundError(f"Header-stripped MSA not found: {msa_src}")
    shutil.copy2(msa_src, anon_dir / "msa.a3m")
    L = len(sequence)

    ablation_env = {
        "COEVO_SOLVER_MODE": str(cfg.solver_mode),
        "COEVO_USE_CAUCHY": "1" if cfg.use_cauchy else "0",
        "COEVO_USE_ALLATOM": "1" if cfg.use_allatom_rank else "0",
        "COEVO_USE_MJ96": "1" if cfg.use_mj96 else "0",
        "COEVO_USE_TRI": "1" if cfg.use_triangle_smoothing else "0",
        "COEVO_ENABLE_RECYCLING": "1" if cfg.enable_recycling else "0",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    }

    recycle_step = (
        "(3) inspect violated contacts / exposed hydrophobics and run recycling refinement (`ck.refine_coevo`), "
        if cfg.enable_recycling
        else "(3) verify geometry of `res1` (single-round mode, no recycling), "
    )

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": _build_coevo_system_prompt(cfg)},
        {
            "role": "user",
            "content": (
                f"Predict the 3D backbone structure (atoms N, CA, C, O) of this monomeric protein "
                f"(length {L} residues) using its amino acid sequence and the anonymized sequence-only "
                f"alignment `msa.a3m` in your working directory via `llmfold.trifold.coevo_kit` (`ck`):\n\n"
                f"{sequence}\n\n"
                f"Follow the protocol: (1) `ck.analyze_coevolution(seq, 'msa.a3m')` + `ck.analyze_sequence(seq)`, "
                f"(2) synthesize high-accuracy `sse`, `beta_pairings`, and denoised `contacts`, fold via `ck.fold_coevo` "
                f"(+ `ck.search_fold_space` if shallow/moderate) and immediately checkpoint `pred.pdb`, "
                f"{recycle_step}"
                f"(4) save your verified best structure to `pred.pdb` (chain A, residues 1..{L}) and conclude cleanly."
            ),
        },
    ]

    tracker = UsageTracker()
    python_runs = 0
    python_errors = 0
    t_start = time.time()
    trace: List[Dict[str, Any]] = []

    # Strictly matched turn budget: 1..max_turns (identical to Vanilla+MSA baseline!)
    for turn in range(1, cfg.max_turns + 1):
        has_valid = _is_valid_pdb(pred_pdb, sequence)
        if turn == cfg.max_turns - 1:
            messages.append(
                {
                    "role": "user",
                    "content": "2 turns remaining: finalize your best refined structure and ensure a valid `pred.pdb` is saved via `ck.save_pdb(...)`.",
                }
            )
        elif turn == cfg.max_turns and not has_valid:
            messages.append(
                {
                    "role": "user",
                    "content": f"FINAL TURN: a valid {L}-residue `pred.pdb` does not exist yet! Immediately call `run_python` to save your best backbone via `ck.save_pdb(bb, seq, 'pred.pdb')`.",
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
                        {"role": "user", "content": "`pred.pdb` not found. Please save it via `ck.save_pdb(bb, seq, 'pred.pdb')`."}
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
                        code=code,
                        workdir=anon_dir,
                        timeout_s=cfg.python_timeout_s,
                        extra_pythonpath=SRC_ROOT,
                        extra_env=ablation_env,
                    )
                    if rc != 0:
                        python_errors += 1
                    safe_out = out.replace(str(anon_dir), ".")
                    safe_err = err.replace(str(anon_dir), ".")
                    parts = [f"exit_code={rc}"]
                    if safe_out.strip():
                        parts.append(f"STDOUT:\n{safe_out}")
                    if safe_err.strip():
                        parts.append(f"STDERR:\n{safe_err}")
                    tool_out = "\n".join(parts)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": tool_out[:12000]})

    valid_pdb = False
    if pred_pdb.exists():
        shutil.copy2(pred_pdb, final_pdb)
        valid_pdb = _is_valid_pdb(final_pdb, sequence)
    shutil.rmtree(anon_dir, ignore_errors=True)

    elapsed = round(time.time() - t_start, 2)
    meta = {
        "method": cfg.tag,
        "model": client.model,
        "target_id": target_id,
        "seq_len": L,
        "config": cfg.__dict__,
        "valid_pdb": valid_pdb,
        "elapsed_s": elapsed,
        "total_wall_time_s": elapsed,
        "turns": len(trace),
        "python_runs": python_runs,
        "python_errors": python_errors,
        "usage": tracker.to_dict(),
        "trace": trace,
    }
    (workdir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    return meta
