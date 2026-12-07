"""LLM Pairwise Geometric Belief Head & Iterative Recycling Critique Prompting.

Model-agnostic JSON interface translating LLM biological & biophysical reasoning into
typed FoldBelief specifications (SSEs with coarse chiral 3D axes, beta-sheet registers,
SSE packing graphs, and residue-residue distance contacts), then feeding back quantitative
3D geometric diagnostics over R recycling rounds.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

from llmfold.trifold.schema import FoldBelief


SCHEMA_SPEC = """
Output a STRICT JSON object (wrapped in ```json ... ```) with the following schema (values below are generic syntax placeholders only):
{
  "reasoning_summary": "<concise biophysical & topological reasoning: SSEs, amphipathicity, fold topology, handedness>",
  "hypotheses": [
    {
      "hypothesis_id": "H1",
      "fold_summary": "<short description of predicted fold class and SSE arrangement>",
      "rg_scale": 1.0,
      "sse": [
        {
          "id": "E1",
          "type": "E",
          "start": 1,
          "end": 6,
          "confidence": 0.85,
          "start_xyz": [0.0, 0.0, 0.0],
          "end_xyz": [0.0, 16.5, 0.0]
        },
        {
          "id": "E2",
          "type": "E",
          "start": 10,
          "end": 15,
          "confidence": 0.85,
          "start_xyz": [4.8, 16.5, 0.0],
          "end_xyz": [4.8, 0.0, 0.0]
        },
        {
          "id": "H1",
          "type": "H",
          "start": 20,
          "end": 32,
          "confidence": 0.9,
          "start_xyz": [2.4, 2.0, 10.0],
          "end_xyz": [2.4, 20.0, 10.0]
        }
      ],
      "beta_pairings": [
        {
          "strand1": "E1",
          "strand2": "E2",
          "orientation": "antiparallel",
          "pairs": [[1, 15], [2, 14], [3, 13], [4, 12], [5, 11], [6, 10]],
          "confidence": 0.85
        }
      ],
      "sse_contacts": [
        {
          "sse1": "H1",
          "sse2": "E1",
          "packing": "parallel",
          "ca_dist": 10.0,
          "confidence": 0.8
        }
      ],
      "contacts": [
        {
          "i": 3,
          "j": 25,
          "d_min": 4.5,
          "d_max": 7.5,
          "atom": "CB",
          "weight": 1.0,
          "kind": "hydrophobic"
        }
      ],
      "buried_residues": [3, 5, 12, 14, 25, 29]
    }
  ]
}
""".strip()


TRIFOLD_SYSTEM_PROMPT = f"""You are an expert structural biologist acting as the Pairwise Geometric Reasoning Head of TriFold, a physics-based protein folding system.

Your job is NOT to write coordinates for every atom or write Monte Carlo scripts. Instead, you reason carefully from the amino acid sequence (and optional classical biophysical tracks) to emit accurate, physically consistent **Pairwise Geometric Beliefs** plus a **coarse chiral 3D SSE layout** (`start_xyz`, `end_xyz` per SSE in Angstroms). A differentiable Triangle-Inequality + SE(3) Rigid Residue-Gas solver will then realize full-atom backbones (N, CA, C, O) and return quantitative 3D geometric diagnostics for iterative recycling.

Key geometric & biophysical principles you MUST apply:
1. **Exact 1-indexed residue boundaries**: Verify every residue index against the sequence!
   - Alpha-helices (`type: "H"`): 1.50 Å rise per residue along `start_xyz -> end_xyz` (so a 14-res helix has axis length ≈ 19.5 Å). Watch amphipathic 3.6-res periodicity (hydrophobic residues on i, i+3, i+4, i+7 face the core!).
   - Beta-strands (`type: "E"`): 3.30 Å per residue along `start_xyz -> end_xyz` (so a 6-res strand has axis length ≈ 16.5 Å). Watch alternating hydrophobic/polar periodicity (i, i+2, i+4 face the core!).
   - Proline (`P`) usually breaks helices/strands (except N-cap); `NG/DG/PG/NP/DP` strongly indicate tight beta-turns/hairpins!
2. **Macro-scale Chiral 3D SSE Layout (`start_xyz`, `end_xyz`)**:
   - Place SSEs in a consistent right-handed 3D coordinate frame (in Å) respecting real physical spacings:
     * Adjacent paired beta-strands in a sheet: 4.8 Å apart perpendicular to strand axis, with gentle right-handed sheet twist.
     * Packed alpha-helix to alpha-helix: 9.5–10.5 Å axis-to-axis distance.
     * Packed alpha-helix onto beta-sheet: 9.5–10.5 Å above the hydrophobic face of the sheet.
     * Beta-sandwich (2 packed sheets): 9.5–11.0 Å between sheet planes.
     * Right-handed beta-alpha-beta crossover rule (Richardson's rule): in parallel beta-alpha-beta units, the connecting helix almost always lies on the right-handed face!
     * Chain connectivity: if SSE k ends at residue r and SSE k+1 starts at residue r+g, their endpoints `end_xyz(k)` and `start_xyz(k+1)` MUST be reachable within ≤ 3.5 * g Å!
3. **Dense Pairwise Constraints (CRITICAL for high accuracy)**:
   - Always specify `beta_pairings` with exact residue-residue `pairs` (`[[i1,j1], ...]`) for EVERY paired beta-strand!
   - Specify `sse_contacts` ONLY for SSEs that directly pack against each other (do NOT put close `ca_dist` between opposite walls of a beta-barrel!).
   - Specify **25–45 high-confidence `contacts`** spanning BOTH:
     (a) **Short-range packing contacts** (`CB` 4.5–8.0 Å for hydrophobic core pairs, `CB` 3.5–4.5 Å for disulfides, `CA` 5.5–9.0 Å for turn/motif anchors), AND
     (b) **Long-range separation bounds** (`CA` `d_min: 10.0–15.0, d_max: 22.0`) between non-adjacent SSEs across a barrel, sandwich, or multi-domain core so the fold does NOT over-collapse!
4. **Global shape (`rg_scale`)**: Use `1.0` for globular domains; use `1.25–1.8` for elongated coiled-coils, rods, or tandem-repeat proteins.
5. **Conciseness**: Keep `reasoning_summary` concise (2–4 sentences); spend your JSON budget on accurate `sse` (`start_xyz`/`end_xyz`), `beta_pairings`, `sse_contacts`, and dense `contacts`.

{SCHEMA_SPEC}
"""


def build_round1_prompt(
    seq: str,
    profile_text: str,
    num_hypotheses: int = 2,
    use_seq_physics: bool = True,
) -> str:
    L = len(seq)
    if use_seq_physics:
        seq_block = profile_text
    else:
        seq_block = f"Length: {L} residues\nSequence (1-indexed 1..{L}):\n{seq}"

    hyp_instr = (
        f"Emit EXACTLY {num_hypotheses} distinct structural hypotheses (`H1`"
        + (f"..`H{num_hypotheses}`" if num_hypotheses > 1 else "")
        + "). "
    )
    if num_hypotheses > 1:
        hyp_instr += (
            "Make H1 your highest-confidence primary fold topology, and make H2"
            + ("/H3" if num_hypotheses > 2 else "")
            + " genuinely distinct plausible alternative(s) (e.g., alternative strand order/register, "
            "alternative helix packing handedness/arrangement, or adjusted SSE boundaries) so the physics "
            "engine can test and discriminate competing topologies."
        )

    return (
        f"Predict the 3D fold of the following monomeric protein (length {L} aa) from sequence alone.\n\n"
        f"{seq_block}\n\n"
        f"{hyp_instr}\n"
        "Remember: check exact chain connectivity between SSE endpoints, include dense `beta_pairings`, "
        "`sse_contacts`, hydrophobic core `contacts`, and physically scaled `start_xyz`/`end_xyz` for every SSE.\n"
        "Return ONLY valid JSON matching the schema (inside a ```json code block)."
    )


def build_recycle_prompt(
    round_idx: int,
    seq: str,
    prev_summaries: List[Dict[str, Any]],
    num_out_hypotheses: int = 2,
) -> str:
    """Format quantitative 3D geometric diagnostics for Iterative Recycling (Round 2..R)."""
    diag_json = json.dumps(prev_summaries, indent=2)
    return (
        f"=== RECYCLING ROUND {round_idx} — 3D GEOMETRIC DIAGNOSTICS ===\n"
        f"The Triangle-Inequality + SE(3) Residue-Gas solver folded your Round {round_idx - 1} "
        f"hypotheses for this {len(seq)}-residue protein. Here are the quantitative 3D diagnostics:\n\n"
        f"{diag_json}\n\n"
        "Carefully diagnose the 3D folding results:\n"
        "1. Compare hypotheses by `composite_rank_score`, `ensemble_consensus_TM`, `mean_iLDDT`, "
        "Ramachandran fraction, steric clashes, and H-bond satisfaction.\n"
        "2. Inspect `triangle_contradictions` and `violated_contacts` — fix any impossible distances, "
        "over-stretched SSE endpoints, or wrong beta-strand register shifts!\n"
        "3. Inspect `exposed_hydrophobics` and `low_confidence_regions` — adjust SSE boundaries, packing "
        "orientation, or core contacts to bury exposed hydrophobic side chains and stabilize uncertain loops!\n"
        "4. Check `rg_A` vs `flory_rg_A` — adjust packing tightness or `rg_scale` if overly expanded or crushed.\n\n"
        f"Emit {num_out_hypotheses} refined, self-consistent JSON hypothesis/hypotheses (`H1`"
        + (f"..`H{num_out_hypotheses}`" if num_out_hypotheses > 1 else "")
        + ") in the EXACT same JSON schema. Keep `H1` as your best refined topology"
        + (" and `H2` as an improved alternative or register variant." if num_out_hypotheses > 1 else ".")
    )


def parse_hypotheses_json(raw_text: str, seq_len: int) -> Tuple[List[FoldBelief], str]:
    """Robustly extract FoldBelief list from an LLM completion."""
    text = raw_text.strip()
    # Try fenced ```json ... ``` block first
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = m.group(1) if m else None
    if candidate is None:
        # Find outermost { ... }
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            candidate = text[start : end + 1]

    if not candidate:
        return [], "No JSON object found in LLM response"

    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        # Remove trailing commas common in LLM JSON
        cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            obj = json.loads(cleaned)
        except Exception as e:
            return [], f"JSON parse error: {e}"

    raw_hyps = obj.get("hypotheses")
    if isinstance(raw_hyps, list) and raw_hyps:
        beliefs = [
            FoldBelief.from_dict(h, seq_len=seq_len, default_id=f"H{idx+1}")
            for idx, h in enumerate(raw_hyps)
            if isinstance(h, dict)
        ]
    elif isinstance(obj, dict) and ("sse" in obj or "contacts" in obj):
        beliefs = [FoldBelief.from_dict(obj, seq_len=seq_len, default_id="H1")]
    else:
        return [], "JSON lacked 'hypotheses' list"

    summary = str(obj.get("reasoning_summary", ""))
    return beliefs, summary
