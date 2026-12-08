# The Proposal–Basin Wall: Diagnosing Generation–Verification Asymmetry in Protein Structure Reasoning with LLMs

This repository contains the identifier-blinded sandbox harness, evaluation metrics, experiment scripts, control baselines, summary results, and figure-generation code for our diagnostic study of general-purpose reasoning-and-code LLMs (`Claude-Opus-5.5` and `Gemini-4-Neon`) on protein folding, verification, test-time search, and *de novo* design.

## Key Findings Summary

| Experiment | Focus | Key Result (Both Model Families) |
|---|---|---|
| **Exp. 1** (`study2_anchoring`) | Contact Reconstruction vs. Blind Folding ($N=12$ contamination-mitigated 2026 PDB monomers) | Blind folding: `0.220` / `0.257` TM (`13.5–17.1 Å`). Zero-coordinate distance contacts (C5): `0.918` / `0.895` std (`0.944` best-hand) TM, matching a tuned 5-start + non-contact classical solver on C5 best-hand (`0.920`) and outperforming it on binary C4 contacts (`p <= 0.021`). |
| **Exp. 2** (`study3b_natural_funnel`, `study1_funnel`) | Sequence-Conditioned Discrimination & Controls ($N=8$ natural 4-way; $N=16/\sigma$ 3-helix isomers) | Natural 4-way: `7/8, 8/8` ($\sigma_0$) and `8/8, 7/7` valid [`7/8` all runs] ($\sigma_2 \approx 2.0\text{ Å}$); shuffled-sequence controls drop both LLMs to `2/8` (`25%` chance; Gemini McNemar $p=0.031$); a fixed non-LLM Kyte–Doolittle burial+contact baseline reaches `7/8` on both shells. |
| **Exp. 3** (`study1_funnel`) | Formal Error Decomposition & Same-Pool Selectors ($N=12$ 3-helix bundles, 222 archived candidates) | $\text{Total Error} = \text{Proposal Gap (0.25–0.34)} + \text{Verifier Regret (0.10–0.12)}$. Same 23 pools: Random `0.529`/`0.560`, Fixed KD `0.515`/`0.672`, LLM Self `0.541`/`0.648`, External $C_\alpha$-ProteinMPNN `0.650`/`0.730` (`23/23` hand, pair-clustered $n=6$ $p=0.031, 0.047$; Oracle `0.656`/`0.752`). |
| **Exp. 4** (`study3a_design`) | Fold-Class Designability Gap & Shared-Reference Round-Trip (18 designs, 18 sequences) | All-$\alpha$ (`0.893` scTM) separates completely from Mixed $\alpha/\beta$ and All-$\beta$ (`0.476`; AUROC = `1.00`, $p=1.1\times 10^{-4}$). Blind round-trip degrades on `17/18` sequences (`12/12` unique backbones, $p=2.4\times 10^{-4}$; `5/6` LLM's own inverse-folded sequences, $p=0.047$). |

## Repository Structure

```text
├── lib/
│   ├── metrics.py                         # Zhang-Skolnick TM-score, Kabsch RMSD, CA-lDDT, geometry audit, handedness
│   └── sandbox.py                         # Identifier-blinded opaque Python execution sandbox harness
├── scripts/
│   ├── study2_anchoring_decoupling.py     # Exp. 1: 6-condition anchoring & zero-coordinate contact ladder
│   ├── study3b_natural_funnel.py          # Exp. 2a: 4-way natural 2026 monomer fold recognition
│   ├── study1_funnel_fragility.py         # Exp. 2b & Exp. 3: Synthetic 3-helix isomers & Generate-and-Verify search
│   ├── study3a_design_roundtrip.py        # Exp. 4: Multi-class backbone design, inverse folding, blind round-trip
│   ├── control_nonllm_and_artifacts.py    # Simple classical MDS+L-BFGS, sequence-free heuristics, McNemar tests
│   ├── control_reviewer_suite.py          # Tuned 5-start classical solver, fixed KD baseline, error decomposition & cluster stats
│   ├── control_study3b_shuffled_seq.py    # Exp. 2a shuffled-sequence negative control
│   ├── analyze_studies_1_2_3b.py          # Statistical summaries & bootstrap CIs (Exps. 1–3)
│   ├── analyze_all_studies.py             # Combined statistical summary across all experiments
│   ├── make_fig0_schematic.py             # Figure 1: Proposal–Basin framework & capability matrix
│   ├── make_figures_1_2_3.py              # Figures 2–4: Exps. 1, 2, and 3
│   ├── make_fig4_design_roundtrip.py      # Figure 5: Exp. 4 designability & shared-reference round-trip
│   └── make_fig5_appendix.py              # Appendix Figure 6: lDDT & inverse-folding diagnostics
├── data/                                  # Benchmark manifest and ESMFold reference summary
├── results/                               # Archived summary CSVs, control outputs, and CA-ProteinMPNN scores
└── figures/                               # Pre-generated vector PDF and 300-DPI PNG figures
```

## Quickstart: Reproducing All Figures and Tables

No API keys are required to regenerate all figures and summary tables from the archived CSV/JSON outputs:

```bash
pip install -r requirements.txt

python3 scripts/make_fig0_schematic.py
python3 scripts/make_figures_1_2_3.py
python3 scripts/make_fig4_design_roundtrip.py
python3 scripts/make_fig5_appendix.py
```

## Re-Running LLM Sandbox Experiments (Optional)

To re-run live LLM sandbox evaluations, provide your API credentials via environment variables (never commit keys):

```bash
export CLAUDE_API_KEY="..."
export GEMINI_API_KEY="..."
```

See `lib/sandbox.py` for the identifier-blinded temporary-directory execution harness and two-step `<DONE>`/JSON verification gate.
