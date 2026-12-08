# The Proposal–Basin Wall: Diagnosing Generation–Verification Asymmetry in Protein Structure Reasoning with LLMs

This repository contains the identifier-blinded sandbox harness, evaluation metrics, experiment scripts, control baselines, summary results, and figure-generation code for our diagnostic study of general-purpose reasoning-and-code LLMs (`Claude-Opus-5.5` and `Gemini-4-Neon`) on protein folding, verification, test-time search, and *de novo* design.

## Key Findings Summary

| Experiment | Focus | Key Result (Both Model Families) |
|---|---|---|
| **Exp. 1** (`study2_anchoring`) | Contact Reconstruction vs. Blind Folding ($N=12$ low-homology 2026 PDB monomers) | Blind folding: `0.220` / `0.257` TM (`13.5–17.1 Å`). Zero-coordinate distance contacts (C5): `0.918` / `0.895` std (`0.944` best-hand) TM, outperforming fixed classical MDS+L-BFGS (`0.815` std / `0.866` best-hand; `12/12` best-hand wins, $p=2.4\times 10^{-4}$). |
| **Exp. 2** (`study3b_natural_funnel`, `study1_funnel`) | Sequence-Conditioned Verification & Decoy Controls ($N=8$ natural 4-way; $N=16/\sigma$ 3-helix isomers) | Natural 4-way: `7/8, 8/8` ($\sigma_0$) and `8/8, 7/7` ($\sigma_2 \approx 2.0\text{ Å}$; per-cell $p<4\times 10^{-4}$). Sequence-free heuristics drop to `1/8–4/8` at $\sigma_2$; shuffled-sequence controls on the same crystal backbones drop both LLMs to `2/8` (`25.0%` chance; Gemini paired McNemar $p=0.031$). |
| **Exp. 3** (`study1_funnel`) | Test-Time Generate-and-Verify Search & Same-Pool Selectors ($N=12$ 3-helix bundles, 222 archived candidates) | On the exact same 23 archived pools: Random pool mean `0.529` / `0.560` TM $\to$ LLM self-verification `0.541` / `0.648` TM ($p=0.569, 0.102$ vs. random) $\to$ external $C_\alpha$-ProteinMPNN `0.650` / `0.730` TM (`23/23` correct handedness, $p=0.014, 0.039$ vs. LLM; Oracle best `0.656` / `0.752`). |
| **Exp. 4** (`study3a_design`) | Analytical Design Complexity & Shared-Reference Round-Trip (18 designs, 18 sequences) | All-$\alpha$ (`0.893` scTM) separates completely from Mixed $\alpha/\beta$ and All-$\beta$ (`0.476` scTM; AUROC = `1.00`, $p=1.1\times 10^{-4}$). Blind round-trip folding degrades on `17/18` sequences against the shared design reference (`0.691 -> 0.407` TM, $p=1.1\times 10^{-5}$). |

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
│   ├── control_nonllm_and_artifacts.py    # Non-LLM MDS+L-BFGS baseline, sequence-free decoy heuristics, McNemar tests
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
