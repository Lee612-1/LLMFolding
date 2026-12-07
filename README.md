# LLMFolding: Behavioral Attribution for 3D Protein Geometry in Tool-Augmented LLMs

Code, benchmark manifests, evaluation scripts, 3D folding solvers (`FrameGas v3` and `TorsionLBFGS`), archived outputs, and reproduction tools for evaluating whether tool-augmented large language models perform genuine 3D inter-residue orientation reasoning or rely on surface shortcuts and solver feedback echoing.

## Overview

We evaluate 3D inter-residue orientation prediction across a two-tier family-disjoint monomer cohort (**160** single-chain natural proteins for broad capability probing, and a nested **32**-protein diagnostic subset for multi-arm interventions):

1. **Stage 1 — 3D Orientation Probing (`N = 160`):** Evaluates frontier LLM deployments across three output formats (Direct Angles, Quadrant Probabilities, and Local Direction Vectors) against a sequence-blind separation baseline and a byte-matched, decoder-aligned 656K-parameter Transformer, plus matched-recipe 3-seed bidirectional vs. causal attention ablations.
2. **Stage 2 — Counterfactual Cue Attribution (`N = 32`):** Edits one evidence source at a time (intact, masked sequence, permuted Z-scores, rewired endpoints) under identical blinded coupling order for both orientation and distance prediction against a four-feature linear baseline.
3. **Stage 3 — Feedback Echoing & Closed-Loop Controls (`N = 32`):** Evaluates identical-wording Round-2 feedback perturbations (unperturbed solver angles, ±15°/±45°/±90° shifts, and wrong-protein solver angles) alongside matched-budget 32-start closed-loop folding controls and dual-solver sparse-contact sensitivity checks.

## Repository Structure

```text
LLMFolding/
├── src/llmfold/                  # Core geometry, DCA, matched Transformer, FrameGas v3 & TorsionLBFGS solvers
├── scripts/                      # Probing, training, counterfactual, perturbation, stats & plotting scripts
├── data/manifests/               # 160-family & 32-family benchmark manifests and filtering waterfall
└── results/confirm160/           # Archived benchmark outputs, preregistration lock, matched ablations & raw logs
    ├── confirm160_preregistration_lock.json
    ├── confirm160_blind_panels.json
    ├── confirm160_ground_truth_and_baselines.csv
    ├── s3_orientation_assay/     # Stage 1 primary 160-family predictions
    ├── s4_p1b_causal/            # Stage 2 distance counterfactuals
    ├── s4_p3b_code_assisted/     # Formula-to-code & sandboxed pure-NumPy checks
    ├── s4_feedback_antiecho/     # Stage 3 matched-budget closed-loop controls
    ├── s4_oracle1L_sensitivity/  # Dual-solver sparse-contact sensitivity
    ├── s5_final_analysis/        # Primary confirmatory conjunction & family-level skills
    └── attribution_suite/        # Q4 decoder alignment, orientation counterfactuals, feedback perturbations,
                                  # 3-seed matched causal ablations, and raw U2/U3 JSONL logs
```

## Quick Reproduction

Install dependencies:

```bash
pip install -r requirements.txt
export PYTHONPATH="$(pwd)/src:$PYTHONPATH"
```

Reproduce all paired statistics, bootstrap CIs, permutation tests, Holm adjustments, and matched-ablation contrasts directly from archived outputs (CPU-only, ~10 seconds):

```bash
python3 scripts/run_attribution_stats.py
python3 scripts/reproduce_benchmark_tables.py
python3 scripts/analyze_pillar4_results.py
```

## Re-Running Live API or GPU Experiments

To re-run live LLM intervention suites (requires an OpenAI-compatible API endpoint):

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"

# Stage 2 orientation counterfactuals (32 proteins x 4 arms)
python3 scripts/run_ori_counterfactuals.py

# Stage 3 identical-wording feedback perturbation suite (32 proteins x 5 arms)
python3 scripts/run_feedback_perturb.py
```

To re-train the 656K Matched-Evidence Transformer and matched-recipe 3-seed causal/bidirectional ablations on GPU (requires PyTorch with CUDA and pre-built `train_base` packet cache):

```bash
export LLMFOLD_ROOT="$(pwd)"
python3 scripts/a800_matched_causal_ablation.py --jobs bidir_full:42,causal_full:42
```

Reference implementations of the 3D coordinate solvers (`FrameGas v3` and `TorsionLBFGS`) and the closed-loop evaluation harness live in `src/llmfold/trifold/frame_gas_gpu.py`, `src/llmfold/trifold/frame_gas_dense.py`, `src/llmfold/trifold/torsion_lbfgs_solver.py`, and `scripts/run_confirm32_s4_feedback_antiecho.py`.
