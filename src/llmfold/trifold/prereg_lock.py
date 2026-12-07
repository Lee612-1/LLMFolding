"""Shared Cryptographic Preregistration Lock Verifier (Codex Review #14 & #15).

Recomputes:
  1. Canonical preimage SHA-256 (`sha256(json.dumps(lock["preimage"], sort_keys=True, indent=2))`),
  2. Every local artifact file SHA-256 listed in `artifact_sha256_digests` on disk,
  3. Remote A800 checkpoint bytes, remote folding drivers, and core solver modules (both via SSH
     from local launchers when `verify_remote_a800=True` AND directly on A800 inside remote drivers
     via `verify_a800_execution_lock`!).

Fails immediately if ANY manifest, prior, script, solver module, or checkpoint byte has been
modified since the lock was frozen.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Dict

ROOT = Path(".")
LOCK_PATH = ROOT / "results" / "confirm160" / "confirm160_preregistration_lock.json"

REMOTE_HOST = "user@gpu-host"
SSH_CTL = "/tmp/a800_ctl"
REMOTE_ROOT = "."

LOCAL_ARTIFACT_RELPATHS: Dict[str, str] = {
    "confirm160_manifest_csv": "data/manifests/confirm160_manifest.csv",
    "confirm160_reserves_csv": "data/manifests/confirm160_reserves.csv",
    "confirm160_waterfall_json": "data/manifests/confirm160_waterfall.json",
    "confirm160_with_depth_csv": "data/manifests/confirm160_with_depth.csv",
    "confirm32_subset_csv": "data/manifests/confirm32_subset.csv",
    "confirm160_blind_panels_json": "results/confirm160/confirm160_blind_panels.json",
    "confirm160_ground_truth_and_baselines_csv": "results/confirm160/confirm160_ground_truth_and_baselines.csv",
    "confirm160_esmfold_summary_csv": "results/confirm160/confirm160_esmfold_summary.csv",
    "frozen_preconfirm_prior_json": "results/confirm160/frozen_preconfirm_prior.json",
    "matched_comparator_summary_json": "results/confirm160/matched_comparator/matched_comparator_summary.json",
    "p2_prod_glycine_summary_json": "results/dev_pilot/p2_math_controls/p2_prod_glycine_summary.json",
    "script_s2_power_and_prereg": "scripts/s2_confirm160_power_and_prereg.py",
    "script_s3_orientation_assay": "scripts/run_confirm160_s3_orientation_assay.py",
    "script_s4_p1b_fixed": "scripts/run_confirm32_s4_p1b_fixed.py",
    "script_s4_feedback_antiecho": "scripts/run_confirm32_s4_feedback_antiecho.py",
    "script_s4_feedback_fold_step": "scripts/a800_s4_feedback_fold_step.py",
    "script_s4_oracle1L_sensitivity": "scripts/a800_confirm32_s4_oracle1L_sensitivity.py",
    "script_s4_sol_oracle_edges": "scripts/run_confirm32_s4_sol_oracle_edges.py",
    "script_s4_nuisance_p3b_hist": "scripts/run_confirm32_s4_p1b_nuisance_and_p3b_hist.py",
    "script_s5_primary_analysis": "scripts/run_confirm160_s5_primary_analysis.py",
    "module_matched_transformer": "src/llmfold/trifold/matched_evidence_transformer.py",
    "module_frame_gas_dense": "src/llmfold/trifold/frame_gas_dense.py",
    "module_frame_gas_gpu": "src/llmfold/trifold/frame_gas_gpu.py",
    "module_torsion_lbfgs": "src/llmfold/trifold/torsion_lbfgs_solver.py",
    "module_prereg_lock": "src/llmfold/trifold/prereg_lock.py",
}

REMOTE_A800_ARTIFACT_RELPATHS: Dict[str, str] = {
    "confirm32_subset_csv": "data/manifests/confirm32_subset.csv",
    "script_s4_feedback_fold_step": "scripts/a800_s4_feedback_fold_step.py",
    "script_s4_oracle1L_sensitivity": "scripts/a800_confirm32_s4_oracle1L_sensitivity.py",
    "module_frame_gas_dense": "src/llmfold/trifold/frame_gas_dense.py",
    "module_frame_gas_gpu": "src/llmfold/trifold/frame_gas_gpu.py",
    "module_torsion_lbfgs": "src/llmfold/trifold/torsion_lbfgs_solver.py",
    "module_matched_transformer": "src/llmfold/trifold/matched_evidence_transformer.py",
    "module_prereg_lock": "src/llmfold/trifold/prereg_lock.py",
    "a800_matched_evidence_transformer_best_pt": "results/confirm160/matched_comparator/matched_evidence_transformer_best.pt",
    "a800_geo_orient_base_best_pt": "results/stage2_b1/checkpoints/geo_orient_base_best.pt",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_preimage_sha256(preimage: dict) -> str:
    canonical = json.dumps(preimage, sort_keys=True, indent=2)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _verify_lock_header(expected_sha256: str, lock_path: Path) -> dict:
    if not lock_path.exists():
        raise FileNotFoundError(f"Missing preregistration lock: {lock_path}")
    lock = json.loads(lock_path.read_text())
    preimage = lock["preimage"]
    recomputed_preimage_sha = compute_preimage_sha256(preimage)
    if recomputed_preimage_sha != lock["preregistration_sha256"]:
        raise RuntimeError(
            f"Lock internal integrity failure: stored={lock['preregistration_sha256']} != recomputed={recomputed_preimage_sha}"
        )
    if expected_sha256 != recomputed_preimage_sha:
        raise RuntimeError(
            f"Caller SHA-256 mismatch: caller={expected_sha256} != lock={recomputed_preimage_sha}"
        )
    return lock


def verify_remote_a800_artifacts_via_ssh(
    lock: dict,
    remote_host: str = REMOTE_HOST,
    ssh_ctl: str = SSH_CTL,
    remote_root: str = REMOTE_ROOT,
) -> None:
    """Verify A800 checkpoints, remote drivers, core solvers, and lock JSON over SSH against caller-pinned lock."""
    digests = lock["preimage"]["artifact_sha256_digests"]
    rel_items = list(REMOTE_A800_ARTIFACT_RELPATHS.items())
    lock_rel = "results/confirm160/confirm160_preregistration_lock.json"
    paths_str = " ".join(f"{remote_root}/{rel}" for _, rel in rel_items) + f" {remote_root}/{lock_rel}"
    out = subprocess.check_output(
        ["ssh", "-S", ssh_ctl, "-o", "BatchMode=yes", remote_host, f"sha256sum {paths_str}"],
        text=True,
    )
    rem_map: Dict[str, str] = {}
    for ln in out.strip().splitlines():
        parts = ln.strip().split(None, 1)
        if len(parts) == 2:
            rem_map[parts[1].strip()] = parts[0].strip()

    for key, rel in rel_items:
        full_p = f"{remote_root}/{rel}"
        if key not in digests:
            raise RuntimeError(f"Missing required remote digest key {key!r} in lock")
        actual = rem_map.get(full_p)
        if actual != digests[key]:
            raise RuntimeError(
                f"Remote A800 artifact mismatch for {rel}: expected {digests[key][:12]}, got {str(actual)[:12]}"
            )
    local_lock_sha = sha256_file(LOCK_PATH)
    rem_lock_sha = rem_map.get(f"{remote_root}/{lock_rel}")
    if rem_lock_sha != local_lock_sha:
        raise RuntimeError(
            f"Remote A800 lock JSON mismatch: local={local_lock_sha[:12]} != remote={str(rem_lock_sha)[:12]}"
        )


def verify_preregistration_lock(
    expected_sha256: str,
    root: Path = ROOT,
    lock_path: Path = LOCK_PATH,
    verify_remote_a800: bool = False,
) -> dict:
    lock = _verify_lock_header(expected_sha256, lock_path)
    digests = lock["preimage"]["artifact_sha256_digests"]
    for key, rel in LOCAL_ARTIFACT_RELPATHS.items():
        if key not in digests:
            raise RuntimeError(f"Missing required digest key {key!r} in preregistration lock")
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing locked artifact file: {p}")
        actual = sha256_file(p)
        if actual != digests[key]:
            raise RuntimeError(f"Locked artifact modified on disk: {rel} (expected {digests[key][:12]}, got {actual[:12]})")
    if verify_remote_a800:
        verify_remote_a800_artifacts_via_ssh(lock)
    return lock


def verify_a800_execution_lock(expected_sha256: str, root: Path = Path(REMOTE_ROOT)) -> dict:
    """Run directly on A800 inside remote folding drivers before executing any computation."""
    lock_path = root / "results" / "confirm160" / "confirm160_preregistration_lock.json"
    lock = _verify_lock_header(expected_sha256, lock_path)
    digests = lock["preimage"]["artifact_sha256_digests"]
    for key, rel in REMOTE_A800_ARTIFACT_RELPATHS.items():
        if key not in digests:
            raise RuntimeError(f"Missing required A800 digest key {key!r} in preregistration lock")
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing locked A800 artifact file: {p}")
        actual = sha256_file(p)
        if actual != digests[key]:
            raise RuntimeError(f"Locked A800 artifact modified on disk: {rel} (expected {digests[key][:12]}, got {actual[:12]})")
    return lock
