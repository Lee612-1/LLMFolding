"""TriFold-Kit: Zero-NN, AlphaFold-Inspired Differentiable Folding Primitives for LLMs.

Provides five pure-math / classical-physics primitives (zero pretrained neural networks,
zero external databases, zero internet):
1. `analyze_sequence(seq)` — Exact 1-indexed sequence profile, Kyte-Doolittle (1982),
   Eisenberg (1982) alpha/beta hydrophobic moments, Chou-Fasman (1978) propensities,
   internal repeat autocorrelation, turn/Pro/Gly/Cys landmarks.
2. `fold_se3(seq, sse, ...)` — Triangle Inequality Bound Smoothing (Havel 1983) ->
   Dual-Enantiomer Chiral Stage-0 CA Embedding -> Batched Differentiable SE(3) Rigid
   Residue-Gas Optimization (Engh-Huber 1991 peptide geometry, directional alpha/beta
   H-bonds, co-facial beta CB pleating, Levitt 1976 side-chain centroids, Miyazawa-Jernigan
   1996 statistical contact potential) -> Unsupervised Ensemble Consensus (iLDDT / iPAE).
3. `diagnose(bb, seq, ...)` — Quantitative 3D geometric & biophysical audit (MJ96 contact
   energy, Levitt clashes, non-local H-bonds, Chou-Fasman compatibility, exposed hydrophobics,
   SSE midpoint matrix, Ramachandran %, peptide geometry).
4. `consensus_polish(bb_list, seq, ...)` — Multi-model structural consensus refinement
   weighting core pairs inversely by ensemble variance w_ij ~ 1/(1 + sigma_ij^2).
5. `save_pdb(bb, seq, path)` — Guaranteed-valid standard (N, CA, C, O) backbone PDB writer.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from llmfold.eval.metrics import (
    compute_geometry_quality,
    compute_phi_psi,
    compute_tm_score,
    write_backbone_pdb,
)
from llmfold.trifold.hierarchical_se3 import run_level1_rigid_sse_search
from llmfold.trifold.mj_physics import sequence_levitt_params, sequence_mj_matrix
from llmfold.trifold.schema import FoldBelief, ResidueContact
from llmfold.trifold.se3_solver import solve_se3_residue_gas
from llmfold.trifold.seq_physics import (
    CF_ALPHA,
    CF_BETA,
    KD_HYDRO,
    analyze_sequence as _analyze_sequence,
    format_sequence_profile,
)
from llmfold.trifold.torsion_solver import solve_torsion_space
from llmfold.trifold.triangle_dg import run_triangle_dg


def analyze_sequence(seq: str, print_report: bool = True) -> Dict[str, Any]:
    """Run classical sequence-intrinsic biophysical analysis and optionally print report."""
    ana = _analyze_sequence(seq)
    txt = format_sequence_profile(seq, ana)
    if print_report:
        print(txt)
    ana["report"] = txt
    return ana


def make_helix_ca(n_res: int, start_xyz=(0.0, 0.0, 0.0), axis_dir=(0.0, 0.0, 1.0), phase_deg: float = 0.0) -> np.ndarray:
    """Helper: build ideal right-handed alpha-helix CA coordinates (n_res, 3) along axis_dir."""
    u = np.asarray(axis_dir, dtype=np.float64)
    u = u / max(1e-8, np.linalg.norm(u))
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    v1 = ref - np.dot(ref, u) * u
    v1 /= np.linalg.norm(v1)
    v2 = np.cross(u, v1)
    p0 = np.asarray(start_xyz, dtype=np.float64)
    pts = np.zeros((n_res, 3), dtype=np.float64)
    for k in range(n_res):
        ang = math.radians(phase_deg + 100.0 * k)
        pts[k] = p0 + (1.50 * k) * u + 2.30 * (math.cos(ang) * v1 + math.sin(ang) * v2)
    return pts


def make_strand_ca(n_res: int, start_xyz=(0.0, 0.0, 0.0), axis_dir=(0.0, 1.0, 0.0), pleat_dir=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Helper: build ideal pleated beta-strand CA coordinates (n_res, 3)."""
    u = np.asarray(axis_dir, dtype=np.float64)
    u = u / max(1e-8, np.linalg.norm(u))
    p = np.asarray(pleat_dir, dtype=np.float64)
    p = p - np.dot(p, u) * u
    if np.linalg.norm(p) < 1e-6:
        ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
        p = ref - np.dot(ref, u) * u
    p /= np.linalg.norm(p)
    p0 = np.asarray(start_xyz, dtype=np.float64)
    pts = np.zeros((n_res, 3), dtype=np.float64)
    for k in range(n_res):
        pts[k] = p0 + (3.30 * k) * u + (0.90 if k % 2 == 0 else -0.90) * p
    return pts


def fold_se3(
    seq: str,
    sse: Optional[List[Dict[str, Any]]] = None,
    beta_pairings: Optional[List[Dict[str, Any]]] = None,
    sse_contacts: Optional[List[Dict[str, Any]]] = None,
    contacts: Optional[List[Dict[str, Any]]] = None,
    buried_residues: Optional[List[int]] = None,
    rg_scale: float = 1.0,
    init_ca: Optional[np.ndarray] = None,
    init_ca_weight: float = 0.45,
    batch_size: int = 6,
    test_both_enantiomers: bool = True,
    use_triangle_smoothing: bool = True,
    use_mj96: bool = True,
    use_hierarchical_se3: bool = True,
    solver_type: str = "se3",
    steps_stage0: int = 220,
    steps_stage1: int = 220,
    steps_stage2: int = 180,
    seed: int = 42,
    hypothesis_id: str = "H1",
    fold_summary: str = "",
) -> Dict[str, Any]:
    """Fold a protein using Triangle Bound Smoothing + Differentiable SE(3) Rigid Residue-Gas.

    If `init_ca` (L, 3) is supplied by the agent's custom geometric builder, half the batch
    starts from `init_ca` (plus slight perturbations, and optionally its mirror if
    `test_both_enantiomers=True`) while the rest starts from Triangle-Smoothed Metric MDS!
    If `init_ca_weight > 0` and `init_ca` is supplied, soft pairwise CA distances from `init_ca`
    are also added as flexible guidance restraints (`+- 2.0 A`) so custom Python scaffolds are
    faithfully refined into physically valid all-backbone (N, CA, C, O) folds!
    """
    L = len(seq)
    belief_dict: Dict[str, Any] = {
        "hypothesis_id": hypothesis_id,
        "fold_summary": fold_summary,
        "sse": sse or [],
        "beta_pairings": beta_pairings or [],
        "sse_contacts": sse_contacts or [],
        "contacts": list(contacts or []),
        "buried_residues": buried_residues or [],
        "rg_scale": rg_scale,
    }
    belief = FoldBelief.from_dict(belief_dict, seq_len=L, default_id=hypothesis_id)

    # If agent supplied a custom CA scaffold with positive guidance weight, add soft pairwise
    # distance restraints from init_ca so SE(3) refines around it cleanly without losing topology
    if init_ca is not None and init_ca_weight > 0.0:
        ca_arr = np.asarray(init_ca, dtype=np.float64)
        if ca_arr.shape == (L, 3) and np.all(np.isfinite(ca_arr)):
            d_init = np.linalg.norm(ca_arr[:, None, :] - ca_arr[None, :, :], axis=-1)
            # Sample informative non-local pairs (every 2nd residue for speed & smoothness)
            step = max(1, L // 35)
            for i in range(0, L, step):
                for j in range(i + 4, L, step):
                    d = float(d_init[i, j])
                    if 3.8 <= d <= 28.0:
                        tol = max(1.5, 0.14 * d)
                        belief.contacts.append(
                            ResidueContact(
                                i=i + 1,
                                j=j + 1,
                                d_min=max(3.6, d - tol),
                                d_max=d + tol,
                                atom="CA",
                                weight=float(init_ca_weight),
                                kind="scaffold",
                            )
                        )

    dg = run_triangle_dg(
        belief=belief,
        seq=seq,
        num_samples=batch_size,
        seed=seed,
        use_triangle_smoothing=use_triangle_smoothing,
        use_sse_layout_seeds=True,
    )

    # Inject Hierarchical Level-1 Rigid-SSE SE(3) assemblies (24 parallel 6-DOF restarts -> top seeds)
    used_hier = False
    if use_hierarchical_se3 and solver_type == "se3" and len(belief.sse) >= 2:
        n_hier = max(2, batch_size - 2)
        hier_seeds = run_level1_rigid_sse_search(
            belief=belief,
            dg=dg,
            seq=seq,
            init_ca=init_ca,
            n_restarts=24,
            n_keep=n_hier,
            steps=220,
            use_mj96=use_mj96,
            seed=seed,
        )
        mds_keep = dg.mds_coords[: max(0, batch_size - len(hier_seeds))]
        dg.mds_coords = hier_seeds + mds_keep
        used_hier = True
    elif init_ca is not None:
        ca_arr = np.asarray(init_ca, dtype=np.float64)
        if ca_arr.shape == (L, 3) and np.all(np.isfinite(ca_arr)):
            rng = np.random.default_rng(seed + 7)
            dg.mds_coords[0] = ca_arr.copy()
            if batch_size >= 2:
                dg.mds_coords[1] = ca_arr + rng.normal(0.0, 0.7, size=ca_arr.shape)
            if batch_size >= 3 and test_both_enantiomers:
                mir = ca_arr.copy()
                mir[:, 2] *= -1.0
                dg.mds_coords[2] = mir
    elif test_both_enantiomers and batch_size >= 4:
        for m in range(batch_size // 2, batch_size):
            dg.mds_coords[m] = dg.mds_coords[m - batch_size // 2].copy()
            dg.mds_coords[m][:, 2] *= -1.0

    if solver_type == "torsion":
        traj = solve_torsion_space(
            belief=belief,
            dg=dg,
            seq=seq,
            steps_stage1=steps_stage0 + steps_stage1,
            steps_stage2=steps_stage2,
            use_hydrophobic_physics=True,
            use_hbond_orient=True,
            use_macro_fape=False,
            seed=seed,
        )
    else:
        # When Level-1 Rigid-SSE already converged crisp SSEs, use gentle Stage-0 loop smoothing
        # instead of blasting them with high-lr Stage 0!
        s0_steps = min(steps_stage0, 80) if used_hier else steps_stage0
        s0_lr = 0.06 if used_hier else 0.18
        traj = solve_se3_residue_gas(
            belief=belief,
            dg=dg,
            seq=seq,
            steps_stage0=s0_steps,
            steps_stage1=steps_stage1,
            steps_stage2=steps_stage2,
            lr_stage0=s0_lr,
            use_hydrophobic_physics=True,
            use_mj96=use_mj96,
            use_hbond_orient=True,
            use_stage0_chiral=True,
            use_macro_fape=False,
        )

    diag = diagnose(traj.best_bb, seq, sse=sse)
    diag["triangle_contradictions"] = dg.contradictions[:8]
    diag["num_contradictions"] = dg.num_contradictions
    diag["ensemble_consensus_TM"] = traj.consensus_tm
    diag["mean_iLDDT"] = round(float(traj.per_res_ilddt.mean()), 3)
    diag["low_confidence_regions"] = traj.restraint_diagnostics.get("low_confidence_regions", [])
    diag["violated_contacts"] = traj.restraint_diagnostics.get("violated_contacts", [])
    diag["beta_sheet_status"] = traj.restraint_diagnostics.get("beta_sheet_status", [])

    return {
        "best_bb": traj.best_bb,
        "all_bb": traj.all_bb,
        "best_idx": traj.best_idx,
        "energy": traj.total_energy,
        "energy_breakdown": traj.energy_breakdown,
        "rank_score": traj.composite_rank_score,
        "consensus_tm": traj.consensus_tm,
        "per_res_ilddt": traj.per_res_ilddt,
        "diagnostics": diag,
    }


def diagnose(bb: np.ndarray, seq: str, sse: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Comprehensive zero-NN biophysical & geometric audit of a (L, 4, 3) backbone."""
    L = len(seq)
    N, CA, C, O = bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3]
    geom = compute_geometry_quality(bb, seq)

    # Virtual L-chiral CB & Levitt (1976) side-chain centroid SC
    e1 = (C - CA) / np.maximum(1e-6, np.linalg.norm(C - CA, axis=1, keepdims=True))
    n_rel = N - CA
    e2 = n_rel - (n_rel * e1).sum(axis=1, keepdims=True) * e1
    e2 = e2 / np.maximum(1e-6, np.linalg.norm(e2, axis=1, keepdims=True))
    e3 = np.cross(e1, e2)
    CB = CA + (-0.5330) * e1 + (-0.7740) * e2 + (-1.2030) * e3
    cb_u = (CB - CA) / np.maximum(1e-6, np.linalg.norm(CB - CA, axis=1, keepdims=True))

    sc_dist, sc_rad = sequence_levitt_params(seq)
    SC = CA + sc_dist[:, None] * cb_u
    d_sc = np.linalg.norm(SC[:, None, :] - SC[None, :, :], axis=-1)
    d_cb = np.linalg.norm(CB[:, None, :] - CB[None, :, :], axis=-1)
    d_no = np.linalg.norm(N[:, None, :] - O[None, :, :], axis=-1)
    sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])

    # Miyazawa-Jernigan (1996) contact energy (negative = better hydrophobic/specific packing!)
    mj_mat = sequence_mj_matrix(seq, specific=True)
    tri4 = np.triu(sep >= 4, k=1)
    mj_contacts = (d_sc < 6.8) & tri4
    mj_energy = float(mj_mat[mj_contacts].sum() / L)

    # Levitt side-chain steric clashes
    has_cb = np.array([a != "G" for a in seq])
    rmin = 0.78 * (sc_rad[:, None] + sc_rad[None, :])
    sc_clashes = int(np.sum((d_sc < rmin) & np.triu((sep >= 3) & (has_cb[:, None] & has_cb[None, :]), k=1)))

    # Realized secondary structure & non-local H-bonds
    non_pro = np.array([a != "P" for a in seq])
    nonlocal_hb = int(np.sum((sep >= 6) & (d_no >= 2.5) & (d_no <= 3.4) & non_pro[:, None]))
    helix_hb = int(np.sum((np.arange(L)[:, None] - np.arange(L)[None, :] == 4) & (d_no >= 2.5) & (d_no <= 3.4) & non_pro[:, None]))

    # Chou-Fasman sequence-to-structure compatibility
    phi, psi = compute_phi_psi(bb)
    cf_scores = []
    for i in range(1, L - 1):
        pa, pb = CF_ALPHA.get(seq[i], 1.0), CF_BETA.get(seq[i], 1.0)
        if -100 <= phi[i] <= -35 and -70 <= psi[i] <= -10:
            cf_scores.append(pa - pb)
        elif -175 <= phi[i] <= -60 and (psi[i] >= 80 or psi[i] <= -140):
            cf_scores.append(pb - pa)
        else:
            cf_scores.append(0.0)
    cf_compat = round(float(np.mean(cf_scores)) if cf_scores else 0.0, 4)

    # Exposed hydrophobics
    nbrs = ((d_cb < 8.5) & (sep >= 3)).sum(axis=1)
    exposed_hydro = [f"{aa}{i+1}(nbrs={int(nbrs[i])})" for i, aa in enumerate(seq) if aa in "IVLFMW" and nbrs[i] <= 3]

    # Realized SSE midpoint distances & crossing angles if SSEs given
    sse_pairs = []
    if sse:
        valid_s = [e for e in sse if isinstance(e, dict) and "start" in e and "end" in e]
        for a in range(len(valid_s)):
            for b in range(a + 1, len(valid_s)):
                e1_d, e2_d = valid_s[a], valid_s[b]
                s1, f1 = max(0, int(e1_d["start"]) - 1), min(L, int(e1_d["end"]))
                s2, f2 = max(0, int(e2_d["start"]) - 1), min(L, int(e2_d["end"]))
                if f1 <= s1 + 1 or f2 <= s2 + 1:
                    continue
                m1, m2 = CA[s1:f1].mean(0), CA[s2:f2].mean(0)
                dist = float(np.linalg.norm(m1 - m2))
                v1 = CA[f1 - 1] - CA[s1]
                v2 = CA[f2 - 1] - CA[s2]
                cos_ang = float(np.dot(v1, v2) / max(1e-6, np.linalg.norm(v1) * np.linalg.norm(v2)))
                ang = round(math.degrees(math.acos(max(-1.0, min(1.0, cos_ang)))), 1)
                if dist < 16.0:
                    sse_pairs.append(f"{e1_d.get('id', a)}-{e2_d.get('id', b)}: d={dist:.1f}A, angle={ang}deg")

    # Unified biophysical quality score (higher is better — zero fake-helix bias!)
    flory = 2.2 * (L ** 0.38)
    rg_pen = max(0.0, geom["rg"] / flory - 1.55) + max(0.0, 0.72 - geom["rg"] / flory)
    bio_score = (
        1.5 * geom["rama_allowed_frac"]
        - 0.6 * mj_energy
        + 1.6 * cf_compat
        + 0.8 * min(1.0, nonlocal_hb / max(1.0, 0.25 * L))
        - 1.2 * geom["clash_per_res"]
        - 0.25 * (sc_clashes / max(1, L))
        - 8.0 * geom["peptide_cn_mae"]
        - 1.0 * rg_pen
    )

    return {
        "biophysical_score": round(float(bio_score), 4),
        "mj96_energy_per_res": round(mj_energy, 4),
        "cf_ss_compat": cf_compat,
        "nonlocal_hbonds": nonlocal_hb,
        "helix_hbonds": helix_hb,
        "backbone_clashes": geom["clash_pairs"],
        "sidechain_clashes": sc_clashes,
        "rama_allowed_frac": geom["rama_allowed_frac"],
        "peptide_cn_mae": geom["peptide_cn_mae"],
        "rg_A": geom["rg"],
        "flory_rg_A": round(flory, 2),
        "exposed_hydrophobics": exposed_hydro[:12],
        "sse_packing": sse_pairs[:12],
    }


def consensus_polish(
    bb_list: Sequence[np.ndarray],
    seq: str,
    sse: Optional[List[Dict[str, Any]]] = None,
    beta_pairings: Optional[List[Dict[str, Any]]] = None,
    contacts: Optional[List[Dict[str, Any]]] = None,
    rg_scale: float = 1.0,
    use_mj96: bool = True,
    seed: int = 123,
) -> Dict[str, Any]:
    """Compute cluster-filtered variance-weighted consensus distance restraints across models
    (stronger restraints on low-variance core pairs, softer on variable loops) and run
    a fast SE(3) + Levitt/MJ96 precision polish."""
    L = len(seq)
    arr_list = [np.asarray(b, dtype=np.float64) for b in bb_list]
    if len(arr_list) == 0:
        raise ValueError("bb_list must be non-empty")
    if len(arr_list) == 1:
        return fold_se3(
            seq=seq,
            sse=sse,
            beta_pairings=beta_pairings,
            contacts=contacts,
            rg_scale=rg_scale,
            init_ca=arr_list[0][:, 1, :],
            init_ca_weight=0.8,
            batch_size=4,
            test_both_enantiomers=False,
            use_mj96=use_mj96,
            steps_stage0=80,
            steps_stage1=160,
            steps_stage2=180,
            seed=seed,
        )

    # Filter to same-cluster models (TM >= 0.45 to anchor arr_list[0], or top-half closest)
    ref_ca = arr_list[0][:, 1, :]
    tms = [compute_tm_score(b[:, 1, :], ref_ca) for b in arr_list]
    keep = [i for i, tm in enumerate(tms) if tm >= 0.45]
    if len(keep) < 2:
        order = np.argsort(tms)[::-1]
        keep = [int(x) for x in order[: max(2, len(arr_list) // 2)]]
    cas = np.stack([arr_list[i][:, 1, :] for i in keep], axis=0)  # (K', L, 3)
    dmats = np.linalg.norm(cas[:, :, None, :] - cas[:, None, :, :], axis=-1)
    d_mean = dmats.mean(axis=0)
    d_std = dmats.std(axis=0)

    cons_contacts = list(contacts or [])
    step = max(1, L // 40)
    for i in range(0, L, step):
        for j in range(i + 4, L, step):
            sig = float(d_std[i, j])
            mu = float(d_mean[i, j])
            if sig < 2.2 and 3.8 <= mu <= 24.0:
                w = round(1.2 / (1.0 + sig * sig), 3)
                tol = max(0.6, min(2.0, sig + 0.5))
                cons_contacts.append(
                    {"i": i + 1, "j": j + 1, "d_min": max(3.6, mu - tol), "d_max": mu + tol, "atom": "CA", "weight": w, "kind": "consensus"}
                )

    return fold_se3(
        seq=seq,
        sse=sse,
        beta_pairings=beta_pairings,
        contacts=cons_contacts,
        rg_scale=rg_scale,
        init_ca=arr_list[0][:, 1, :],
        init_ca_weight=0.3,
        batch_size=4,
        test_both_enantiomers=False,
        use_mj96=use_mj96,
        steps_stage0=100,
        steps_stage1=160,
        steps_stage2=180,
        seed=seed,
    )


def save_pdb(bb: np.ndarray, seq: str, out_path: str = "pred.pdb", chain_id: str = "A") -> str:
    """Write a guaranteed-valid (N, CA, C, O) backbone PDB file."""
    p = Path(out_path)
    write_backbone_pdb(np.asarray(bb, dtype=np.float64), seq, p, chain_id=chain_id)
    return str(p)
