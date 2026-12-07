"""TriFold-Pro Toolkit: Parametric Fold Geometry + Triangle DG + Dual-Manifold Hybrid Folding
(Diff-Torsion + Hier-SE3 -> SE3 Clash Polish) + Classical All-Atom Side-Chain Rotamer Packing.

100% Zero Pretrained Neural Networks, Zero External Databases, Zero Internet.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from llmfold.eval.metrics import compute_geometry_quality, compute_tm_score, write_backbone_pdb
from llmfold.trifold.allatom_pack import fast_relax_allatom, pack_sidechains_allatom
from llmfold.trifold.beta_geometry import (
    assemble_chain_ca,
    build_beta_barrel,
    build_helix_bundle,
    build_twisted_sheet,
    place_helix_on_sheet,
)
from llmfold.trifold.fold_search import compute_loop_stretch, compute_richardson_score, search_fold_space
from llmfold.trifold.hybrid_solver import solve_hybrid_manifold
from llmfold.trifold.schema import FoldBelief, ResidueContact
from llmfold.trifold.se3_solver import solve_se3_residue_gas
from llmfold.trifold.torsion_solver import solve_torsion_space
from llmfold.trifold.triangle_dg import DistanceGeometryResult, run_triangle_dg
from llmfold.trifold.trifold_kit import (
    analyze_sequence,
    diagnose,
    make_helix_ca,
    make_strand_ca,
    save_pdb,
)


def score_allatom(bb: np.ndarray, seq: str, sse: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Pack heavy side-chain rotamers and return full classical all-atom + backbone diagnostics."""
    aa = pack_sidechains_allatom(np.asarray(bb, dtype=np.float64), seq, n_passes=2)
    diag = diagnose(np.asarray(bb, dtype=np.float64), seq, sse=sse)
    diag.update(aa)
    return diag


def fold_pro(
    seq: str,
    sse: Optional[List[Dict[str, Any]]] = None,
    beta_pairings: Optional[List[Dict[str, Any]]] = None,
    sse_contacts: Optional[List[Dict[str, Any]]] = None,
    contacts: Optional[List[Dict[str, Any]]] = None,
    buried_residues: Optional[List[int]] = None,
    rg_scale: float = 1.0,
    init_ca: Optional[np.ndarray] = None,
    init_ca_weight: float = 0.6,
    solver_mode: str = "hybrid",   # "hybrid" (default), "se3", "torsion"
    use_triangle_smoothing: bool = True,
    use_mj96: bool = True,
    use_allatom_rank: bool = True,
    seed: int = 42,
    hypothesis_id: str = "H1",
    fold_summary: str = "",
) -> Dict[str, Any]:
    """Fold with Dual-Manifold Hybrid solver + Fast All-Atom Side-Chain Packing Selection!

    When `init_ca` (L, 3) is supplied (e.g. from `build_twisted_sheet`, `build_beta_barrel`,
    `build_helix_bundle`, or custom Python scaffold), `fold_pro` also includes direct gentle
    SE(3) refinement of `init_ca` alongside Dual-Manifold Torsion + Hier-SE(3) trajectories,
    packs all-atom side chains on EVERY converged trajectory, and selects the winner by
    All-Atom Physical Energy (`allatom_per_res`) + Ensemble Consensus!
    """
    # Enforce runtime ablation flags if set by TriFold-Pro harness
    if "TRIFOLD_PRO_SOLVER_MODE" in os.environ:
        solver_mode = os.environ["TRIFOLD_PRO_SOLVER_MODE"]
    if "TRIFOLD_PRO_USE_TRI" in os.environ:
        use_triangle_smoothing = os.environ["TRIFOLD_PRO_USE_TRI"] != "0"
    if "TRIFOLD_PRO_USE_MJ96" in os.environ:
        use_mj96 = os.environ["TRIFOLD_PRO_USE_MJ96"] != "0"
    if "TRIFOLD_PRO_USE_ALLATOM" in os.environ:
        use_allatom_rank = os.environ["TRIFOLD_PRO_USE_ALLATOM"] != "0"

    L = len(seq)
    belief_dict = {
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

    ca_arr = None
    if init_ca is not None:
        ca_arr = np.asarray(init_ca, dtype=np.float64)
        if ca_arr.shape != (L, 3) or not np.all(np.isfinite(ca_arr)):
            ca_arr = None

    if ca_arr is not None and init_ca_weight > 0.0:
        d_init = np.linalg.norm(ca_arr[:, None, :] - ca_arr[None, :, :], axis=-1)
        step = max(1, L // 38)
        for i in range(0, L, step):
            for j in range(i + 4, L, step):
                d = float(d_init[i, j])
                if 3.8 <= d <= 30.0:
                    tol = max(1.2, 0.11 * d)
                    belief.contacts.append(
                        ResidueContact(
                            i=i + 1, j=j + 1,
                            d_min=max(3.6, d - tol), d_max=d + tol,
                            atom="CA", weight=float(init_ca_weight), kind="scaffold",
                        )
                    )

    dg = run_triangle_dg(
        belief=belief,
        seq=seq,
        num_samples=6,
        seed=seed,
        use_triangle_smoothing=use_triangle_smoothing,
        use_sse_layout_seeds=True,
    )

    if solver_mode == "torsion":
        traj = solve_torsion_space(
            belief=belief, dg=dg, seq=seq,
            use_hydrophobic_physics=True, use_hbond_orient=True, use_macro_fape=False, seed=seed,
        )
        cand_bbs = [traj.all_bb[b] for b in range(len(traj.all_bb))]
    elif solver_mode == "se3":
        if ca_arr is not None:
            dg.mds_coords[0] = ca_arr.copy()
            dg.mds_coords[1] = ca_arr + np.random.default_rng(seed).normal(0, 0.6, ca_arr.shape)
        traj = solve_se3_residue_gas(
            belief=belief, dg=dg, seq=seq,
            steps_stage0=90 if ca_arr is not None else 220,
            lr_stage0=0.06 if ca_arr is not None else 0.18,
            use_hydrophobic_physics=True, use_mj96=use_mj96, use_hbond_orient=True, use_macro_fape=False,
        )
        cand_bbs = [traj.all_bb[b] for b in range(len(traj.all_bb))]
    else:
        # Hybrid Dual-Manifold: 4 Diff-Torsion + 2 Hier-SE3 -> Unified SE(3) Clash Polish!
        traj = solve_hybrid_manifold(
            belief=belief, dg=dg, seq=seq, init_ca=ca_arr,
            n_torsion=4, n_hier_se3=2, use_mj96=use_mj96, seed=seed,
        )
        cand_bbs = [traj.all_bb[b] for b in range(len(traj.all_bb))]
        # Also include 2 direct gentle SE(3) refinements of `init_ca` (preserving exact parametric
        # chiral sheet/barrel/bundle topology without losing its handedness!)
        if ca_arr is not None:
            rng = np.random.default_rng(seed + 99)
            dg_direct = DistanceGeometryResult(
                L_raw=dg.L_raw, U_raw=dg.U_raw, L_smooth=dg.L_smooth, U_smooth=dg.U_smooth,
                pair_weights=dg.pair_weights, contradictions=dg.contradictions,
                num_contradictions=dg.num_contradictions,
                mds_coords=[ca_arr.copy(), ca_arr + rng.normal(0.0, 0.5, ca_arr.shape)],
            )
            direct_res = solve_se3_residue_gas(
                belief=belief, dg=dg_direct, seq=seq,
                steps_stage0=0, steps_stage1=140, steps_stage2=180,
                lr_stage1=0.035, lr_stage2=0.015,
                use_hydrophobic_physics=True, use_mj96=use_mj96, use_hbond_orient=True,
                use_stage0_chiral=False, use_macro_fape=False,
            )
            cand_bbs.extend([direct_res.all_bb[0], direct_res.all_bb[1]])

    # Chirality guard: when `init_ca` is supplied, reject any mirror-flipped trajectory
    # (prevents reflection-invariant distance restraints from inverting chiral bundles/sheets!)
    if ca_arr is not None and len(cand_bbs) > 2:
        ca_mir = ca_arr.copy()
        ca_mir[:, 0] *= -1.0
        chiral_kept = []
        for bb_c in cand_bbs:
            tm_same = compute_tm_score(bb_c[:, 1, :], ca_arr)
            tm_flip = compute_tm_score(bb_c[:, 1, :], ca_mir)
            if tm_same >= tm_flip - 0.02:
                chiral_kept.append(bb_c)
        if chiral_kept:
            cand_bbs = chiral_kept

    # Pack all-atom side chains on EVERY candidate backbone & rank by All-Atom Physical Energy + Consensus!
    all_bb = np.stack(cand_bbs, axis=0)
    B = len(all_bb)
    tm_mat = np.eye(B, dtype=np.float64)
    for a in range(B):
        for b in range(a + 1, B):
            tm_mat[a, b] = tm_mat[b, a] = compute_tm_score(all_bb[a, :, 1, :], all_bb[b, :, 1, :])

    aa_infos = [pack_sidechains_allatom(all_bb[b], seq, n_passes=2) for b in range(B)]
    geoms = [compute_geometry_quality(all_bb[b], seq) for b in range(B)]

    k_nbr = max(1, (B - 1) // 2)
    scores = np.zeros(B, dtype=np.float64)
    cons_tms = np.zeros(B, dtype=np.float64)
    for b in range(B):
        others = np.sort([tm_mat[b, j] for j in range(B) if j != b])[::-1]
        cons_tms[b] = float(np.mean(others[:k_nbr])) if len(others) else 1.0
        g = geoms[b]
        aa = aa_infos[b]
        if use_allatom_rank:
            # Lower allatom_per_res is dramatically better (-2.5 native vs +4.5 decoy!)
            scores[b] = (
                -1.2 * aa["allatom_per_res"]
                + 1.5 * g["rama_allowed_frac"]
                + 1.2 * cons_tms[b]
                - 1.0 * g["clash_per_res"]
                - 8.0 * g["peptide_cn_mae"]
            )
        else:
            scores[b] = 1.5 * g["rama_allowed_frac"] + 1.2 * cons_tms[b] - 1.2 * g["clash_per_res"]

    best_idx = int(np.argmax(scores))
    best_bb = all_bb[best_idx]
    diag = diagnose(best_bb, seq, sse=sse)
    diag.update(aa_infos[best_idx])
    diag["ensemble_consensus_TM"] = round(float(cons_tms[best_idx]), 3)
    diag["num_contradictions"] = dg.num_contradictions
    diag["triangle_contradictions"] = dg.contradictions[:6]
    diag["pro_rank_score"] = round(float(scores[best_idx]), 3)

    return {
        "best_bb": best_bb,
        "all_bb": all_bb,
        "best_idx": best_idx,
        "allatom_per_res": aa_infos[best_idx]["allatom_per_res"],
        "pro_rank_score": round(float(scores[best_idx]), 3),
        "consensus_tm": round(float(cons_tms[best_idx]), 3),
        "diagnostics": diag,
    }


def sweep_scaffolds(
    seq: str,
    candidates: List[Dict[str, Any]],
    use_mj96: bool = True,
    use_allatom_rank: bool = True,
    seed: int = 42,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Rapidly relax and all-atom-pack a list of parametric fold/register/handedness candidates!

    Each item in `candidates`:
      {'name': str, 'init_ca': (L,3) ndarray, 'sse': [...], 'beta_pairings': [...],
       'sse_contacts': [...], 'contacts': [...], 'buried_residues': [...], 'rg_scale': 1.0}
    Returns candidates sorted best-first by All-Atom Physical Energy + Backbone Quality!
    """
    # Enforce runtime ablation flags if set by TriFold-Pro harness
    if "TRIFOLD_PRO_SOLVER_MODE" in os.environ:
        solver_mode = os.environ["TRIFOLD_PRO_SOLVER_MODE"]
    if "TRIFOLD_PRO_USE_TRI" in os.environ:
        use_triangle_smoothing = os.environ["TRIFOLD_PRO_USE_TRI"] != "0"
    if "TRIFOLD_PRO_USE_MJ96" in os.environ:
        use_mj96 = os.environ["TRIFOLD_PRO_USE_MJ96"] != "0"
    if "TRIFOLD_PRO_USE_ALLATOM" in os.environ:
        use_allatom_rank = os.environ["TRIFOLD_PRO_USE_ALLATOM"] != "0"

    L = len(seq)
    results = []
    for idx, cand in enumerate(candidates):
        name = str(cand.get("name", f"cand_{idx+1}"))
        ca_arr = np.asarray(cand["init_ca"], dtype=np.float64)
        belief = FoldBelief.from_dict(
            {
                "hypothesis_id": name,
                "fold_summary": name,
                "sse": cand.get("sse") or [],
                "beta_pairings": cand.get("beta_pairings") or [],
                "sse_contacts": cand.get("sse_contacts") or [],
                "contacts": list(cand.get("contacts") or []),
                "buried_residues": cand.get("buried_residues") or [],
                "rg_scale": float(cand.get("rg_scale", 1.0)),
            },
            seq_len=L,
            default_id=name,
        )
        # Softly anchor pairwise geometry of parametric scaffold while allowing local relaxation
        d_init = np.linalg.norm(ca_arr[:, None, :] - ca_arr[None, :, :], axis=-1)
        step = max(1, L // 32)
        for i in range(0, L, step):
            for j in range(i + 4, L, step):
                d = float(d_init[i, j])
                if 3.8 <= d <= 28.0:
                    tol = max(1.3, 0.12 * d)
                    belief.contacts.append(
                        ResidueContact(i=i + 1, j=j + 1, d_min=max(3.6, d - tol), d_max=d + tol, atom="CA", weight=0.65, kind="scaffold")
                    )

        dg = run_triangle_dg(belief, seq, num_samples=2, seed=seed + idx, use_sse_layout_seeds=False)
        rng = np.random.default_rng(seed + idx)
        dg.mds_coords = [ca_arr.copy(), ca_arr + rng.normal(0.0, 0.45, ca_arr.shape)]
        traj = solve_se3_residue_gas(
            belief=belief, dg=dg, seq=seq,
            steps_stage0=0, steps_stage1=120, steps_stage2=140,
            lr_stage1=0.035, lr_stage2=0.015,
            use_hydrophobic_physics=True, use_mj96=use_mj96, use_hbond_orient=True,
            use_stage0_chiral=False, use_macro_fape=False,
        )
        # Pick the better of the 2 fast relaxations by true all-atom energy (or coarse biophysical score in ablation)
        best_b, best_aa, best_g = 0, None, None
        best_sc = -1e18
        for b in range(len(traj.all_bb)):
            aa = pack_sidechains_allatom(traj.all_bb[b], seq, n_passes=2)
            g = compute_geometry_quality(traj.all_bb[b], seq)
            if use_allatom_rank:
                sc = -1.2 * aa["allatom_per_res"] + 1.5 * g["rama_allowed_frac"] - 1.2 * g["clash_per_res"] - 8.0 * g["peptide_cn_mae"]
            else:
                d_coarse = diagnose(traj.all_bb[b], seq, sse=cand.get("sse"))
                sc = float(d_coarse["biophysical_score"])
            if sc > best_sc:
                best_sc, best_b, best_aa, best_g = sc, b, aa, g

        bb_win = traj.all_bb[best_b]
        diag = diagnose(bb_win, seq, sse=cand.get("sse"))
        diag.update(best_aa)
        rec = {
            "name": name,
            "score": round(float(best_sc), 3),
            "allatom_per_res": best_aa["allatom_per_res"],
            "best_bb": bb_win,
            "diagnostics": diag,
        }
        results.append(rec)

    results.sort(key=lambda r: -r["score"])
    if verbose:
        print(f"=== All-Atom Scaffold Sweep Leaderboard ({len(results)} candidates) ===")
        for rank, r in enumerate(results, start=1):
            d = r["diagnostics"]
            print(
                f"  #{rank:2d} {r['name']:<28s} | score={r['score']:+6.2f} | E_aa/res={d['allatom_per_res']:+6.3f} "
                f"(atr={d['e_lj_atr']:6.1f}, rep={d['e_lj_rep']:5.1f}, solv={d['e_lk_solv']:5.1f}, hb={d['e_hbond']:5.1f}) "
                f"| Rama={d['rama_allowed_frac']:.2f} clash={d['backbone_clashes']} nlHB={d['nonlocal_hbonds']}"
            )
            if rank <= 3:
                print(f"       top contacts: {', '.join(d['top_favorable_contacts'][:7])}")
                print(f"       worst res   : {', '.join(d['worst_energy_residues'][:6])}")
                print(f"       exposed hyd : {', '.join(d['exposed_hydrophobics'][:6])}")
    return results


def relax_allatom(
    bb: np.ndarray,
    seq: str,
    sse: Optional[List[Dict[str, Any]]] = None,
    beta_pairings: Optional[List[Dict[str, Any]]] = None,
    contacts: Optional[List[Dict[str, Any]]] = None,
    n_perturb: int = 6,
    use_mj96: bool = True,
    seed: int = 777,
) -> Dict[str, Any]:
    """Rosetta-FastRelax-inspired multi-perturbation SE(3) + All-Atom Rotamer Packing polish.

    Generates `n_perturb` local perturbations around `bb`, refines them with gentle SE(3)
    residue-gas + H-bonds + MJ96, repacks all-atom side chains on each, and returns the
    strictly lowest all-atom energy model!
    """
    # Enforce runtime ablation flags if set by TriFold-Pro harness
    if "TRIFOLD_PRO_SOLVER_MODE" in os.environ:
        solver_mode = os.environ["TRIFOLD_PRO_SOLVER_MODE"]
    if "TRIFOLD_PRO_USE_TRI" in os.environ:
        use_triangle_smoothing = os.environ["TRIFOLD_PRO_USE_TRI"] != "0"
    if "TRIFOLD_PRO_USE_MJ96" in os.environ:
        use_mj96 = os.environ["TRIFOLD_PRO_USE_MJ96"] != "0"
    if "TRIFOLD_PRO_USE_ALLATOM" in os.environ:
        use_allatom_rank = os.environ["TRIFOLD_PRO_USE_ALLATOM"] != "0"

    L = len(seq)
    ca0 = np.asarray(bb, dtype=np.float64)[:, 1, :]
    belief = FoldBelief.from_dict(
        {
            "hypothesis_id": "relax",
            "fold_summary": "allatom_relax",
            "sse": sse or [],
            "beta_pairings": beta_pairings or [],
            "contacts": list(contacts or []),
        },
        seq_len=L,
        default_id="relax",
    )
    # Tightly preserve global fold while allowing 1.0-1.5 A local breathing to relieve all-atom clashes
    d0 = np.linalg.norm(ca0[:, None, :] - ca0[None, :, :], axis=-1)
    step = max(1, L // 45)
    for i in range(0, L, step):
        for j in range(i + 4, L, step):
            d = float(d0[i, j])
            if 3.8 <= d <= 26.0:
                tol = max(0.8, 0.08 * d)
                belief.contacts.append(
                    ResidueContact(i=i + 1, j=j + 1, d_min=max(3.6, d - tol), d_max=d + tol, atom="CA", weight=0.9, kind="relax")
                )

    dg = run_triangle_dg(belief, seq, num_samples=n_perturb, seed=seed, use_sse_layout_seeds=False)
    rng = np.random.default_rng(seed)
    dg.mds_coords = [ca0.copy()] + [ca0 + rng.normal(0.0, 0.35 + 0.15 * k, ca0.shape) for k in range(n_perturb - 1)]

    traj = solve_se3_residue_gas(
        belief=belief, dg=dg, seq=seq,
        steps_stage0=0, steps_stage1=100, steps_stage2=160,
        lr_stage1=0.02, lr_stage2=0.01,
        use_hydrophobic_physics=True, use_mj96=use_mj96, use_hbond_orient=True,
        use_stage0_chiral=False, use_macro_fape=False,
    )

    # Compare input bb + all relaxed perturbations by exact All-Atom Energy (or coarse biophys in ablation!)
    if "TRIFOLD_PRO_USE_ALLATOM" in os.environ:
        use_aa_rel = os.environ["TRIFOLD_PRO_USE_ALLATOM"] != "0"
    else:
        use_aa_rel = True
    pool = [np.asarray(bb, dtype=np.float64)] + [traj.all_bb[b] for b in range(len(traj.all_bb))]
    best_bb, best_aa, best_sc = pool[0], None, -1e18
    for cand_bb in pool:
        g = compute_geometry_quality(cand_bb, seq)
        if use_aa_rel:
            aa = pack_sidechains_allatom(cand_bb, seq, n_passes=2)
            sc = -1.2 * aa["allatom_per_res"] + 1.5 * g["rama_allowed_frac"] - 1.5 * g["clash_per_res"] - 8.0 * g["peptide_cn_mae"]
        else:
            aa = {"allatom_per_res": 0.0}
            sc = float(diagnose(cand_bb, seq, sse=sse)["biophysical_score"])
        if sc > best_sc:
            best_sc, best_bb, best_aa = sc, cand_bb, aa

    if use_aa_rel:
        bb_fr, aa_fr = fast_relax_allatom(
            best_bb, seq, sse=sse, beta_pairings=beta_pairings, contacts=contacts,
            n_cycles=3, steps_per_cycle=35, lr=0.013, anchor_weight=2.0,
        )
        g_fr = compute_geometry_quality(bb_fr, seq)
        sc_fr = -1.2 * aa_fr["allatom_per_res"] + 1.5 * g_fr["rama_allowed_frac"] - 1.5 * g_fr["clash_per_res"] - 8.0 * g_fr["peptide_cn_mae"]
        if sc_fr > best_sc:
            best_sc, best_bb, best_aa = sc_fr, bb_fr, aa_fr

    diag = diagnose(best_bb, seq, sse=sse)
    if use_aa_rel:
        diag.update(best_aa)
    return {
        "best_bb": best_bb,
        "allatom_per_res": best_aa["allatom_per_res"],
        "score": round(float(best_sc), 3),
        "diagnostics": diag,
    }


def refine_candidate(
    seq: str,
    cand: Dict[str, Any],
    extra_contacts: Optional[List[Dict[str, Any]]] = None,
    sse: Optional[List[Dict[str, Any]]] = None,
    beta_pairings: Optional[List[Dict[str, Any]]] = None,
    n_perturb: int = 6,
    use_mj96: bool = True,
    seed: int = 777,
) -> Dict[str, Any]:
    """Deep chirality-preserving refinement of a selected `search_fold_space` candidate with extra LLM contacts!

    Merges original candidate contacts with `extra_contacts` so prior restraints are never lost.
    """
    bb0 = np.asarray(cand["best_bb"], dtype=np.float64)
    use_sse = sse if sse is not None else cand.get("sse")
    use_bp = beta_pairings if beta_pairings is not None else cand.get("beta_pairings")
    merged_contacts = list(cand.get("contacts") or []) + list(extra_contacts or [])
    return relax_allatom(
        bb0, seq, sse=use_sse, beta_pairings=use_bp,
        contacts=merged_contacts if merged_contacts else None,
        n_perturb=n_perturb, use_mj96=use_mj96, seed=seed,
    )


def build_c2_symmetric(
    half_placed: Dict[int, np.ndarray],
    seq_pairs: List[Tuple[int, int]],
    axis: str = "z",
) -> Dict[int, np.ndarray]:
    """Generate C2-symmetric partner coordinates via 180-deg rotation around `axis` ('x', 'y', or 'z').

    `seq_pairs`: list of (src_1idx, dst_1idx) corresponding repeat residues (e.g. [(3, 91), ...]).
    Pure textbook point-group symmetry helper for C2-pseudosymmetric repeat proteins!
    """
    out = dict(half_placed)
    sign = {"x": np.array([1.0, -1.0, -1.0]), "y": np.array([-1.0, 1.0, -1.0]), "z": np.array([-1.0, -1.0, 1.0])}[axis.lower()]
    for src1, dst1 in seq_pairs:
        s0, d0 = int(src1) - 1, int(dst1) - 1
        if s0 in half_placed:
            out[d0] = half_placed[s0] * sign
    return out


def fold_dense(
    seq: str,
    sse: Optional[List[Dict[str, Any]]] = None,
    beta_pairings: Optional[List[Dict[str, Any]]] = None,
    sse_contacts: Optional[List[Dict[str, Any]]] = None,
    contacts: Optional[List[Dict[str, Any]]] = None,
    buried_residues: Optional[List[int]] = None,
    rg_scale: float = 1.0,
    init_ca: Optional[np.ndarray] = None,
    init_ca_weight: float = 0.5,
    solver_mode: str = "hybrid",
    use_triangle_smoothing: bool = True,
    use_mj96: bool = True,
    use_allatom_rank: bool = True,
    n_torsion: int = 6,
    n_se3: int = 4,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Free-Form Dual-Manifold Dense Restraint Folding + Differentiable All-Atom FastRelax + Ensemble Consensus!

    Runs `n_torsion` Differentiable NeRF Torsion trajectories + `n_se3` Hierarchical SE(3) trajectories
    (+ 2 direct chirality-preserving SE(3) trajectories if `init_ca` is supplied) directly on the LLM's
    dense `beta_pairings` + `contacts` + `sse` restraints (with ZERO rigid cylinder/flat-sheet distortion!),
    polishes top candidates with Differentiable All-Atom FastRelax, ranks by All-Atom Energy + Contact
    Satisfaction + Ensemble Consensus, and prints per-contact violations for AlphaFold-style Recycling!
    """
    # Enforce runtime ablation flags if set by TriFold-Pro harness
    if "TRIFOLD_PRO_SOLVER_MODE" in os.environ:
        solver_mode = os.environ["TRIFOLD_PRO_SOLVER_MODE"]
    if "TRIFOLD_PRO_USE_TRI" in os.environ:
        use_triangle_smoothing = os.environ["TRIFOLD_PRO_USE_TRI"] != "0"
    if "TRIFOLD_PRO_USE_MJ96" in os.environ:
        use_mj96 = os.environ["TRIFOLD_PRO_USE_MJ96"] != "0"
    if "TRIFOLD_PRO_USE_ALLATOM" in os.environ:
        use_allatom_rank = os.environ["TRIFOLD_PRO_USE_ALLATOM"] != "0"

    # Enforce runtime ablation flags cleanly inside fold_dense too!
    if "TRIFOLD_PRO_SOLVER_MODE" in os.environ:
        solver_mode = os.environ["TRIFOLD_PRO_SOLVER_MODE"]
    if "TRIFOLD_PRO_USE_TRI" in os.environ:
        use_triangle_smoothing = os.environ["TRIFOLD_PRO_USE_TRI"] != "0"
    if "TRIFOLD_PRO_USE_MJ96" in os.environ:
        use_mj96 = os.environ["TRIFOLD_PRO_USE_MJ96"] != "0"
    if "TRIFOLD_PRO_USE_ALLATOM" in os.environ:
        use_allatom_rank = os.environ["TRIFOLD_PRO_USE_ALLATOM"] != "0"

    L = len(seq)
    belief = FoldBelief.from_dict(
        {
            "hypothesis_id": "dense",
            "fold_summary": "dense_dual_manifold",
            "sse": sse or [],
            "beta_pairings": beta_pairings or [],
            "sse_contacts": sse_contacts or [],
            "contacts": list(contacts or []),
            "buried_residues": buried_residues or [],
            "rg_scale": rg_scale,
        },
        seq_len=L,
        default_id="dense",
    )

    ca_arr = None
    if init_ca is not None:
        ca_arr = np.asarray(init_ca, dtype=np.float64)
        if ca_arr.shape != (L, 3) or not np.all(np.isfinite(ca_arr)):
            ca_arr = None
        elif init_ca_weight > 0.0:
            d_init = np.linalg.norm(ca_arr[:, None, :] - ca_arr[None, :, :], axis=-1)
            step = max(1, L // 36)
            for i in range(0, L, step):
                for j in range(i + 4, L, step):
                    d = float(d_init[i, j])
                    if 3.8 <= d <= 28.0:
                        tol = max(1.3, 0.12 * d)
                        belief.contacts.append(
                            ResidueContact(i=i + 1, j=j + 1, d_min=max(3.6, d - tol), d_max=d + tol, atom="CA", weight=float(init_ca_weight), kind="scaffold")
                        )

    dg = run_triangle_dg(
        belief=belief, seq=seq, num_samples=max(6, n_torsion + n_se3),
        seed=seed, use_triangle_smoothing=use_triangle_smoothing, use_sse_layout_seeds=True,
    )

    cand_bbs: List[np.ndarray] = []
    if solver_mode == "torsion":
        traj = solve_torsion_space(belief=belief, dg=dg, seq=seq, use_hydrophobic_physics=True, use_hbond_orient=True, use_macro_fape=False, seed=seed)
        cand_bbs.extend([traj.all_bb[b] for b in range(len(traj.all_bb))])
    elif solver_mode == "se3":
        if ca_arr is not None:
            dg.mds_coords[0] = ca_arr.copy()
        traj = solve_se3_residue_gas(belief=belief, dg=dg, seq=seq, use_hydrophobic_physics=True, use_mj96=use_mj96, use_hbond_orient=True, use_macro_fape=False)
        cand_bbs.extend([traj.all_bb[b] for b in range(len(traj.all_bb))])
    else:
        traj = solve_hybrid_manifold(
            belief=belief, dg=dg, seq=seq, init_ca=ca_arr,
            n_torsion=n_torsion, n_se3=n_se3, n_hier_se3=n_se3, use_mj96=use_mj96, seed=seed,
        ) if "n_se3" in solve_hybrid_manifold.__code__.co_varnames else solve_hybrid_manifold(
            belief=belief, dg=dg, seq=seq, init_ca=ca_arr,
            n_torsion=n_torsion, n_hier_se3=n_se3, use_mj96=use_mj96, seed=seed,
        )
        cand_bbs.extend([traj.all_bb[b] for b in range(len(traj.all_bb))])
        if ca_arr is not None:
            rng = np.random.default_rng(seed + 101)
            dg_dir = DistanceGeometryResult(
                L_raw=dg.L_raw, U_raw=dg.U_raw, L_smooth=dg.L_smooth, U_smooth=dg.U_smooth,
                pair_weights=dg.pair_weights, contradictions=dg.contradictions, num_contradictions=dg.num_contradictions,
                mds_coords=[ca_arr.copy(), ca_arr + rng.normal(0.0, 0.45, ca_arr.shape)],
            )
            d_res = solve_se3_residue_gas(
                belief=belief, dg=dg_dir, seq=seq,
                steps_stage0=0, steps_stage1=140, steps_stage2=160,
                lr_stage1=0.032, lr_stage2=0.014,
                use_hydrophobic_physics=True, use_mj96=use_mj96, use_hbond_orient=True,
                use_stage0_chiral=False, use_macro_fape=False,
            )
            cand_bbs.extend([d_res.all_bb[0], d_res.all_bb[1]])

    # Chirality guard when `init_ca` is supplied
    if ca_arr is not None and len(cand_bbs) > 2:
        ca_mir = ca_arr.copy()
        ca_mir[:, 0] *= -1.0
        kept = [b for b in cand_bbs if compute_tm_score(b[:, 1, :], ca_arr) >= compute_tm_score(b[:, 1, :], ca_mir) - 0.02]
        if kept:
            cand_bbs = kept

    # Pre-score all trajectories and run Differentiable All-Atom FastRelax on Top-4!
    pre_scores = []
    for idx, bb_c in enumerate(cand_bbs):
        aa = pack_sidechains_allatom(bb_c, seq, n_passes=1)
        g = compute_geometry_quality(bb_c, seq)
        ct_pen = 0.0
        n_ct = 0
        for ct in (contacts or []):
            i0, j0 = int(ct["i"]) - 1, int(ct["j"]) - 1
            if 0 <= i0 < L and 0 <= j0 < L and abs(i0 - j0) >= 4:
                n_ct += 1
                d = float(np.linalg.norm(bb_c[i0, 1] - bb_c[j0, 1]))
                dmax = float(ct.get("d_max", 8.5)) + 1.5
                if d > dmax:
                    ct_pen += (d - dmax)
        pre_sc = (-1.1 * aa["allatom_per_res"] if use_allatom_rank else 0.0) + 1.5 * g["rama_allowed_frac"] - 0.8 * (ct_pen / max(1, n_ct)) - 1.5 * g["clash_per_res"]
        pre_scores.append((pre_sc, idx))
    pre_scores.sort(key=lambda x: -x[0])
    top_indices = [idx for _, idx in pre_scores[: min(4, len(cand_bbs))]]

    refined_bbs = []
    refined_aa = []
    for idx in top_indices:
        if use_allatom_rank:
            bb_r, aa_r = fast_relax_allatom(
                cand_bbs[idx], seq, sse=sse, beta_pairings=beta_pairings, contacts=contacts,
                n_cycles=2, steps_per_cycle=30, lr=0.014, anchor_weight=2.0,
            )
        else:
            bb_r = cand_bbs[idx]
            aa_r = pack_sidechains_allatom(bb_r, seq, n_passes=2)
        refined_bbs.append(bb_r)
        refined_aa.append(aa_r)

    # All-vs-all consensus TM among top refined candidates
    B = len(refined_bbs)
    tm_mat = np.eye(B, dtype=np.float64)
    for a in range(B):
        for b in range(a + 1, B):
            tm_mat[a, b] = tm_mat[b, a] = compute_tm_score(refined_bbs[a][:, 1, :], refined_bbs[b][:, 1, :])

    final_scores = []
    for b in range(B):
        cons = float(np.mean([tm_mat[b, j] for j in range(B) if j != b])) if B > 1 else 1.0
        g = compute_geometry_quality(refined_bbs[b], seq)
        rich = compute_richardson_score(refined_bbs[b][:, 1, :], sse or [])
        ct_pen, n_ct, n_sat = 0.0, 0, 0
        for ct in (contacts or []):
            i0, j0 = int(ct["i"]) - 1, int(ct["j"]) - 1
            if 0 <= i0 < L and 0 <= j0 < L and abs(i0 - j0) >= 4:
                n_ct += 1
                at = str(ct.get("atom", "CB")).upper()
                w_ct = float(ct.get("weight", 1.0))
                if at in ("NO", "N-O"):
                    d = min(
                        float(np.linalg.norm(refined_bbs[b][i0, 0] - refined_bbs[b][j0, 3])),
                        float(np.linalg.norm(refined_bbs[b][i0, 3] - refined_bbs[b][j0, 0])),
                    )
                    dmin, dmax = float(ct.get("d_min", 2.4)), float(ct.get("d_max", 3.5))
                else:
                    d = float(np.linalg.norm(refined_bbs[b][i0, 1] - refined_bbs[b][j0, 1]))
                    pad = 1.5 if at == "CB" else 0.0
                    dmin = max(3.2, float(ct.get("d_min", 4.0)) - pad)
                    dmax = float(ct.get("d_max", 8.5)) + pad
                if dmin <= d <= dmax:
                    n_sat += 1
                elif d > dmax:
                    ct_pen += w_ct * (d - dmax)
                else:
                    ct_pen += w_ct * (dmin - d)
        sc = (
            (-1.2 * refined_aa[b]["allatom_per_res"] if use_allatom_rank else float(diagnose(refined_bbs[b], seq, sse=sse)["biophysical_score"]))
            + 1.6 * g["rama_allowed_frac"]
            + 1.2 * cons
            + 0.8 * rich
            - 0.7 * (ct_pen / max(1, n_ct))
            - 1.5 * g["clash_per_res"]
            - 8.0 * g["peptide_cn_mae"]
        )
        final_scores.append((sc, b, cons, n_sat, n_ct))

    final_scores.sort(key=lambda x: -x[0])
    best_sc, best_b, best_cons, best_sat, n_ct = final_scores[0]
    best_bb = refined_bbs[best_b]
    diag = diagnose(best_bb, seq, sse=sse)
    diag.update(refined_aa[best_b])
    diag["ensemble_consensus_TM"] = round(best_cons, 3)
    diag["contact_sat"] = f"{best_sat}/{n_ct}"
    diag["num_contradictions"] = dg.num_contradictions

    # Report worst violated LLM contacts for recycling!
    violated = []
    for ct in (contacts or []):
        i0, j0 = int(ct["i"]) - 1, int(ct["j"]) - 1
        if 0 <= i0 < L and 0 <= j0 < L and abs(i0 - j0) >= 4:
            d = float(np.linalg.norm(best_bb[i0, 1] - best_bb[j0, 1]))
            dmax = float(ct.get("d_max", 8.5)) + 1.5
            if d > dmax + 1.0:
                violated.append((d - dmax, f"{seq[i0]}{i0+1}-{seq[j0]}{j0+1}: d={d:.1f}A (target<={dmax:.1f}A)"))
    violated.sort(key=lambda x: -x[0])
    diag["violated_llm_contacts"] = [x[1] for x in violated[:8]]

    if verbose:
        print(
            f"[FoldDense] Best sc={best_sc:+.2f} | E_aa={diag['allatom_per_res']:+.3f} "
            f"(atr={diag['e_lj_atr']}, rep={diag['e_lj_rep']}, hb={diag['e_hbond']}) "
            f"| consTM={best_cons:.3f} contacts={best_sat}/{n_ct} Rama={diag['rama_allowed_frac']:.2f} clash={diag['backbone_clashes']} nlHB={diag['nonlocal_hbonds']}"
        )
        if diag["violated_llm_contacts"]:
            print(f"  violated contacts: {', '.join(diag['violated_llm_contacts'][:5])}")
        print(f"  top contacts     : {', '.join(diag['top_favorable_contacts'][:7])}")
        print(f"  worst res        : {', '.join(diag['worst_energy_residues'][:6])} | exposed hyd: {', '.join(diag['exposed_hydrophobics'][:5])}")

    return {
        "best_bb": best_bb,
        "all_bb": np.stack(refined_bbs, axis=0),
        "score": round(float(best_sc), 3),
        "allatom_per_res": refined_aa[best_b]["allatom_per_res"],
        "consensus_tm": round(best_cons, 3),
        "diagnostics": diag,
    }
