"""Classical Combinatorial Fold-Space Enumeration & Two-Stage All-Atom Search (Zero Neural Networks).

Given a sequence `seq` and a predicted secondary-structure segmentation `sse`, systematically
enumerates loop-feasible, non-crossing, right-handed chiral protein topologies using textbook
structural-biology principles:
  - Richardson (1976, 1981) right-handed beta-alpha-beta crossover chirality & sheet connectivity,
  - Chothia (1973) right-handed twisted beta-sheets (+18 deg/strand),
  - Murzin, Lesk & Chothia (1994) tilted right-handed beta-barrels,
  - Crick (1953) / Grigoryan-DeGrado (2011) left- and right-handed alpha-helix bundles,
  - Two-stage hierarchical pruning: fast loop-stretch + chirality + MJ96/all-atom screening
    (50-100 topologies in ~2s) -> chirality-preserving SE(3) + gentle Differentiable All-Atom
    FastRelax on the Top-K diverse topologies!

100% Classical Physics & Combinatorics — ZERO pretrained neural networks, ZERO external databases.
"""
from __future__ import annotations

import itertools
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from llmfold.eval.metrics import compute_geometry_quality, compute_tm_score
from llmfold.trifold.allatom_pack import ca_to_initial_backbone, fast_relax_allatom, pack_sidechains_allatom
from llmfold.trifold.beta_geometry import (
    assemble_chain_ca,
    build_beta_barrel,
    build_helix_bundle,
    build_twisted_sheet,
    place_helix_on_sheet,
)
from llmfold.trifold.mj_physics import sequence_mj_matrix
from llmfold.trifold.schema import FoldBelief, ResidueContact
from llmfold.trifold.se3_solver import solve_se3_residue_gas
from llmfold.trifold.triangle_dg import run_triangle_dg
from llmfold.trifold.trifold_kit import diagnose


def compute_loop_stretch(ca: np.ndarray, sse: List[Dict[str, Any]]) -> Tuple[float, float]:
    """Compute (max_loop_stretch, mean_loop_stretch) across all sequential SSE connections.

    A stretch <= 1.0 means the loop comfortably spans the Euclidean gap at <= 3.45 A/residue;
    stretch > 1.25 is physically impossible without breaking peptide bonds.
    """
    s_sorted = sorted(sse, key=lambda x: int(x["start"]))
    stretches: List[float] = []
    for a, b in zip(s_sorted, s_sorted[1:]):
        g = int(b["start"]) - int(a["end"])
        if g <= 0:
            continue
        p1 = ca[max(0, int(a["end"]) - 1)]
        p2 = ca[min(len(ca) - 1, int(b["start"]) - 1)]
        d = float(np.linalg.norm(p2 - p1))
        stretches.append(d / (3.45 * g))
    if not stretches:
        return 0.0, 0.0
    return float(max(stretches)), float(np.mean(stretches))


def compute_richardson_score(
    ca: np.ndarray,
    sse: List[Dict[str, Any]],
) -> float:
    """Universal Richardson (1976) right-handed beta-alpha-beta / beta-loop-beta crossover score.

    Checks every sequential pair of parallel beta-strands separated by an intervening helix/loop
    using the exact vector triple product chi = sign((u_strand x v_mid_to_crossover) . v_1_to_2).
    >97% of natural proteins satisfy chi > 0 (right-handed crossover).
    """
    s_sorted = sorted(sse, key=lambda x: int(x["start"]))
    strands = [s for s in s_sorted if str(s.get("type", "")).upper().startswith("E")]
    if len(strands) < 2:
        return 0.0

    score = 0.0
    for idx in range(len(strands) - 1):
        s1, s2 = strands[idx], strands[idx + 1]
        a1, b1 = int(s1["start"]) - 1, int(s1["end"]) - 1
        a2, b2 = int(s2["start"]) - 1, int(s2["end"]) - 1
        if b1 - a1 < 2 or b2 - a2 < 2:
            continue
        u1 = ca[b1] - ca[a1]
        u2 = ca[b2] - ca[a2]
        n1, n2 = np.linalg.norm(u1), np.linalg.norm(u2)
        if n1 < 1e-3 or n2 < 1e-3:
            continue
        u1 /= n1
        u2 /= n2
        # Only applies to parallel strand crossovers (dot > +0.3)
        if float(np.dot(u1, u2)) < 0.3:
            continue
        # Intervening residues between s1 and s2
        if a2 - b1 < 5:
            continue
        c1 = ca[a1 : b1 + 1].mean(axis=0)
        c2 = ca[a2 : b2 + 1].mean(axis=0)
        c_mid = ca[b1 + 1 : a2].mean(axis=0)
        u_avg = u1 + u2
        u_avg /= max(1e-6, np.linalg.norm(u_avg))
        v_12 = c2 - c1
        v_h = c_mid - 0.5 * (c1 + c2)
        if np.linalg.norm(v_h) < 2.0 or np.linalg.norm(v_12) < 2.5:
            continue
        triple = float(np.dot(np.cross(u_avg, v_h), v_12))
        norm_t = float(np.linalg.norm(v_h) * np.linalg.norm(v_12))
        chi = triple / max(1e-6, norm_t)
        if chi > 0.15:
            score += 0.85   # Right-handed crossover (universal Richardson rule!)
        elif chi < -0.15:
            score -= 1.60   # Rare left-handed crossover penalty!
    return float(score)


def _quick_ca_mj_score(ca: np.ndarray, mj_mat: np.ndarray) -> float:
    """Ultra-fast (<0.5ms) Miyazawa-Jernigan contact + steric clash pre-screen on CA coordinates."""
    L = len(ca)
    diff = ca[:, None, :] - ca[None, :, :]
    d = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-8)
    sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
    tri = np.triu(sep >= 5, k=5)
    # Soft contact window 4.5..8.5 A
    w_c = np.where(tri & (d < 9.0), 1.0 / (1.0 + np.exp((d - 7.5) / 0.7)), 0.0)
    e_mj = float(np.sum(w_c * mj_mat)) / L
    # Heavy CA clash penalty (< 3.6 A for |i-j| >= 3)
    clashes = float(np.sum((sep >= 3) & (d < 3.6))) * 0.5
    return -e_mj - 0.4 * clashes


def _generate_alpha_candidates(
    seq: str, helices: List[Dict[str, Any]], sse: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Enumerate left/right-handed helix bundles, cyclic permutations, radii, and axial staggers."""
    L = len(seq)
    M = len(helices)
    cands: List[Dict[str, Any]] = []

    # Generate distinct cyclic orderings around bundle axis (fixing H1 at index 0)
    orders: List[Tuple[int, ...]] = [tuple(range(M))]
    if M == 4:
        # Standard up-down-up-down (0,1,2,3) plus overhand/Greek-key bundles (0,1,3,2) & (0,2,1,3)
        orders.extend([(0, 1, 3, 2), (0, 2, 1, 3)])
    elif M == 5:
        orders.extend([(0, 1, 2, 4, 3), (0, 1, 3, 2, 4)])

    # Default radii scaled gently by number of helices (include tight coiled-coil core radius!)
    base_r = 4.5 if M == 2 else (5.2 if M == 3 else (5.8 if M == 4 else 6.6))
    radii = [base_r - 0.5, base_r + 0.4]
    gaps = [int(helices[i + 1]["start"]) - int(helices[i]["end"]) for i in range(M - 1)]
    short_loops = (M in (3, 4)) and (max(gaps) <= 8 if gaps else False)

    for ord_idx, order in enumerate(orders):
        dir_modes = [
            [1 if i % 2 == 0 else -1 for i in range(M)],
        ]
        if M == 3 and max(gaps) >= 6:
            dir_modes.append([1, 1, -1])
            dir_modes.append([1, -1, -1])

        for d_idx, dirs in enumerate(dir_modes):
            for hand in ("left", "right"):
                # Mild Richardson (1981) tie-breaking prior for short-loop left-handed bundles (does not override right-handed core packing!)
                hand_prior = 0.12 if (short_loops and ord_idx == 0 and d_idx == 0 and hand == "left") else 0.0
                for rad in radii:
                    for phase in (0.0, 35.0, -35.0):
                        h_list = []
                        for slot, h_i in enumerate(order):
                            h = helices[h_i]
                            h_list.append(
                                {
                                    "start": int(h["start"]),
                                    "end": int(h["end"]),
                                    "dir": dirs[h_i],
                                    "phase_deg": phase,
                                    "radius": rad,
                                }
                            )
                        placed = build_helix_bundle(h_list, bundle_radius=rad, handedness=hand, seq=seq)
                        ca = assemble_chain_ca(L, placed)
                        max_st, _ = compute_loop_stretch(ca, sse)
                        name = f"alpha_{hand[0]}_o{ord_idx}_d{d_idx}_r{rad:.1f}_p{int(phase):+d}"
                        cands.append(
                            {
                                "name": name,
                                "topo_group": f"{hand}_o{ord_idx}_d{d_idx}",
                                "init_ca": ca,
                                "sse": sse,
                                "beta_pairings": [],
                                "max_stretch": max_st,
                                "richardson": hand_prior,
                            }
                        )
    if cands:
        min_st = min(c["max_stretch"] for c in cands)
        thresh = max(1.45, min_st + 0.35)
        cands = [c for c in cands if c["max_stretch"] <= thresh]
    return cands


def _feasible_sheet_orders(strands: List[Dict[str, Any]], max_orders: int = 36) -> List[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    """Generate combinatorially feasible (strand_order, strand_dirs) pairs filtered by loop lengths.

    Enforces ONLY universal geometric constraints:
      - Short loop (<= 5 res) between consecutive strands -> must be adjacent & antiparallel hairpin!
      - Keeps at most 2 distinct orientation assignments per strand permutation so ALL diverse
        topologies (meander, beta-grasp/ubiquitin, ferredoxin, Greek key, Rossmann, OB/SH3)
        are represented without one permutation flooding the pool!
    """
    M = len(strands)
    if M <= 1:
        return [((0,), (1,))]

    gaps = [int(strands[i + 1]["start"]) - int(strands[i]["end"]) for i in range(M - 1)]
    hairpin_pairs = {i for i, g in enumerate(gaps) if g <= 6}

    results: List[Tuple[float, Tuple[int, ...], Tuple[int, ...]]] = []
    seen = set()

    if M <= 6:
        all_perms = list(itertools.permutations(range(M)))
    else:
        base = list(range(M))
        all_perms = [tuple(base)]
        for shift in range(1, M):
            all_perms.append(tuple(base[shift:] + base[:shift]))
        if M == 7:
            all_perms.extend([(1, 0, 6, 5, 2, 3, 4), (2, 1, 0, 3, 4, 5, 6), (0, 1, 4, 3, 2, 5, 6)])

    for perm in all_perms:
        rev = perm[::-1]
        if rev in seen:
            continue
        pos = {s_i: slot for slot, s_i in enumerate(perm)}
        ok_adj = True
        for i in hairpin_pairs:
            if gaps[i] <= 5 and abs(pos[i] - pos[i + 1]) > 1:
                ok_adj = False
                break
        if not ok_adj:
            continue
        seen.add(perm)

        # Keep the best 2 valid direction patterns AND ALWAYS include all-parallel if loop-feasible!
        perm_dirs: List[Tuple[float, Tuple[int, ...]]] = []
        all_par_cand: Optional[Tuple[float, Tuple[int, ...]]] = None
        for bits in range(1 << (M - 1)):
            dirs = [1] + [1 if (bits >> k) & 1 else -1 for k in range(M - 1)]
            ok_dir = True
            for i in hairpin_pairs:
                if dirs[i] == dirs[i + 1]:
                    ok_dir = False
                    break
            if not ok_dir:
                continue
            ok_span = True
            for i, g in enumerate(gaps):
                span = abs(pos[i] - pos[i + 1])
                if g <= 9 and span > 2:
                    ok_span = False
                    break
            if not ok_span:
                continue
            n_par_adj = sum(1 for s in range(M - 1) if dirs[perm[s]] == dirs[perm[s + 1]])
            has_long_gap = any(g >= 10 for g in gaps)
            cost = sum(abs(pos[i] - pos[i + 1]) for i in range(M - 1)) + (0.15 * n_par_adj if has_long_gap else 0.55 * n_par_adj)
            if all(d == 1 for d in dirs):
                all_par_cand = (cost, tuple(dirs))
            perm_dirs.append((cost, tuple(dirs)))
        perm_dirs.sort(key=lambda x: x[0])
        chosen = list(perm_dirs[:2])
        if all_par_cand is not None and all(all_par_cand[1] != d for _, d in chosen):
            chosen.append(all_par_cand)
        for cost, d_tup in chosen:
            results.append((cost, perm, d_tup))

    results.sort(key=lambda x: x[0])
    return [(p, d) for _, p, d in results[:max_orders]]


def _generate_alpha_beta_candidates(
    seq: str,
    strands: List[Dict[str, Any]],
    helices: List[Dict[str, Any]],
    sse: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Enumerate loop-feasible twisted beta-sheet + helix-on-sheet topologies (alpha+beta & alpha/beta)."""
    L = len(seq)
    sheet_topos = _feasible_sheet_orders(strands, max_orders=32)
    cands: List[Dict[str, Any]] = []
    s_all = sorted(sse, key=lambda x: int(x["start"]))

    # Detect if mostly parallel (alpha/beta sandwich like Rossmann/TIM: helices on BOTH faces if >=2 helices!)
    for t_idx, (perm, dirs) in enumerate(sheet_topos):
        st_ordered = [
            {
                "id": str(strands[s_i].get("id", f"E{s_i+1}")),
                "start": int(strands[s_i]["start"]),
                "end": int(strands[s_i]["end"]),
                "dir": int(dirs[s_i]),
            }
            for s_i in perm
        ]
        # Face modes: all helices on +z, all on -z, or alternating +z/-z (alpha/beta/alpha sandwich)
        face_modes: List[List[float]] = [[+9.8] * len(helices), [-9.8] * len(helices)]
        if len(helices) >= 2:
            face_modes.append([+9.8 if k % 2 == 0 else -9.8 for k in range(len(helices))])
            face_modes.append([-9.8 if k % 2 == 0 else +9.8 for k in range(len(helices))])

        for f_idx, z_list in enumerate(face_modes):
            core_face = "+z" if z_list[0] > 0 else "-z"
            sheet_placed, bp = build_twisted_sheet(
                st_ordered, twist_per_strand_deg=18.0, seq=seq, core_face=core_face
            )
            for ang in (-30.0, -12.0, +10.0, +28.0):
                placed = dict(sheet_placed)
                # Place each helix intelligently between its flanking SSEs!
                for h_k, h in enumerate(helices):
                    hs, he = int(h["start"]), int(h["end"])
                    oz = z_list[h_k]
                    # Find flanking placed residues before hs and after he to compute optimal lateral/axial center & direction!
                    prev_pts = [sheet_placed[r] for r in range(hs - 2, -1, -1) if r in sheet_placed]
                    next_pts = [sheet_placed[r] for r in range(he, L) if r in sheet_placed]
                    p_prev = prev_pts[0] if prev_pts else None
                    p_next = next_pts[0] if next_pts else None

                    # Lateral x offset across sheet & axial y offset
                    if p_prev is not None and p_next is not None:
                        mid_xy = 0.5 * (p_prev + p_next)
                        lat_x = float(np.clip(mid_xy[0], -10.0, 10.0))
                        ax_y = float(np.clip(mid_xy[1], -8.0, 8.0))
                        # Pick helix direction (+1 or -1) that minimizes loop distances!
                        h_dir = +1 if (p_next[1] - p_prev[1]) >= 0 else -1
                    elif p_prev is not None:
                        lat_x = float(np.clip(p_prev[0], -10.0, 10.0))
                        ax_y = 0.0
                        h_dir = +1 if p_prev[1] <= 0 else -1
                    elif p_next is not None:
                        lat_x = float(np.clip(p_next[0], -10.0, 10.0))
                        ax_y = 0.0
                        h_dir = +1 if p_next[1] >= 0 else -1
                    else:
                        lat_x = (h_k - 0.5 * (len(helices) - 1)) * 7.5
                        ax_y = 0.0
                        h_dir = +1 if h_k % 2 == 0 else -1

                    # Prevent multi-helix overlap on the same face
                    if len(helices) >= 2:
                        same_face = [idx for idx, zv in enumerate(z_list) if zv * oz > 0]
                        if len(same_face) >= 2:
                            rank_f = same_face.index(h_k)
                            spread = (rank_f - 0.5 * (len(same_face) - 1)) * 8.5
                            lat_x = 0.45 * lat_x + 0.55 * spread

                    h_p = place_helix_on_sheet(
                        hs, he, offset_z=oz, crossing_angle_deg=ang,
                        axial_shift=ax_y, lateral_shift=lat_x, direction=h_dir, seq=seq,
                    )
                    placed.update(h_p)

                ca = assemble_chain_ca(L, placed)
                max_st, _ = compute_loop_stretch(ca, s_all)
                if max_st <= 1.40:
                    rich = compute_richardson_score(ca, s_all)
                    ord_str = "".join(str(i + 1) for i in perm)
                    dir_str = "".join("+" if dirs[i] > 0 else "-" for i in perm)
                    name = f"ab_o{ord_str}({dir_str})_f{f_idx}_a{int(ang):+d}"
                    cands.append(
                        {
                            "name": name,
                            "topo_group": f"o{ord_str}_{dir_str}_f{f_idx}",
                            "init_ca": ca,
                            "sse": s_all,
                            "beta_pairings": bp,
                            "max_stretch": max_st,
                            "richardson": rich,
                        }
                    )
    return cands


def _generate_beta_candidates(
    seq: str, strands: List[Dict[str, Any]], sse: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Enumerate tilted beta-barrels, 2-sheet beta-sandwiches, and curved twisted beta-sheets."""
    L = len(seq)
    M = len(strands)
    sheet_topos = _feasible_sheet_orders(strands, max_orders=28)
    cands: List[Dict[str, Any]] = []

    for perm, dirs in sheet_topos:
        st_ordered = [
            {
                "id": str(strands[s_i].get("id", f"E{s_i+1}")),
                "start": int(strands[s_i]["start"]),
                "end": int(strands[s_i]["end"]),
                "dir": int(dirs[s_i]),
            }
            for s_i in perm
        ]
        ord_str = "".join(str(i + 1) for i in perm)

        # 1. Tilted Murzin-Lesk-Chothia beta-barrel (M >= 5): MUST test BOTH circular chiralities!
        if 5 <= M <= 10:
            for rev_tag, s_circ in (("cw", st_ordered), ("ccw", list(reversed(st_ordered)))):
                for shear in (float(M + 1), float(M + 3)):
                    placed, bp = build_beta_barrel(s_circ, shear=shear, seq=seq)
                    ca = assemble_chain_ca(L, placed)
                    max_st, _ = compute_loop_stretch(ca, sse)
                    if max_st <= 1.40:
                        cands.append(
                            {
                                "name": f"barrel_{rev_tag}_o{ord_str}_S{int(shear)}",
                                "topo_group": f"barrel_{rev_tag}_o{ord_str}",
                                "init_ca": ca,
                                "sse": sse,
                                "beta_pairings": bp,
                                "max_stretch": max_st,
                                "richardson": 0.4,  # Closed H-bonded barrel gets compactness bonus over open flat sheet
                            }
                        )

        # 1b. Orthogonal 2-sheet 5-strand beta-barrel (Chothia-Janin orthogonal packing: e.g. SH3/OB)
        if M == 5:
            # Split into two 3-strand sheets sharing middle strand [2] at ~60 deg orthogonal packing
            for rev_tag, s_ord in (("cw", st_ordered), ("ccw", list(reversed(st_ordered)))):
                sh_a = s_ord[:3]
                sh_b = s_ord[3:]
                pa, bpa = build_twisted_sheet(sh_a, twist_per_strand_deg=20.0, origin=(0, 0, -4.5), normal_axis=(0, 0, 1), seq=seq, core_face="+z")
                # Second sheet rotated ~55 deg in-plane and facing opposite (-z) across 9 A core
                pb, bpb = build_twisted_sheet(sh_b, twist_per_strand_deg=20.0, origin=(0, 0, +4.5), normal_axis=(0.35, 0.25, 0.90), seq=seq, core_face="-z")
                placed = dict(pa)
                placed.update(pb)
                ca = assemble_chain_ca(L, placed)
                max_st, _ = compute_loop_stretch(ca, sse)
                if max_st <= 1.40:
                    cands.append(
                        {
                            "name": f"ortho5_{rev_tag}_o{ord_str}",
                            "topo_group": f"ortho5_{rev_tag}_o{ord_str}",
                            "init_ca": ca,
                            "sse": sse,
                            "beta_pairings": bpa + bpb,
                            "max_stretch": max_st,
                            "richardson": 0.35,
                        }
                    )

        # 2. Curved twisted beta-sheet (C-shaped barrel/saddle)
        for cr in (11.0, 0.0):
            placed, bp = build_twisted_sheet(st_ordered, twist_per_strand_deg=18.0, curve_radius=cr, seq=seq, core_face="+z")
            ca = assemble_chain_ca(L, placed)
            max_st, _ = compute_loop_stretch(ca, sse)
            if max_st <= 1.30:
                cands.append(
                    {
                        "name": f"sheet_o{ord_str}_cr{int(cr)}",
                        "topo_group": f"sheet_o{ord_str}",
                        "init_ca": ca,
                        "sse": sse,
                        "beta_pairings": bp,
                        "max_stretch": max_st,
                        "richardson": 0.0,
                    }
                )

        # 3. 2-sheet beta-sandwich (M >= 6, e.g., Ig/FnIII/Greek-key sandwich)
        if M >= 6:
            split = M // 2
            sh1, sh2 = st_ordered[:split], st_ordered[split:]
            p1, bp1 = build_twisted_sheet(sh1, twist_per_strand_deg=16.0, origin=(0, 0, -4.8), seq=seq, core_face="+z")
            p2, bp2 = build_twisted_sheet(sh2, twist_per_strand_deg=16.0, origin=(0, 0, +4.8), seq=seq, core_face="-z")
            placed = dict(p1)
            placed.update(p2)
            ca = assemble_chain_ca(L, placed)
            max_st, _ = compute_loop_stretch(ca, sse)
            if max_st <= 1.32:
                cands.append(
                    {
                        "name": f"sandw_o{ord_str}",
                        "topo_group": f"sandw_o{ord_str}",
                        "init_ca": ca,
                        "sse": sse,
                        "beta_pairings": bp1 + bp2,
                        "max_stretch": max_st,
                        "richardson": 0.0,
                    }
                )
    return cands


def search_fold_space(
    seq: str,
    sse: List[Dict[str, Any]],
    contacts: Optional[List[Dict[str, Any]]] = None,
    preferred_architecture: Optional[str] = None,  # None | "bundle" | "barrel" | "sandwich" | "sheet" | "alpha_beta"
    top_k: int = 10,
    use_allatom_rank: bool = True,
    use_mj96: bool = True,
    seed: int = 42,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Automatically enumerate loop-feasible chiral topologies from `sse`, screen 50-100 scaffolds,
    and relax + all-atom-pack the Top-K diverse topologies!

    Returns sorted leaderboard (best-first) with full all-atom + Bayesian Inverse-Folding diagnostics.
    """
    # Hard-enforce ablation environment overrides when running controlled ablations!
    if os.environ.get("TRIFOLD_PRO_USE_PARAM", "1") == "0":
        raise RuntimeError("search_fold_space is disabled in the noparam ablation.")
    if "TRIFOLD_PRO_USE_ALLATOM" in os.environ:
        use_allatom_rank = os.environ["TRIFOLD_PRO_USE_ALLATOM"] != "0"
    if "TRIFOLD_PRO_USE_MJ96" in os.environ:
        use_mj96 = os.environ["TRIFOLD_PRO_USE_MJ96"] != "0"
    use_tri = os.environ.get("TRIFOLD_PRO_USE_TRI", "1") != "0"

    if top_k <= 0:
        return []

    L = len(seq)
    # Clamp SSE endpoints strictly to [1, L] to prevent out-of-range indexing
    s_clean = []
    for s in sse:
        st = max(1, min(L, int(s.get("start", 1))))
        en = max(1, min(L, int(s.get("end", 1))))
        if en - st >= 2:
            s_clean.append({**s, "start": st, "end": en})
    s_clean.sort(key=lambda x: x["start"])
    helices = [s for s in s_clean if str(s.get("type", "")).upper().startswith("H")]
    strands = [s for s in s_clean if str(s.get("type", "")).upper().startswith("E")]

    # Generate candidates purely from general structural-biology combinatorics
    raw_cands: List[Dict[str, Any]] = []
    if len(helices) >= 2 and len(strands) == 0:
        raw_cands = _generate_alpha_candidates(seq, helices, s_clean)
    elif len(strands) >= 2 and len(helices) >= 1:
        raw_cands = _generate_alpha_beta_candidates(seq, strands, helices, s_clean)
    elif len(strands) >= 3 and len(helices) == 0:
        raw_cands = _generate_beta_candidates(seq, strands, s_clean)
    else:
        # Mixed small fallback
        if len(helices) >= 2:
            raw_cands.extend(_generate_alpha_candidates(seq, helices, s_clean))
        if len(strands) >= 2:
            raw_cands.extend(_generate_beta_candidates(seq, strands, s_clean))

    if not raw_cands:
        if verbose:
            print("Warning: no loop-feasible parametric topologies generated for given SSE list.")
        return []

    if preferred_architecture:
        pref = preferred_architecture.lower().strip()
        filtered = [
            c for c in raw_cands
            if pref in c["name"].lower()
            or (pref == "bundle" and c["name"].startswith("alpha_"))
            or (pref == "sandwich" and c["name"].startswith("sandw_"))
            or (pref in ("alpha_beta", "alpha+beta", "alpha/beta") and c["name"].startswith("ab_"))
        ]
        if filtered:
            raw_cands = filtered

    # Stage 1: Ultra-fast analytical pre-screen (loop stretch + Richardson chirality + optional MJ96 + LLM contacts!)
    mj_mat = sequence_mj_matrix(seq) if use_mj96 else None
    for c in raw_cands:
        ca = c["init_ca"]
        mj_sc = _quick_ca_mj_score(ca, mj_mat) if mj_mat is not None else 0.0
        c_pen = 0.0
        n_ct = 0
        for ct in (contacts or []):
            i0, j0 = int(ct["i"]) - 1, int(ct["j"]) - 1
            if 0 <= i0 < L and 0 <= j0 < L and abs(i0 - j0) >= 4:
                n_ct += 1
                d = float(np.linalg.norm(ca[i0] - ca[j0]))
                dmin, dmax = float(ct.get("d_min", 4.0)), float(ct.get("d_max", 8.5))
                w_ct = float(ct.get("weight", 1.0))
                if d > dmax:
                    c_pen += w_ct * (d - dmax)
                elif d < dmin:
                    c_pen += w_ct * (dmin - d)
        c_pen_mean = (c_pen / max(1, n_ct)) if n_ct > 0 else 0.0
        st_pen = 3.5 * max(0.0, c["max_stretch"] - 1.0)
        c["stage1_score"] = mj_sc + 1.2 * c["richardson"] - st_pen - 1.4 * c_pen_mean

    raw_cands.sort(key=lambda x: -x["stage1_score"])

    # Pick Top-K ensuring topological diversity (at most 2 per `topo_group` so competing handednesses/orders are tested!)
    selected: List[Dict[str, Any]] = []
    group_counts: Dict[str, int] = {}
    for c in raw_cands:
        g = c["topo_group"]
        if group_counts.get(g, 0) >= 2:
            continue
        selected.append(c)
        group_counts[g] = group_counts.get(g, 0) + 1
        if len(selected) >= top_k:
            break

    if verbose:
        print(f"[FoldSearch] Generated {len(raw_cands)} loop-feasible chiral topologies -> relaxing Top-{len(selected)} diverse candidates...")

    # Stage 2: Chirality-preserving SE(3) + Gentle Differentiable All-Atom FastRelax on Top-K!
    results: List[Dict[str, Any]] = []
    for idx, cand in enumerate(selected):
        ca_arr = cand["init_ca"]
        belief = FoldBelief.from_dict(
            {
                "hypothesis_id": cand["name"],
                "fold_summary": cand["name"],
                "sse": cand["sse"],
                "beta_pairings": cand["beta_pairings"],
                "contacts": list(contacts or []),
            },
            seq_len=L,
            default_id=cand["name"],
        )
        # Anchor pairwise distances softly while starting strictly from chiral `ca_arr` (steps_stage0=0 -> NO mirror flip!)
        d_init = np.linalg.norm(ca_arr[:, None, :] - ca_arr[None, :, :], axis=-1)
        step = max(1, L // 32)
        for i in range(0, L, step):
            for j in range(i + 4, L, step):
                d = float(d_init[i, j])
                if 3.8 <= d <= 28.0:
                    tol = max(1.2, 0.11 * d)
                    belief.contacts.append(
                        ResidueContact(i=i + 1, j=j + 1, d_min=max(3.6, d - tol), d_max=d + tol, atom="CA", weight=0.65, kind="scaffold")
                    )

        dg = run_triangle_dg(
            belief, seq, num_samples=2, seed=seed + idx,
            use_triangle_smoothing=use_tri, use_sse_layout_seeds=False,
        )
        rng = np.random.default_rng(seed + idx)
        dg.mds_coords = [ca_arr.copy(), ca_arr + rng.normal(0.0, 0.35, ca_arr.shape)]
        traj = solve_se3_residue_gas(
            belief=belief, dg=dg, seq=seq,
            steps_stage0=0, steps_stage1=110, steps_stage2=130,
            lr_stage1=0.032, lr_stage2=0.014,
            use_hydrophobic_physics=True, use_mj96=use_mj96, use_hbond_orient=True,
            use_stage0_chiral=False, use_macro_fape=False,
        )
        # Pick the better of the 2 SE(3) trajectories using ONLY the active ranking objective (clean ablation!)
        bb_se3 = traj.all_bb[0]
        if len(traj.all_bb) > 1:
            if use_allatom_rank:
                e0 = pack_sidechains_allatom(traj.all_bb[0], seq, n_passes=1)["allatom_per_res"]
                e1 = pack_sidechains_allatom(traj.all_bb[1], seq, n_passes=1)["allatom_per_res"]
                bb_se3 = traj.all_bb[0] if e0 <= e1 else traj.all_bb[1]
            else:
                s0 = float(diagnose(traj.all_bb[0], seq, sse=cand["sse"])["biophysical_score"])
                s1 = float(diagnose(traj.all_bb[1], seq, sse=cand["sse"])["biophysical_score"])
                bb_se3 = traj.all_bb[0] if s0 >= s1 else traj.all_bb[1]

        if use_allatom_rank:
            bb_win, aa_win = fast_relax_allatom(
                bb_se3, seq, sse=cand["sse"], beta_pairings=cand["beta_pairings"],
                contacts=contacts, n_cycles=2, steps_per_cycle=30, lr=0.014, anchor_weight=2.0,
            )
            g = compute_geometry_quality(bb_win, seq)
            st_final, _ = compute_loop_stretch(bb_win[:, 1, :], cand["sse"])
            rich_final = compute_richardson_score(bb_win[:, 1, :], cand["sse"]) + (
                cand["richardson"] if cand["name"].startswith("alpha_") else 0.0
            )
            # Contact satisfaction bonus/penalty for LLM-supplied dense contacts!
            ct_pen = 0.0
            n_ct = 0
            ca_w = bb_win[:, 1, :]
            for ct in (contacts or []):
                i0, j0 = int(ct["i"]) - 1, int(ct["j"]) - 1
                if 0 <= i0 < L and 0 <= j0 < L and abs(i0 - j0) >= 4:
                    n_ct += 1
                    d = float(np.linalg.norm(ca_w[i0] - ca_w[j0]))
                    dmax = float(ct.get("d_max", 8.5)) + 1.5  # CA vs CB allowance
                    if d > dmax:
                        ct_pen += (d - dmax)
            ct_pen_mean = (ct_pen / max(1, n_ct)) if n_ct > 0 else 0.0
            score = (
                -1.2 * aa_win["allatom_per_res"]
                + 1.6 * g["rama_allowed_frac"]
                + 1.0 * rich_final
                - 0.7 * ct_pen_mean
                - 2.2 * max(0.0, st_final - 1.02)
                - 1.5 * g["clash_per_res"]
                - 8.0 * g["peptide_cn_mae"]
            )
        else:
            bb_win = bb_se3
            aa_win = {}
            d_coarse = diagnose(bb_win, seq, sse=cand["sse"])
            st_final, _ = compute_loop_stretch(bb_win[:, 1, :], cand["sse"])
            rich_final = compute_richardson_score(bb_win[:, 1, :], cand["sse"])
            score = float(d_coarse["biophysical_score"]) + 0.8 * rich_final - 2.0 * max(0.0, st_final - 1.02)

        diag = diagnose(bb_win, seq, sse=cand["sse"])
        if use_allatom_rank:
            diag.update(aa_win)
        diag["loop_stretch"] = round(float(st_final), 2)
        diag["richardson_score"] = round(float(rich_final), 2)

        results.append(
            {
                "name": cand["name"],
                "topo_group": cand["topo_group"],
                "score": round(float(score), 3),
                "allatom_per_res": aa_win.get("allatom_per_res", 0.0),
                "best_bb": bb_win,
                "beta_pairings": cand["beta_pairings"],
                "sse": cand["sse"],
                "contacts": list(contacts or []),
                "diagnostics": diag,
            }
        )

    results.sort(key=lambda r: -r["score"])
    if verbose:
        print(f"=== TriFold-Pro Fold-Space Search Leaderboard ({len(results)} relaxed from {len(raw_cands)} topologies) ===")
        for rank, r in enumerate(results, start=1):
            d = r["diagnostics"]
            if use_allatom_rank:
                print(
                    f"  #{rank:2d} {r['name']:<26s} | sc={r['score']:+6.2f} | E_aa={d['allatom_per_res']:+6.3f} "
                    f"(atr={d['e_lj_atr']:6.1f} rep={d['e_lj_rep']:5.1f} hb={d['e_hbond']:5.1f}) "
                    f"| Rich={d['richardson_score']:+.1f} st={d['loop_stretch']:.2f} Rama={d['rama_allowed_frac']:.2f} clash={d['backbone_clashes']} nlHB={d['nonlocal_hbonds']}"
                )
                if rank <= 6:
                    print(f"       top contacts: {', '.join(d['top_favorable_contacts'][:6])}")
                    print(f"       worst res   : {', '.join(d['worst_energy_residues'][:5])} | exposed hyd: {', '.join(d['exposed_hydrophobics'][:5])}")
            else:
                print(
                    f"  #{rank:2d} {r['name']:<26s} | sc={r['score']:+6.2f} | biophys={d['biophysical_score']:+5.2f} "
                    f"| Rich={d['richardson_score']:+.1f} st={d['loop_stretch']:.2f} Rama={d['rama_allowed_frac']:.2f} clash={d['backbone_clashes']} nlHB={d['nonlocal_hbonds']}"
                )
    return results
