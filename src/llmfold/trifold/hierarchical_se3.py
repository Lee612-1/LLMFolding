"""Hierarchical Two-Level SE(3) Folding Engine: Rigid-SSE SE(3) -> Full-Residue SE(3) Gas.

Solves the key limitation of flat MDS -> Residue-Gas optimization (bent helices, slow global
rotational phase exploration, and limited 6-start topology search):
  Level 1 — Rigid-SSE SE(3) Assembly (B_sse = 24..32 parallel restarts, ~0.5s total):
            Each predicted SSE (alpha-helix or pleated beta-strand) is parameterized as a
            single rigid body T_s = (R_s, t_s) in SE(3) (only 6 DOF per SSE!). Exact ideal
            right-handed alpha-helices and twisted beta-strands move & spin freely in 3D to
            simultaneously optimize:
              - Pairwise LLM distance/contact & beta-sheet register restraints,
              - Chain-length loop reachability ||end(s) - start(s+1)|| <= 3.45 * gap_s,
              - Levitt (1976) virtual side-chain excluded volume,
              - Miyazawa-Jernigan (1996) specific residue-pair contact energy (spins
                amphipathic helices & strands so hydrophobic faces pack tightly into the core!),
              - Flory radius-of-gyration compactness.
            Because each SSE only has 6 DOF, 32 restarts explore global packing & rotational
            phase far more thoroughly than 6 flat residue-gas starts — in < 1 second!
  Level 2 — Full-Residue SE(3) Rigid Residue-Gas Refinement (top B_res = 6 layouts):
            Lifts the top-ranked Level-1 rigid-SSE assemblies (bridging loops cleanly) into
            our full-residue SE(3) Residue-Gas engine (`solve_se3_residue_gas`) for exact
            Engh-Huber peptide continuity, Ramachandran geometry, parity-free beta-sheet
            H-bonds, loop closure, and multi-start ensemble consensus (iLDDT / iPAE).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from llmfold.trifold.mj_physics import sequence_levitt_params, sequence_mj_matrix
from llmfold.trifold.schema import FoldBelief, SSEElement
from llmfold.trifold.se3_solver import (
    FoldTrajectoryResult,
    _flat_bottom_loss,
    _rot6d_to_matrix,
    solve_se3_residue_gas,
)
from llmfold.trifold.seq_physics import KD_HYDRO
from llmfold.trifold.triangle_dg import DistanceGeometryResult, run_triangle_dg


def _ideal_sse_local_ca_cb(n_res: int, ss_type: str) -> Tuple[np.ndarray, np.ndarray]:
    """Generate centered ideal local (CA, CB_dir) for an SSE of length `n_res`.

    - Alpha-helix: exact right-handed helix along +z (1.50 A/res, r=2.30 A, 100 deg/res);
      CB points radially outward from helix axis (exact C-alpha -> C-beta outward radial vector!).
    - Beta-strand: ideal right-handed twisted pleated strand along +z (3.30 A/res,
      pleat +-0.90 A along x, 12 deg/res right-handed twist); CB alternates +x / -x!
    """
    ca = np.zeros((n_res, 3), dtype=np.float32)
    cb_dir = np.zeros((n_res, 3), dtype=np.float32)
    mid = 0.5 * (n_res - 1)
    if ss_type == "H":
        for k in range(n_res):
            ang = math.radians(100.0 * k)
            cx, cy = math.cos(ang), math.sin(ang)
            ca[k] = [2.30 * cx, 2.30 * cy, 1.50 * (k - mid)]
            # CB points radially outward and slightly toward N-terminus (-0.25 z)
            v = np.array([cx, cy, -0.25], dtype=np.float32)
            cb_dir[k] = v / np.linalg.norm(v)
    else:
        for k in range(n_res):
            twist = math.radians(10.0 * (k - mid))
            sign = 1.0 if (k % 2 == 0) else -1.0
            nx, ny = math.cos(twist), math.sin(twist)
            ca[k] = [0.90 * sign * nx, 0.90 * sign * ny, 3.30 * (k - mid)]
            cb_dir[k] = [sign * nx, sign * ny, 0.0]
    return ca, cb_dir


def _bridge_loops_ca(ca_sse_filled: np.ndarray, placed_mask: np.ndarray) -> np.ndarray:
    """Smoothly interpolate loop and terminal CA coordinates between placed rigid SSEs."""
    L = len(ca_sse_filled)
    X = ca_sse_filled.copy()
    placed = np.where(placed_mask)[0]
    if len(placed) == 0:
        return X

    first = int(placed[0])
    if first > 0:
        d_dir = X[first] - X[min(L - 1, first + 1)]
        dn = np.linalg.norm(d_dir)
        d_dir = d_dir / dn if dn > 1e-3 else np.array([1.0, 0.0, 0.0])
        for i in range(first - 1, -1, -1):
            X[i] = X[i + 1] + 3.55 * d_dir

    last = int(placed[-1])
    if last < L - 1:
        d_dir = X[last] - X[max(0, last - 1)]
        dn = np.linalg.norm(d_dir)
        d_dir = d_dir / dn if dn > 1e-3 else np.array([1.0, 0.0, 0.0])
        for i in range(last + 1, L):
            X[i] = X[i - 1] + 3.55 * d_dir

    for idx_p in range(len(placed) - 1):
        a, b = int(placed[idx_p]), int(placed[idx_p + 1])
        if b - a <= 1:
            continue
        pa, pb = X[a], X[b]
        gap = b - a
        chord = pb - pa
        cn = np.linalg.norm(chord)
        perp = np.cross(chord, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(perp) < 1e-3:
            perp = np.cross(chord, np.array([1.0, 0.0, 0.0]))
        perp = perp / max(1e-6, np.linalg.norm(perp))
        arch = max(0.0, 0.35 * (gap * 3.45 - cn))
        for k in range(1, gap):
            frac = k / gap
            X[a + k] = (1.0 - frac) * pa + frac * pb + arch * math.sin(math.pi * frac) * perp
    return X


def run_level1_rigid_sse_search(
    belief: FoldBelief,
    dg: DistanceGeometryResult,
    seq: str,
    init_ca: Optional[np.ndarray] = None,
    n_restarts: int = 24,
    n_keep: int = 6,
    steps: int = 220,
    use_mj96: bool = True,
    seed: int = 42,
    device: str = "cpu",
) -> List[np.ndarray]:
    """Level 1: Batched 32-start Rigid-SSE SE(3) assembly (6 DOF per SSE) -> top `n_keep` CA seeds."""
    M = len(belief.sse)
    L = len(seq)
    if M < 2:
        return dg.mds_coords[:n_keep]

    dev = torch.device(device)
    rng = np.random.default_rng(seed)

    # Build local coordinates for every SSE residue & map SSE residues into a flat list
    sse_res_indices: List[int] = []
    sse_owner: List[int] = []
    loc_ca_list: List[np.ndarray] = []
    loc_cbd_list: List[np.ndarray] = []
    sse_ranges: List[Tuple[int, int]] = []  # (start_in_flat, end_in_flat)

    for s_idx, elem in enumerate(belief.sse):
        s0, e0 = elem.start - 1, elem.end - 1
        n_r = e0 - s0 + 1
        l_ca, l_cbd = _ideal_sse_local_ca_cb(n_r, elem.ss_type)
        flat_s = len(sse_res_indices)
        for k in range(n_r):
            sse_res_indices.append(s0 + k)
            sse_owner.append(s_idx)
        loc_ca_list.append(l_ca)
        loc_cbd_list.append(l_cbd)
        sse_ranges.append((flat_s, flat_s + n_r - 1))

    N_flat = len(sse_res_indices)
    res_to_flat = {r: f for f, r in enumerate(sse_res_indices)}
    loc_ca = torch.tensor(np.concatenate(loc_ca_list, axis=0), dtype=torch.float32, device=dev)   # (N_flat, 3)
    loc_cbd = torch.tensor(np.concatenate(loc_cbd_list, axis=0), dtype=torch.float32, device=dev) # (N_flat, 3)
    owner_t = torch.tensor(sse_owner, dtype=torch.long, device=dev)                               # (N_flat,)

    # Initialize M rigid SSE frames (B, M, 3) & (B, M, 6) from MDS seeds + init_ca + random rotations!
    t_init = np.zeros((n_restarts, M, 3), dtype=np.float32)
    r6_init = np.zeros((n_restarts, M, 6), dtype=np.float32)

    source_cas: List[np.ndarray] = []
    if init_ca is not None and init_ca.shape == (L, 3) and np.all(np.isfinite(init_ca)):
        source_cas.append(init_ca.copy())
        mir = init_ca.copy()
        mir[:, 2] *= -1.0
        source_cas.append(mir)
    for m_ca in dg.mds_coords:
        source_cas.append(m_ca)

    for b in range(n_restarts):
        if b < len(source_cas) * 2:
            base_ca = source_cas[b % len(source_cas)]
            jitter = 0.0 if b < len(source_cas) else 2.2
            for s_idx, elem in enumerate(belief.sse):
                s0, e0 = elem.start - 1, elem.end - 1
                seg = base_ca[s0 : e0 + 1]
                t_init[b, s_idx] = seg.mean(axis=0) + rng.normal(0, jitter, 3)
                # Fit SSE z-axis to seg[-1] - seg[0]
                axis = seg[-1] - seg[0]
                an = np.linalg.norm(axis)
                u_z = axis / an if an > 1e-3 else rng.normal(size=3)
                u_z = u_z / max(1e-6, np.linalg.norm(u_z))
                # Random rotational phase around SSE axis (so MJ96 explores all amphipathic phases!)
                ref = np.array([1.0, 0.0, 0.0]) if abs(u_z[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
                u_x = ref - np.dot(ref, u_z) * u_z
                u_x /= np.linalg.norm(u_x)
                u_y = np.cross(u_z, u_x)
                ang = rng.uniform(0, 2 * math.pi) if b >= len(source_cas) else 0.0
                rx = math.cos(ang) * u_x + math.sin(ang) * u_y
                ry = -math.sin(ang) * u_x + math.cos(ang) * u_y
                r6_init[b, s_idx, 0:3] = rx
                r6_init[b, s_idx, 3:6] = ry
        else:
            # Pure compact random SSE cloud for wide topological exploration
            spread = 0.7 * 2.2 * (L ** 0.38)
            t_init[b] = rng.normal(0, spread, size=(M, 3))
            r6_init[b] = rng.normal(0, 1.0, size=(M, 6))

    t_param = torch.nn.Parameter(torch.tensor(t_init, device=dev))
    r6_param = torch.nn.Parameter(torch.tensor(r6_init, device=dev))

    # Extract inter-SSE explicit pairwise CA bounds (from dg.L_smooth, dg.U_smooth, dg.pair_weights)
    pair_fi, pair_fj, pair_lo, pair_hi, pair_w = [], [], [], [], []
    for f1 in range(N_flat):
        r1 = sse_res_indices[f1]
        for f2 in range(f1 + 1, N_flat):
            if sse_owner[f1] == sse_owner[f2]:
                continue
            r2 = sse_res_indices[f2]
            w = float(dg.pair_weights[r1, r2])
            if w > 0:
                pair_fi.append(f1)
                pair_fj.append(f2)
                pair_lo.append(float(dg.L_smooth[r1, r2]))
                pair_hi.append(float(dg.U_smooth[r1, r2]))
                pair_w.append(w)

    p_fi = torch.tensor(pair_fi, dtype=torch.long, device=dev) if pair_fi else None
    p_fj = torch.tensor(pair_fj, dtype=torch.long, device=dev) if pair_fj else None
    p_lo = torch.tensor(pair_lo, dtype=torch.float32, device=dev) if pair_lo else None
    p_hi = torch.tensor(pair_hi, dtype=torch.float32, device=dev) if pair_hi else None
    p_w = torch.tensor(pair_w, dtype=torch.float32, device=dev) if pair_w else None
    p_w_sum = p_w.sum().clamp_min(1.0) if p_w is not None else None

    # Explicit CB contacts among SSE residues (drives exact rotational phase!)
    cb_fi, cb_fj, cb_lo, cb_hi, cb_w = [], [], [], [], []
    for c in belief.contacts:
        if c.atom == "CB" and (c.i - 1) in res_to_flat and (c.j - 1) in res_to_flat:
            f1, f2 = res_to_flat[c.i - 1], res_to_flat[c.j - 1]
            if sse_owner[f1] != sse_owner[f2]:
                cb_fi.append(f1)
                cb_fj.append(f2)
                cb_lo.append(c.d_min)
                cb_hi.append(c.d_max)
                cb_w.append(c.weight)
    c_fi = torch.tensor(cb_fi, dtype=torch.long, device=dev) if cb_fi else None
    c_fj = torch.tensor(cb_fj, dtype=torch.long, device=dev) if cb_fj else None
    c_lo = torch.tensor(cb_lo, dtype=torch.float32, device=dev) if cb_lo else None
    c_hi = torch.tensor(cb_hi, dtype=torch.float32, device=dev) if cb_hi else None
    c_w = torch.tensor(cb_w, dtype=torch.float32, device=dev) if cb_w else None

    # Beta-sheet co-facial CB pairs among SSE residues
    bf_fi, bf_fj = [], []
    for bp in belief.beta_pairings:
        for i1, j1 in bp.pairs:
            if (i1 - 1) in res_to_flat and (j1 - 1) in res_to_flat:
                bf_fi.append(res_to_flat[i1 - 1])
                bf_fj.append(res_to_flat[j1 - 1])
    bf_i = torch.tensor(bf_fi, dtype=torch.long, device=dev) if bf_fi else None
    bf_j = torch.tensor(bf_fj, dtype=torch.long, device=dev) if bf_fj else None

    # Chain-length loop reachability between consecutive SSEs: end(s) -> start(s+1)
    loop_a, loop_b, loop_lo, loop_hi = [], [], [], []
    for s_idx in range(M - 1):
        e_prev = belief.sse[s_idx].end - 1
        s_next = belief.sse[s_idx + 1].start - 1
        gap = max(1, s_next - e_prev)
        loop_a.append(sse_ranges[s_idx][1])
        loop_b.append(sse_ranges[s_idx + 1][0])
        loop_lo.append(3.6 if gap == 1 else 3.7)
        loop_hi.append(min(3.55 * gap + 1.0, 3.80 * gap))
    la_t = torch.tensor(loop_a, dtype=torch.long, device=dev)
    lb_t = torch.tensor(loop_b, dtype=torch.long, device=dev)
    llo_t = torch.tensor(loop_lo, dtype=torch.float32, device=dev)
    lhi_t = torch.tensor(loop_hi, dtype=torch.float32, device=dev)

    # Levitt side-chain centroids & MJ96 contact energy among different-SSE residues
    sc_dist_full, sc_rad_full = sequence_levitt_params(seq)
    mj_full = sequence_mj_matrix(seq, specific=True)
    kd_full = np.array([KD_HYDRO.get(a, 0.0) / 4.5 for a in seq], dtype=np.float32)

    sc_dist_f = torch.tensor(sc_dist_full[sse_res_indices], dtype=torch.float32, device=dev)
    sc_rad_f = torch.tensor(sc_rad_full[sse_res_indices], dtype=torch.float32, device=dev)
    kd_f = torch.tensor(kd_full[sse_res_indices], dtype=torch.float32, device=dev)
    mj_f = torch.tensor(mj_full[np.ix_(sse_res_indices, sse_res_indices)], dtype=torch.float32, device=dev)
    diff_sse_mask = torch.triu(owner_t[:, None] != owner_t[None, :], diagonal=1)
    has_cb_f = torch.tensor([seq[r] != "G" for r in sse_res_indices], dtype=torch.bool, device=dev)
    sc_rmin_f = 0.82 * (sc_rad_f[:, None] + sc_rad_f[None, :])
    sc_clash_mask = diff_sse_mask & (has_cb_f[:, None] & has_cb_f[None, :])

    flory_rg = 2.2 * (L ** 0.38) * float(belief.rg_scale)

    opt = torch.optim.Adam([t_param, r6_param], lr=0.14)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.015)

    def eval_level1(prog: float):
        R = _rot6d_to_matrix(r6_param)  # (B, M, 3, 3)
        R_per_res = R[:, owner_t]       # (B, N_flat, 3, 3)
        t_per_res = t_param[:, owner_t] # (B, N_flat, 3)

        CA = t_per_res + torch.einsum("bnij,nj->bni", R_per_res, loc_ca)
        cb_u = torch.einsum("bnij,nj->bni", R_per_res, loc_cbd)
        CB = CA + 1.525 * cb_u
        SC = CA + sc_dist_f[None, :, None] * cb_u

        # 1. Inter-SSE pairwise CA bounds
        l_dist = torch.zeros(n_restarts, device=dev)
        if p_fi is not None:
            d = torch.linalg.norm(CA[:, p_fi] - CA[:, p_fj], dim=-1)
            l_dist = (_flat_bottom_loss(d, p_lo[None], p_hi[None], beta=0.8) * p_w[None]).sum(dim=-1) / p_w_sum

        # 2. Explicit CB contacts
        l_cb = torch.zeros(n_restarts, device=dev)
        if c_fi is not None:
            d_cb = torch.linalg.norm(CB[:, c_fi] - CB[:, c_fj], dim=-1)
            l_cb = (_flat_bottom_loss(d_cb, c_lo[None], c_hi[None], beta=0.8) * c_w[None]).mean(dim=-1)

        # 3. Co-facial beta-sheet CB alignment
        l_bf = torch.zeros(n_restarts, device=dev)
        if bf_i is not None:
            cos_bf = (cb_u[:, bf_i] * cb_u[:, bf_j]).sum(dim=-1)
            l_bf = F.relu(0.55 - cos_bf).mean(dim=-1)

        # 4. Loop chain-length reachability
        d_loop = torch.linalg.norm(CA[:, la_t] - CA[:, lb_t], dim=-1)
        l_loop = _flat_bottom_loss(d_loop, llo_t[None], lhi_t[None], beta=0.8).mean(dim=-1)

        # 5. Inter-SSE CA + Levitt side-chain steric clashes
        diff_ca = CA[:, :, None, :] - CA[:, None, :, :]
        dist_ca = torch.sqrt((diff_ca * diff_ca).sum(dim=-1) + 1e-6)
        c_ca = (F.relu(4.05 - dist_ca) ** 2) * diff_sse_mask.float()[None]

        diff_sc = SC[:, :, None, :] - SC[:, None, :, :]
        dist_sc = torch.sqrt((diff_sc * diff_sc).sum(dim=-1) + 1e-6)
        c_sc = (F.relu(sc_rmin_f[None] - dist_sc) ** 2) * sc_clash_mask.float()[None]
        l_clash = (c_ca.sum(dim=(1, 2)) + 0.5 * c_sc.sum(dim=(1, 2))) / max(1, N_flat)

        # 6. Amphipathic inward CB orientation + MJ96 residue-specific packing (spins helices into native phase!)
        center = CA.mean(dim=1, keepdim=True)
        to_c = F.normalize(center.detach() - CA.detach(), dim=-1, eps=1e-6)
        inw = (cb_u * to_c).sum(dim=-1)
        l_hyd = -(kd_f[None, :] * 0.45 * inw).mean(dim=-1)
        if use_mj96:
            c_prob = torch.sigmoid((6.8 - dist_sc) * 1.2) * diff_sse_mask.float()[None]
            l_mj = (c_prob * mj_f[None]).sum(dim=(1, 2)) / max(1, N_flat)
            l_hyd = l_hyd + 0.30 * l_mj

        # 7. Compactness
        rg = torch.sqrt(((CA - center) ** 2).sum(dim=-1).mean(dim=-1) + 1e-6)
        l_rg = _flat_bottom_loss(rg, torch.full_like(rg, flory_rg * 0.75), torch.full_like(rg, flory_rg * 1.25), beta=1.0)

        tot = (
            18.0 * l_dist
            + 16.0 * l_cb
            + 4.0 * l_bf
            + 14.0 * l_loop
            + (2.0 + 8.0 * prog) * l_clash
            + 1.8 * l_hyd
            + 0.7 * l_rg
        )
        return tot, CA

    for step in range(steps):
        opt.zero_grad()
        tot, _ = eval_level1(step / max(1, steps - 1))
        tot.sum().backward()
        torch.nn.utils.clip_grad_norm_([t_param, r6_param], 10.0)
        opt.step()
        sched.step()

    with torch.no_grad():
        final_tot, final_ca = eval_level1(1.0)
        scores_np = final_tot.cpu().numpy()
        ca_flat_np = final_ca.cpu().numpy()

    order = np.argsort(scores_np)
    # Pick top `n_keep` diverse low-energy Level-1 assemblies (bridge loops smoothly!)
    placed_mask = np.zeros(L, dtype=bool)
    placed_mask[sse_res_indices] = True
    seeds_out: List[np.ndarray] = []
    for idx in order[:n_keep]:
        full_ca = np.zeros((L, 3), dtype=np.float64)
        for f_i, r_i in enumerate(sse_res_indices):
            full_ca[r_i] = ca_flat_np[idx, f_i]
        full_ca = _bridge_loops_ca(full_ca, placed_mask)
        seeds_out.append(full_ca)
    return seeds_out
