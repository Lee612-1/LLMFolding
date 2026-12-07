"""Controlled Torsion-Angle (phi, psi) Forward-Kinematics Solver (Ablation Counterpart).

Optimizes the EXACT same pairwise distance (explicit + triangle-smoothed indirect),
atom-specific contacts (CA/CB/NO), directional backbone H-bonds (N-O + H-O, Proline-excluded),
Ramachandran, full backbone+CB steric clash, Flory Rg, and classical hydrophobic burial
objective as `se3_solver.py`, with matched step budget (680 steps), identical cluster-aware
per-residue iLDDT, and identical hypothesis-independent ranking score.

ONLY parameterization differs: internal backbone dihedral angles (phi, psi) via
differentiable NeRF forward kinematics vs SE(3) rigid residue-gas frames.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from llmfold.eval.metrics import compute_geometry_quality, compute_phi_psi, compute_tm_score
from llmfold.trifold.schema import FoldBelief
from llmfold.trifold.se3_solver import (
    FoldTrajectoryResult,
    _build_recycling_diagnostics,
    _flat_bottom_loss,
    _macro_fape_loss,
    _rama_energy,
)
from llmfold.trifold.seq_physics import CF_ALPHA, CF_BETA, KD_HYDRO
from llmfold.trifold.triangle_dg import DistanceGeometryResult, _extract_sse_anchors


def _nerf_place(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, bond_len: float, bond_angle: float, dihedral: torch.Tensor
) -> torch.Tensor:
    bc = F.normalize(c - b, dim=-1, eps=1e-6)
    ab = b - a
    n = F.normalize(torch.cross(ab, bc, dim=-1), dim=-1, eps=1e-6)
    m = torch.cross(n, bc, dim=-1)
    dx = -bond_len * math.cos(bond_angle)
    dy = bond_len * math.sin(bond_angle) * torch.cos(dihedral)
    dz = bond_len * math.sin(bond_angle) * torch.sin(dihedral)
    return c + dx * bc + dy.unsqueeze(-1) * m + dz.unsqueeze(-1) * n


def _build_backbone_from_torsions(
    phi: torch.Tensor, psi: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L = phi.shape
    dev = phi.device

    L_N_CA = 1.458
    L_CA_C = 1.525
    L_C_N = 1.329
    L_C_O = 1.231
    A_N_CA_C = math.radians(111.2)
    A_CA_C_N = math.radians(116.2)
    A_C_N_CA = math.radians(121.7)
    OMEGA = torch.full((B,), math.pi, device=dev)

    N_list = [torch.zeros((B, 3), device=dev)]
    CA_list = [torch.tensor([L_N_CA, 0.0, 0.0], device=dev).unsqueeze(0).expand(B, 3)]
    C_list = [
        torch.tensor(
            [L_N_CA - L_CA_C * math.cos(A_N_CA_C), L_CA_C * math.sin(A_N_CA_C), 0.0],
            device=dev,
        ).unsqueeze(0).expand(B, 3)
    ]

    for i in range(1, L):
        n_i = _nerf_place(N_list[-1], CA_list[-1], C_list[-1], L_C_N, A_CA_C_N, psi[:, i - 1])
        ca_i = _nerf_place(CA_list[-1], C_list[-1], n_i, L_N_CA, A_C_N_CA, OMEGA)
        c_i = _nerf_place(C_list[-1], n_i, ca_i, L_CA_C, A_N_CA_C, phi[:, i])
        N_list.append(n_i)
        CA_list.append(ca_i)
        C_list.append(c_i)

    N = torch.stack(N_list, dim=1)
    CA = torch.stack(CA_list, dim=1)
    C = torch.stack(C_list, dim=1)

    # Local frame for CB and terminal oxygen (Engh & Huber 1991)
    e1 = F.normalize(C - CA, dim=-1, eps=1e-6)
    n_rel = N - CA
    e2 = F.normalize(n_rel - (n_rel * e1).sum(dim=-1, keepdim=True) * e1, dim=-1, eps=1e-6)
    e3 = torch.cross(e1, e2, dim=-1)
    CB = CA + (-0.5330) * e1 + (-0.7740) * e2 + (-1.2030) * e3

    # Carbonyl O in peptide plane (with proper 120.8 deg CA-C-O geometry on C-terminus too)
    u = e1[:, :-1]
    v = F.normalize(N[:, 1:] - C[:, :-1], dim=-1, eps=1e-6)
    ey = F.normalize(v - (v * u).sum(dim=-1, keepdim=True) * u, dim=-1, eps=1e-6)
    cos_o = math.cos(math.radians(59.2))
    sin_o = math.sin(math.radians(59.2))
    O_int = C[:, :-1] + L_C_O * (cos_o * u - sin_o * ey)
    O_last = C[:, -1:] + L_C_O * (cos_o * e1[:, -1:] - sin_o * e2[:, -1:])
    O = torch.cat([O_int, O_last], dim=1)

    un = F.normalize(N[:, 1:] - C[:, :-1], dim=-1, eps=1e-6)
    vn = F.normalize(CA[:, 1:] - N[:, 1:], dim=-1, eps=1e-6)
    eyn = F.normalize(vn - (vn * un).sum(dim=-1, keepdim=True) * un, dim=-1, eps=1e-6)
    H_int = N[:, 1:] + 1.01 * (0.5 * un - 0.8660254 * eyn)
    H = torch.cat([N[:, :1] - 1.01 * e1[:, :1], H_int], dim=1)
    return N, CA, C, O, CB, H


def solve_torsion_space(
    belief: FoldBelief,
    dg: DistanceGeometryResult,
    seq: str,
    steps_stage1: int = 440,
    steps_stage2: int = 240,
    lr_stage1: float = 0.05,
    lr_stage2: float = 0.015,
    use_hydrophobic_physics: bool = True,
    use_hbond_orient: bool = True,
    use_macro_fape: bool = True,
    seed: int = 42,
    device: str = "cpu",
) -> FoldTrajectoryResult:
    """Optimize the EXACT matched energy function (680 total steps) in internal torsion space."""
    dev = torch.device(device)
    L = len(seq)
    B = len(dg.mds_coords)
    rng = np.random.default_rng(seed)

    ss_full = np.zeros(L, dtype=np.int64)
    helix_hbonds: List[Tuple[int, int]] = []
    for elem in belief.sse:
        s0, e0 = elem.start - 1, elem.end - 1
        if elem.ss_type == "H":
            ss_full[s0 : e0 + 1] = 1
            for i in range(s0, e0 - 3):
                if seq[i + 4] != "P":
                    helix_hbonds.append((i + 4, i))
        elif elem.ss_type == "E":
            ss_full[s0 : e0 + 1] = 2

    beta_pairing_groups: List[Tuple[List[Tuple[int, int]], List[Tuple[int, int]], float]] = []
    for bp in belief.beta_pairings:
        w = float(bp.confidence)
        even_b, odd_b = [], []
        for k, (i1, j1) in enumerate(bp.pairs):
            i0, j0 = i1 - 1, j1 - 1
            tlist = even_b if (k % 2 == 0) else odd_b
            if bp.orientation == "antiparallel":
                if seq[j0] != "P":
                    tlist.append((j0, i0))
                if seq[i0] != "P":
                    tlist.append((i0, j0))
            else:
                if j0 + 1 < L and seq[j0 + 1] != "P":
                    tlist.append((j0 + 1, i0))
                if j0 - 1 >= 0 and seq[i0] != "P":
                    tlist.append((i0, j0 - 1))
        if even_b or odd_b:
            beta_pairing_groups.append((even_b, odd_b, w))

    phi_init = np.zeros((B, L), dtype=np.float32)
    psi_init = np.zeros((B, L), dtype=np.float32)
    for b in range(B):
        for i in range(L):
            if ss_full[i] == 1:
                phi_init[b, i] = math.radians(-63.0 + rng.normal(0, 8.0))
                psi_init[b, i] = math.radians(-43.0 + rng.normal(0, 8.0))
            elif ss_full[i] == 2:
                phi_init[b, i] = math.radians(-120.0 + rng.normal(0, 12.0))
                psi_init[b, i] = math.radians(130.0 + rng.normal(0, 12.0))
            else:
                phi_init[b, i] = math.radians(rng.uniform(-150.0, -50.0))
                psi_init[b, i] = math.radians(rng.uniform(-60.0, 160.0))

    phi_param = torch.nn.Parameter(torch.tensor(phi_init, device=dev))
    psi_param = torch.nn.Parameter(torch.tensor(psi_init, device=dev))

    L_sm = torch.tensor(dg.L_smooth, dtype=torch.float32, device=dev)
    U_sm = torch.tensor(dg.U_smooth, dtype=torch.float32, device=dev)
    W_sm = torch.tensor(dg.pair_weights, dtype=torch.float32, device=dev)
    flory_rg = 2.2 * (L ** 0.38) * float(belief.rg_scale)

    tri_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=dev), diagonal=2)
    explicit_mask = (W_sm > 0) & tri_mask
    exp_i, exp_j = torch.where(explicit_mask)
    exp_lo, exp_hi, exp_w = L_sm[exp_i, exp_j], U_sm[exp_i, exp_j], W_sm[exp_i, exp_j]
    exp_w_sum = exp_w.sum().clamp_min(1.0)

    indirect_mask = (~explicit_mask) & tri_mask & (U_sm < flory_rg * 3.1)
    ind_i, ind_j = torch.where(indirect_mask)
    ind_lo, ind_hi = L_sm[ind_i, ind_j], U_sm[ind_i, ind_j]

    ss_mid = torch.tensor(ss_full[1:-1], dtype=torch.long, device=dev)
    is_gly = torch.tensor([a == "G" for a in seq[1:-1]], dtype=torch.bool, device=dev)
    is_pro = torch.tensor([a == "P" for a in seq[1:-1]], dtype=torch.bool, device=dev)

    cb_contacts = [(c.i - 1, c.j - 1, c.d_min, c.d_max, c.weight) for c in belief.contacts if c.atom == "CB"]
    no_contacts = [(c.i - 1, c.j - 1, c.d_min, c.d_max, c.weight) for c in belief.contacts if c.atom == "NO"]
    ca_contacts = [(c.i - 1, c.j - 1, c.d_min, c.d_max, c.weight) for c in belief.contacts if c.atom == "CA"]

    kd_vec = torch.tensor([KD_HYDRO.get(a, 0.0) / 4.5 for a in seq], dtype=torch.float32, device=dev)
    for r1 in belief.buried_residues:
        kd_vec[r1 - 1] = max(float(kd_vec[r1 - 1]), 0.85)

    hb_h_n = torch.tensor([x[0] for x in helix_hbonds], dtype=torch.long, device=dev) if helix_hbonds else None
    hb_h_o = torch.tensor([x[1] for x in helix_hbonds], dtype=torch.long, device=dev) if helix_hbonds else None
    beta_group_tensors = []
    for even_b, odd_b, w in beta_pairing_groups:
        en = torch.tensor([x[0] for x in even_b], dtype=torch.long, device=dev) if even_b else None
        eo = torch.tensor([x[1] for x in even_b], dtype=torch.long, device=dev) if even_b else None
        on = torch.tensor([x[0] for x in odd_b], dtype=torch.long, device=dev) if odd_b else None
        oo = torch.tensor([x[1] for x in odd_b], dtype=torch.long, device=dev) if odd_b else None
        beta_group_tensors.append((en, eo, on, oo, w))

    cb_i = torch.tensor([x[0] for x in cb_contacts], dtype=torch.long, device=dev) if cb_contacts else None
    cb_j = torch.tensor([x[1] for x in cb_contacts], dtype=torch.long, device=dev) if cb_contacts else None
    cb_lo = torch.tensor([x[2] for x in cb_contacts], dtype=torch.float32, device=dev) if cb_contacts else None
    cb_hi = torch.tensor([x[3] for x in cb_contacts], dtype=torch.float32, device=dev) if cb_contacts else None
    cb_w = torch.tensor([x[4] for x in cb_contacts], dtype=torch.float32, device=dev) if cb_contacts else None

    ca_i = torch.tensor([x[0] for x in ca_contacts], dtype=torch.long, device=dev) if ca_contacts else None
    ca_j = torch.tensor([x[1] for x in ca_contacts], dtype=torch.long, device=dev) if ca_contacts else None
    ca_lo = torch.tensor([x[2] for x in ca_contacts], dtype=torch.float32, device=dev) if ca_contacts else None
    ca_hi = torch.tensor([x[3] for x in ca_contacts], dtype=torch.float32, device=dev) if ca_contacts else None
    ca_w = torch.tensor([x[4] for x in ca_contacts], dtype=torch.float32, device=dev) if ca_contacts else None

    no_i = torch.tensor([x[0] for x in no_contacts], dtype=torch.long, device=dev) if no_contacts else None
    no_j = torch.tensor([x[1] for x in no_contacts], dtype=torch.long, device=dev) if no_contacts else None
    no_lo = torch.tensor([x[2] for x in no_contacts], dtype=torch.float32, device=dev) if no_contacts else None
    no_hi = torch.tensor([x[3] for x in no_contacts], dtype=torch.float32, device=dev) if no_contacts else None
    no_w = torch.tensor([x[4] for x in no_contacts], dtype=torch.float32, device=dev) if no_contacts else None

    has_cb = torch.tensor([a != "G" for a in seq], dtype=torch.bool, device=dev)
    cb_clash_mask = tri_mask & (has_cb[:, None] & has_cb[None, :])
    res_id3 = torch.arange(L, device=dev).repeat(3)
    non_adj3 = torch.triu((res_id3[:, None] - res_id3[None, :]).abs() >= 2, diagonal=1)

    anc_idx_t = None
    anc_xyz_t = None
    if use_macro_fape:
        anc_idxs_l, anc_pts_l = _extract_sse_anchors(belief)
        if len(anc_idxs_l) >= 4:
            anc_idx_t = torch.tensor(anc_idxs_l, dtype=torch.long, device=dev)
            anc_xyz_t = torch.tensor(anc_pts_l, dtype=torch.float32, device=dev)

    beta_cofacial_i, beta_cofacial_j = [], []
    for bp in belief.beta_pairings:
        for i1, j1 in bp.pairs:
            i0, j0 = i1 - 1, j1 - 1
            if seq[i0] != "G" and seq[j0] != "G":
                beta_cofacial_i.append(i0)
                beta_cofacial_j.append(j0)
    bf_i = torch.tensor(beta_cofacial_i, dtype=torch.long, device=dev) if beta_cofacial_i else None
    bf_j = torch.tensor(beta_cofacial_j, dtype=torch.long, device=dev) if beta_cofacial_j else None

    def eval_loss(stage: int, progress: float):
        N, CA, C, O, CB, H = _build_backbone_from_torsions(phi_param, psi_param)

        l_dist_exp = torch.zeros(B, device=dev)
        if len(exp_i) > 0:
            d_exp = torch.linalg.norm(CA[:, exp_i] - CA[:, exp_j], dim=-1)
            l_dist_exp = (_flat_bottom_loss(d_exp, exp_lo[None], exp_hi[None], beta=0.7) * exp_w[None]).sum(dim=-1) / exp_w_sum
        l_dist_ind = torch.zeros(B, device=dev)
        if len(ind_i) > 0:
            d_ind = torch.linalg.norm(CA[:, ind_i] - CA[:, ind_j], dim=-1)
            l_dist_ind = _flat_bottom_loss(d_ind, ind_lo[None], ind_hi[None], beta=1.5).mean(dim=-1)
        l_dist_env = l_dist_exp + 0.25 * l_dist_ind

        l_contacts = torch.zeros(B, device=dev)
        if cb_i is not None:
            d_cb = torch.linalg.norm(CB[:, cb_i] - CB[:, cb_j], dim=-1)
            l_contacts = l_contacts + (_flat_bottom_loss(d_cb, cb_lo[None], cb_hi[None]) * cb_w[None]).mean(dim=-1)
        if ca_i is not None:
            d_ca_c = torch.linalg.norm(CA[:, ca_i] - CA[:, ca_j], dim=-1)
            l_contacts = l_contacts + (_flat_bottom_loss(d_ca_c, ca_lo[None], ca_hi[None]) * ca_w[None]).mean(dim=-1)
        if no_i is not None:
            d_no_c = torch.linalg.norm(N[:, no_i] - O[:, no_j], dim=-1)
            l_contacts = l_contacts + (_flat_bottom_loss(d_no_c, no_lo[None], no_hi[None]) * no_w[None]).mean(dim=-1)

        l_hb = torch.zeros(B, device=dev)
        if use_hbond_orient:
            if hb_h_n is not None:
                d_no = torch.linalg.norm(N[:, hb_h_n] - O[:, hb_h_o], dim=-1)
                d_ho = torch.linalg.norm(H[:, hb_h_n] - O[:, hb_h_o], dim=-1)
                l_hb = l_hb + _flat_bottom_loss(d_no, torch.full_like(d_no, 2.75), torch.full_like(d_no, 3.10), beta=0.4).mean(dim=-1)
                l_hb = l_hb + 0.7 * _flat_bottom_loss(d_ho, torch.full_like(d_ho, 1.80), torch.full_like(d_ho, 2.15), beta=0.4).mean(dim=-1)
            if beta_group_tensors:
                b_sum = torch.zeros(B, device=dev)
                w_sum = 0.0
                for en, eo, on, oo, bw in beta_group_tensors:
                    e_even, e_odd = None, None
                    if en is not None:
                        d_no = torch.linalg.norm(N[:, en] - O[:, eo], dim=-1)
                        d_ho = torch.linalg.norm(H[:, en] - O[:, eo], dim=-1)
                        e_even = (
                            _flat_bottom_loss(d_no, torch.full_like(d_no, 2.72), torch.full_like(d_no, 3.12), beta=0.4).mean(dim=-1)
                            + 0.7 * _flat_bottom_loss(d_ho, torch.full_like(d_ho, 1.78), torch.full_like(d_ho, 2.18), beta=0.4).mean(dim=-1)
                        )
                    if on is not None:
                        d_no = torch.linalg.norm(N[:, on] - O[:, oo], dim=-1)
                        d_ho = torch.linalg.norm(H[:, on] - O[:, oo], dim=-1)
                        e_odd = (
                            _flat_bottom_loss(d_no, torch.full_like(d_no, 2.72), torch.full_like(d_no, 3.12), beta=0.4).mean(dim=-1)
                            + 0.7 * _flat_bottom_loss(d_ho, torch.full_like(d_ho, 1.78), torch.full_like(d_ho, 2.18), beta=0.4).mean(dim=-1)
                        )
                    if e_even is not None and e_odd is not None:
                        tau_p = 0.15
                        e_pair = -tau_p * torch.logsumexp(torch.stack([-e_even / tau_p, -e_odd / tau_p], dim=0), dim=0)
                    else:
                        e_pair = e_even if e_even is not None else e_odd
                    b_sum = b_sum + bw * e_pair
                    w_sum += bw
                l_hb = l_hb + b_sum / max(1e-6, w_sum)
            if bf_i is not None:
                cb_u = F.normalize(CB - CA, dim=-1, eps=1e-6)
                cos_bf = (cb_u[:, bf_i] * cb_u[:, bf_j]).sum(dim=-1)
                l_hb = l_hb + 0.45 * F.relu(0.55 - cos_bf).mean(dim=-1)

        l_macro = torch.zeros(B, device=dev)
        if anc_idx_t is not None and anc_xyz_t is not None:
            l_macro = _macro_fape_loss(CA, anc_idx_t, anc_xyz_t, tol=2.0, clamp_max=10.0)

        l_rama = _rama_energy(phi_param[:, 1:-1], psi_param[:, 1:-1], ss_mid, is_gly, is_pro)

        diff_ca = CA[:, :, None, :] - CA[:, None, :, :]
        dist_ca = torch.sqrt((diff_ca * diff_ca).sum(dim=-1) + 1e-6)
        c_ca = (F.relu(3.65 - dist_ca) ** 2) * tri_mask.float()[None]
        diff_cb = CB[:, :, None, :] - CB[:, None, :, :]
        dist_cb = torch.sqrt((diff_cb * diff_cb).sum(dim=-1) + 1e-6)
        c_cb = (F.relu(3.40 - dist_cb) ** 2) * cb_clash_mask.float()[None]
        bb_no = torch.cat([N, C, O], dim=1)
        diff_bb = bb_no[:, :, None, :] - bb_no[:, None, :, :]
        dist_bb = torch.sqrt((diff_bb * diff_bb).sum(dim=-1) + 1e-6)
        c_bb = (F.relu(2.55 - dist_bb) ** 2) * non_adj3.float()[None]
        l_clash = (c_ca.sum(dim=(1, 2)) + 0.8 * c_cb.sum(dim=(1, 2)) + 1.2 * c_bb.sum(dim=(1, 2))) / L

        ca_center = CA.mean(dim=1, keepdim=True)
        rg = torch.sqrt(((CA - ca_center) ** 2).sum(dim=-1).mean(dim=-1) + 1e-6)
        l_rg = _flat_bottom_loss(rg, torch.full_like(rg, flory_rg * 0.78), torch.full_like(rg, flory_rg * 1.25), beta=1.0)

        l_hydro = torch.zeros(B, device=dev)
        if use_hydrophobic_physics:
            to_center = F.normalize(ca_center.detach() - CA.detach(), dim=-1, eps=1e-6)
            cb_dir = F.normalize(CB - CA, dim=-1, eps=1e-6)
            inward = (cb_dir * to_center).sum(dim=-1)
            l_hydro = -(kd_vec[None, :] * 0.40 * inward).mean(dim=-1)

        if stage == 1:
            w_dist, w_cont, w_macro, w_hb, w_rama = 18.0, 16.0, 6.0, 4.5 * (0.3 + 0.7 * progress), 1.2 + 1.0 * progress
            w_clash, w_rg, w_hyd = 1.5 + 4.5 * progress, 0.6, 0.6
        else:
            w_dist, w_cont, w_macro, w_hb, w_rama = 14.0, 14.0, 4.0, 6.5, 2.2
            w_clash, w_rg, w_hyd = 9.0 + 6.0 * progress, 0.4, 0.5

        tot = (
            w_dist * l_dist_env
            + w_cont * l_contacts
            + w_macro * l_macro
            + w_hb * l_hb
            + w_rama * l_rama
            + w_clash * l_clash
            + w_rg * l_rg
            + w_hyd * l_hydro
        )
        parts = {
            "peptide": torch.zeros(B, device=dev),
            "dist_env": l_dist_env,
            "contacts": l_contacts,
            "macro_fape": l_macro,
            "hbond": l_hb,
            "rama": l_rama,
            "clash": l_clash,
            "rg": l_rg,
            "hydro": l_hydro,
        }
        return tot, parts, (N, CA, C, O, CB)

    opt1 = torch.optim.Adam([phi_param, psi_param], lr=lr_stage1)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=steps_stage1, eta_min=lr_stage1 * 0.2)
    for step in range(steps_stage1):
        opt1.zero_grad()
        tot, _, _ = eval_loss(stage=1, progress=step / max(1, steps_stage1 - 1))
        tot.sum().backward()
        torch.nn.utils.clip_grad_norm_([phi_param, psi_param], 3.0)
        opt1.step()
        sched1.step()

    opt2 = torch.optim.Adam([phi_param, psi_param], lr=lr_stage2)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=steps_stage2, eta_min=lr_stage2 * 0.1)
    for step in range(steps_stage2):
        opt2.zero_grad()
        tot, _, _ = eval_loss(stage=2, progress=step / max(1, steps_stage2 - 1))
        tot.sum().backward()
        torch.nn.utils.clip_grad_norm_([phi_param, psi_param], 2.0)
        opt2.step()
        sched2.step()

    with torch.no_grad():
        final_tot, final_parts, (N, CA, C, O, CB) = eval_loss(stage=2, progress=1.0)
        bb_batch = torch.stack([N, CA, C, O], dim=2).cpu().numpy().astype(np.float64)
        cb_batch = CB.cpu().numpy().astype(np.float64)
        final_tot_np = final_tot.cpu().numpy()
        parts_np = {k: v.cpu().numpy() for k, v in final_parts.items()}

    tm_mat = np.eye(B, dtype=np.float64)
    for a in range(B):
        for b in range(a + 1, B):
            tm_mat[a, b] = tm_mat[b, a] = compute_tm_score(bb_batch[a, :, 1, :], bb_batch[b, :, 1, :])

    def _indep_score(bb_b: np.ndarray, cb_b: np.ndarray, g: Dict[str, float], cons_tm: float) -> float:
        N_b, CA_b, O_b = bb_b[:, 0], bb_b[:, 1], bb_b[:, 3]
        d_no_b = np.linalg.norm(N_b[:, None, :] - O_b[None, :, :], axis=-1)
        sep_b = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
        non_pro = np.array([a != "P" for a in seq])
        nonlocal_hb = float(min(0.6, ((sep_b >= 6) & (d_no_b >= 2.5) & (d_no_b <= 3.4) & non_pro[:, None]).any(axis=1).mean()))
        d_cb_b = np.linalg.norm(cb_b[:, None, :] - cb_b[None, :, :], axis=-1)
        nonlocal_pack = float(min(1.0, ((sep_b >= 6) & (d_cb_b < 8.5)).sum(axis=1).mean() / 4.5))
        phi_b, psi_b = compute_phi_psi(bb_b)
        cf_compat = []
        for i in range(1, L - 1):
            pa_i, pb_i = CF_ALPHA.get(seq[i], 1.0), CF_BETA.get(seq[i], 1.0)
            if -100 <= phi_b[i] <= -35 and -70 <= psi_b[i] <= -10:
                cf_compat.append(pa_i - pb_i)
            elif -175 <= phi_b[i] <= -60 and (psi_b[i] >= 80 or psi_b[i] <= -140):
                cf_compat.append(pb_i - pa_i)
            else:
                cf_compat.append(0.0)
        ss_seq_compat = float(np.mean(cf_compat)) if cf_compat else 0.0
        nbrs_b = ((d_cb_b < 8.5) & (sep_b >= 3)).sum(axis=1)
        ca_c = CA_b.mean(axis=0, keepdims=True)
        to_c = (ca_c - CA_b) / np.maximum(1e-6, np.linalg.norm(ca_c - CA_b, axis=1, keepdims=True))
        cb_d = (cb_b - CA_b) / np.maximum(1e-6, np.linalg.norm(cb_b - CA_b, axis=1, keepdims=True))
        kd_np = np.array([KD_HYDRO.get(a, 0.0) / 4.5 for a in seq])
        hydro_fit = float(np.mean(kd_np * (0.20 * np.tanh(nbrs_b / 8.0) + 0.45 * (cb_d * to_c).sum(axis=1))))
        rg_ratio = g["rg"] / max(1.0, 2.2 * (L ** 0.38))
        rg_pen = max(0.0, rg_ratio - 1.55) + max(0.0, 0.72 - rg_ratio)
        n_restraints = len(belief.sse) + len(belief.beta_pairings) + len(belief.sse_contacts) + len(belief.contacts)
        empty_pen = 3.0 if n_restraints < 2 else 0.0
        prior_bonus = 0.25 if belief.hypothesis_id.upper() == "H1" else 0.0
        return (
            1.6 * g["rama_allowed_frac"]
            + 1.0 * nonlocal_hb
            + 0.8 * nonlocal_pack
            + 1.8 * ss_seq_compat
            + 2.0 * hydro_fit
            + 1.4 * cons_tm
            + prior_bonus
            - 1.2 * g["clash_per_res"]
            - 8.0 * g["peptide_cn_mae"]
            - 1.0 * rg_pen
            - empty_pen
        )

    geoms = [compute_geometry_quality(bb_batch[b], seq) for b in range(B)]
    k_nbr = max(1, (B - 1) // 2)
    within_scores = np.zeros(B)
    indep_scores = np.zeros(B)
    cluster_tms = np.zeros(B)
    for b in range(B):
        others = np.sort([tm_mat[b, j] for j in range(B) if j != b])[::-1]
        cluster_tms[b] = float(np.mean(others[:k_nbr])) if len(others) > 0 else 1.0
        indep = _indep_score(bb_batch[b], cb_batch[b], geoms[b], cluster_tms[b])
        indep_scores[b] = indep
        within_scores[b] = (
            indep
            - float(parts_np["dist_env"][b]) * 4.0
            - float(parts_np["contacts"][b]) * 3.5
            - float(parts_np["hbond"][b]) * 2.5
        )

    best_idx = int(np.argmax(within_scores))
    best_bb = bb_batch[best_idx]
    best_cb = cb_batch[best_idx]
    best_cons_tm = float(cluster_tms[best_idx])

    # Real cluster-aware per-residue iLDDT (identical to se3_solver)
    nbr_order = np.argsort(-tm_mat[best_idx])
    cluster_ids = [int(x) for x in nbr_order if x != best_idx][:k_nbr]
    ca_ref_b = best_bb[:, 1, :]
    d_ref = np.linalg.norm(ca_ref_b[:, None, :] - ca_ref_b[None, :, :], axis=-1)
    mask15 = (d_ref < 15.0) & (np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]) >= 2)
    per_res_ilddt = np.ones(L, dtype=np.float64)
    if cluster_ids:
        acc = np.zeros(L, dtype=np.float64)
        for b in cluster_ids:
            ca_o = bb_batch[b, :, 1, :]
            d_o = np.linalg.norm(ca_o[:, None, :] - ca_o[None, :, :], axis=-1)
            err = np.abs(d_o - d_ref)
            for i in range(L):
                m_i = mask15[i]
                if np.any(m_i):
                    e_i = err[i, m_i]
                    acc[i] += 0.25 * (
                        (e_i < 0.5).mean() + (e_i < 1.0).mean() + (e_i < 2.0).mean() + (e_i < 4.0).mean()
                    )
                else:
                    acc[i] += 1.0
        per_res_ilddt = acc / len(cluster_ids)

    diag = _build_recycling_diagnostics(
        best_bb=best_bb,
        best_cb=best_cb,
        belief=belief,
        dg=dg,
        seq=seq,
        per_res_ilddt=per_res_ilddt,
        geom=geoms[best_idx],
        consensus_tm=best_cons_tm,
    )
    return FoldTrajectoryResult(
        best_bb=best_bb,
        all_bb=bb_batch,
        best_idx=best_idx,
        total_energy=round(float(final_tot_np[best_idx]), 4),
        energy_breakdown={k: round(float(v[best_idx]), 4) for k, v in parts_np.items()},
        geom_quality=geoms[best_idx],
        consensus_tm=round(best_cons_tm, 4),
        per_res_ilddt=np.round(per_res_ilddt, 3),
        restraint_diagnostics=diag,
        composite_rank_score=round(float(indep_scores[best_idx]), 4),
    )
