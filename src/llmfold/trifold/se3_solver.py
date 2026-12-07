"""Batched Differentiable SE(3) Rigid Residue-Gas Folding Engine (AF2 Structure Module Analogue).

Three-stage differentiable architecture (zero pretrained neural networks, zero external DB):
  Stage 0 — Chiral C-alpha Metric Embedding (Stress Optimization from Triangle-Smoothed MDS):
            Optimizes C-alpha positions under undiluted pairwise distance bounds, exact
            alpha/beta virtual bond angles (theta) and signed chiral C-alpha pseudo-dihedrals
            (tau: +50 deg for right-handed alpha-helices, -155 deg for right-handed twisted
            beta-strands), immediately resolving global fold topology & mirror chirality.
  Stage 1 — Global SE(3) Residue-Gas Folding:
            Lifts Stage-0 C-alpha traces into independent rigid backbone frames T_i=(R_i, t_i)
            via 6D continuous rotations (Zhou et al. 2019), jointly optimizing backbone H-bonds
            (alpha & beta ladders), pairwise CA/CB/NO restraints, Ramachandran basins, steric
            exclusion, and hydrophobic burial without torsion-space lever-arm trapping.
  Stage 2 — Stereochemical & H-Bond Precision Polish:
            Tightens Engh-Huber peptide continuity (C-N = 1.329 A, trans omega = 180 deg),
            Ramachandran geometry, directional H-bonds, and zero steric clashes.

Computes multi-start ensemble consensus (unsupervised iLDDT / iPAE) and rich 3D geometric
diagnostics fed back to the LLM in the Recycling loop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from llmfold.eval.metrics import compute_geometry_quality, compute_tm_score
from llmfold.trifold.mj_physics import sequence_levitt_params, sequence_mj_matrix
from llmfold.trifold.schema import FoldBelief
from llmfold.trifold.seq_physics import CF_ALPHA, CF_BETA, KD_HYDRO
from llmfold.trifold.triangle_dg import DistanceGeometryResult, _extract_sse_anchors

# Standard textbook Engh & Huber (1991) analytical L-amino acid backbone frame constants:
# CA=(0,0,0), C=(1.525,0,0), N=(1.458*cos(111.2°), 1.458*sin(111.2°), 0), tetrahedral L-CB (1.521 A)
LOCAL_N = torch.tensor([-0.5273, 1.3593, 0.0000], dtype=torch.float32)
LOCAL_CA = torch.tensor([0.0000, 0.0000, 0.0000], dtype=torch.float32)
LOCAL_C = torch.tensor([1.5250, 0.0000, 0.0000], dtype=torch.float32)
LOCAL_CB = torch.tensor([-0.5330, -0.7740, -1.2030], dtype=torch.float32)


@dataclass
class FoldTrajectoryResult:
    best_bb: np.ndarray                 # (L, 4, 3) [N, CA, C, O]
    all_bb: np.ndarray                  # (B, L, 4, 3)
    best_idx: int
    total_energy: float
    energy_breakdown: Dict[str, float]
    geom_quality: Dict[str, float]
    consensus_tm: float                 # mean pairwise TM-score to top cluster
    per_res_ilddt: np.ndarray           # (L,) unsupervised intrinsic self-consistency [0, 1]
    restraint_diagnostics: Dict[str, Any]
    composite_rank_score: float         # zero-NN physics + self-consistency score (higher is better)


def _rot6d_to_matrix(r6: torch.Tensor) -> torch.Tensor:
    """Convert (..., 6) continuous 6D rotation to proper SO(3) matrices (..., 3, 3)."""
    a1 = r6[..., 0:3]
    a2 = r6[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    dot = (b1 * a2).sum(dim=-1, keepdim=True)
    b2 = F.normalize(a2 - dot * b1, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def _init_frames_from_ca(ca_batch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Initialize SE(3) frames (t, r6) aligned cleanly to a converged (B, L, 3) C-alpha trace.

    For interior residue i:
      e1 points roughly along CA(i) -> CA(i+1) (where C sits),
      e2 points roughly toward CA(i-1) - CA(i) orthogonalized to e1 (where N sits).
    This gives a low-strain initial peptide orientation immediately!
    """
    t = ca_batch.clone()
    v_fwd = torch.zeros_like(ca_batch)
    v_fwd[:, :-1] = ca_batch[:, 1:] - ca_batch[:, :-1]
    v_fwd[:, -1] = v_fwd[:, -2]
    e1 = F.normalize(v_fwd, dim=-1, eps=1e-6)

    v_bwd = torch.zeros_like(ca_batch)
    v_bwd[:, 1:] = ca_batch[:, :-1] - ca_batch[:, 1:]
    v_bwd[:, 0] = -v_fwd[:, 0] + torch.tensor([0.0, 1.0, 0.0], device=ca_batch.device)

    proj = v_bwd - (v_bwd * e1).sum(dim=-1, keepdim=True) * e1
    norm_p = torch.linalg.norm(proj, dim=-1, keepdim=True)
    fb_y = torch.tensor([0.0, 1.0, 0.0], device=ca_batch.device).view(1, 1, 3).expand_as(proj)
    fb_x = torch.tensor([1.0, 0.0, 0.0], device=ca_batch.device).view(1, 1, 3).expand_as(proj)
    fb = torch.where(e1[..., 1:2].abs() > 0.85, fb_x, fb_y)
    fb = fb - (fb * e1).sum(dim=-1, keepdim=True) * e1
    e2 = F.normalize(torch.where(norm_p > 1e-3, proj, fb), dim=-1, eps=1e-6)
    r6 = torch.cat([e1, e2], dim=-1)
    return t, r6


def frames_to_backbone(
    t: torch.Tensor,
    r6: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map batched SE(3) frames (B, L, 3), (B, L, 6) -> (N, CA, C, O, CB, H)."""
    R = _rot6d_to_matrix(r6)
    device = t.device
    loc_n = LOCAL_N.to(device)
    loc_c = LOCAL_C.to(device)
    loc_cb = LOCAL_CB.to(device)

    CA = t
    N = t + torch.einsum("blij,j->bli", R, loc_n)
    C = t + torch.einsum("blij,j->bli", R, loc_c)
    CB = t + torch.einsum("blij,j->bli", R, loc_cb)

    # Exact planar carbonyl oxygen O_i from (CA_i, C_i, N_{i+1})
    u = F.normalize(C[:, :-1] - CA[:, :-1], dim=-1, eps=1e-6)
    v = F.normalize(N[:, 1:] - C[:, :-1], dim=-1, eps=1e-6)
    ey = F.normalize(v - (v * u).sum(dim=-1, keepdim=True) * u, dim=-1, eps=1e-6)
    cos_o = math.cos(math.radians(59.2))
    sin_o = math.sin(math.radians(59.2))
    O_int = C[:, :-1] + 1.231 * (cos_o * u - sin_o * ey)
    O_last = C[:, -1:] + 1.231 * (cos_o * R[:, -1:, :, 0] - sin_o * R[:, -1:, :, 1])
    O = torch.cat([O_int, O_last], dim=1)

    # Exact planar amide hydrogen H_{i+1}
    un = F.normalize(N[:, 1:] - C[:, :-1], dim=-1, eps=1e-6)
    vn = F.normalize(CA[:, 1:] - N[:, 1:], dim=-1, eps=1e-6)
    eyn = F.normalize(vn - (vn * un).sum(dim=-1, keepdim=True) * un, dim=-1, eps=1e-6)
    H_int = N[:, 1:] + 1.01 * (0.5 * un - 0.8660254 * eyn)
    H_first = N[:, :1] - 1.01 * R[:, :1, :, 0]
    H = torch.cat([H_first, H_int], dim=1)

    return N, CA, C, O, CB, H


def _batch_dihedral(p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor) -> torch.Tensor:
    """Differentiable dihedral angle in radians for (B, M, 3) points."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_unit = F.normalize(b1, dim=-1, eps=1e-6)
    v = b0 - (b0 * b1_unit).sum(dim=-1, keepdim=True) * b1_unit
    w = b2 - (b2 * b1_unit).sum(dim=-1, keepdim=True) * b1_unit
    x = (v * w).sum(dim=-1)
    y = (torch.cross(b1_unit, v, dim=-1) * w).sum(dim=-1)
    return torch.atan2(y, x + 1e-8)


def _batch_bond_angle(p0: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor) -> torch.Tensor:
    """Differentiable bond angle at p1 in radians for (B, M, 3)."""
    u = F.normalize(p0 - p1, dim=-1, eps=1e-6)
    v = F.normalize(p2 - p1, dim=-1, eps=1e-6)
    cos_a = (u * v).sum(dim=-1).clamp(-0.9999, 0.9999)
    return torch.acos(cos_a)


def _flat_bottom_loss(d: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, beta: float = 0.8) -> torch.Tensor:
    err = F.relu(lo - d) + F.relu(d - hi)
    return F.smooth_l1_loss(err, torch.zeros_like(err), reduction="none", beta=beta)


def _rama_energy(
    phi: torch.Tensor,
    psi: torch.Tensor,
    ss_code: torch.Tensor,
    is_gly: torch.Tensor,
    is_pro: torch.Tensor,
) -> torch.Tensor:
    def basin_dist2(p0_deg: float, s0_deg: float, sp: float = 1.0, ss: float = 1.0):
        dp = phi - math.radians(p0_deg)
        ds = psi - math.radians(s0_deg)
        return sp * (1.0 - torch.cos(dp)) + ss * (1.0 - torch.cos(ds))

    e_alpha = basin_dist2(-63.0, -43.0, 2.2, 2.2)
    e_beta = basin_dist2(-120.0, 130.0, 1.5, 1.5)
    e_ppii = basin_dist2(-75.0, 145.0, 1.4, 1.4)
    e_lalpha = basin_dist2(60.0, 45.0, 1.8, 1.8) + 0.65
    e_gly_r = basin_dist2(85.0, 0.0, 1.0, 0.8) + 0.15
    e_gly_l = basin_dist2(-85.0, 0.0, 1.0, 0.8) + 0.15

    tau = 0.35
    e_coil_std = -tau * torch.logsumexp(
        torch.stack([-e_alpha / tau, -e_beta / tau, -e_ppii / tau, -e_lalpha / tau], dim=0),
        dim=0,
    )
    e_coil_gly = -tau * torch.logsumexp(
        torch.stack([-e_alpha / tau, -e_beta / tau, -e_gly_r / tau, -e_gly_l / tau], dim=0),
        dim=0,
    )
    e_coil = torch.where(is_gly[None, :], e_coil_gly, e_coil_std)

    e_total = torch.where(
        ss_code[None, :] == 1,
        e_alpha,
        torch.where(ss_code[None, :] == 2, e_beta, e_coil),
    )
    e_pro = 2.5 * (1.0 - torch.cos(phi - math.radians(-63.0)))
    e_total = e_total + torch.where(is_pro[None, :], e_pro, torch.zeros_like(e_pro))
    return e_total.mean(dim=-1)


def _macro_fape_loss(
    ca: torch.Tensor,
    anc_idx: torch.Tensor,
    anc_xyz: torch.Tensor,
    tol: float = 2.0,
    clamp_max: float = 10.0,
) -> torch.Tensor:
    """Chiral SE(3)-invariant Macro-FAPE loss aligning predicted SSE anchors to coarse LLM 3D layout.

    Computes detached proper SO(3) Kabsch superposition (det(R) = +1, strictly chiral!)
    per batch element, then applies a flat-bottom clamped Huber loss (like AlphaFold 2 FAPE)
    so macro-scale SSE face, crossing angle, and global handedness are preserved without
    overfitting noisy coarse LLM coordinates.
    """
    B = ca.shape[0]
    pred_anc = ca[:, anc_idx, :]  # (B, M, 3)
    ref = anc_xyz.unsqueeze(0).expand(B, -1, -1)  # (B, M, 3)

    with torch.no_grad():
        mu_p = pred_anc.mean(dim=1, keepdim=True)
        mu_r = ref.mean(dim=1, keepdim=True)
        pc = pred_anc - mu_p
        rc = ref - mu_r
        # H = rc^T pc -> R = U diag(1,1,d) V^T aligns pc -> rc
        H = torch.einsum("bmi,bmj->bij", rc, pc)
        U, _, Vh = torch.linalg.svd(H)
        det = torch.linalg.det(U @ Vh)
        D = torch.eye(3, device=ca.device, dtype=ca.dtype).unsqueeze(0).repeat(B, 1, 1)
        D[:, 2, 2] = torch.where(det < 0, -1.0, 1.0)
        R = U @ D @ Vh  # (B, 3, 3), det=+1
        # Map ref into pred's frame: ref_in_pred = (ref - mu_r) @ R + mu_p (since R aligns pc->rc, R^T aligns rc->pc)
        ref_in_pred = torch.einsum("bmi,bji->bmj", rc, R) + mu_p

    dists = torch.linalg.norm(pred_anc - ref_in_pred, dim=-1)  # (B, M)
    err = F.relu(dists - tol).clamp(max=clamp_max)
    return F.smooth_l1_loss(err, torch.zeros_like(err), reduction="none", beta=1.0).mean(dim=-1)


def _stage0_ca_chiral_embedding(
    ca_init: torch.Tensor,
    L_sm: torch.Tensor,
    U_sm: torch.Tensor,
    W_sm: torch.Tensor,
    ss_full: np.ndarray,
    beta_pair_quads: List[Tuple[int, int, int, int, str]],
    flory_rg: float,
    anc_idx: Optional[torch.Tensor] = None,
    anc_xyz: Optional[torch.Tensor] = None,
    steps: int = 240,
    lr: float = 0.18,
) -> torch.Tensor:
    """Stage 0: Fast chiral C-alpha stress optimization before lifting to SE(3) frames.

    Eliminates MDS unrestrained-pair distortion and locks in right-handed alpha-helix
    chirality (tau ≈ +50 deg), extended right-handed twisted beta-strands (tau ≈ -155 deg),
    and right-handed beta-sheet twist (Chothia 1973)!
    """
    dev = ca_init.device
    B, L, _ = ca_init.shape
    ca = torch.nn.Parameter(ca_init.clone())

    tri_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=dev), diagonal=2)
    explicit_mask = (W_sm > 0) & tri_mask
    # Restrained pair indices for undiluted gradient computation!
    exp_i, exp_j = torch.where(explicit_mask)
    exp_lo = L_sm[exp_i, exp_j]
    exp_hi = U_sm[exp_i, exp_j]
    exp_w = W_sm[exp_i, exp_j]
    exp_w_sum = exp_w.sum().clamp_min(1.0)

    # Triangle-smoothed indirect bounds (only where smoothing tightened U_sm below trivial cap)
    # Exclude explicit pairs to avoid double counting
    indirect_mask = (~explicit_mask) & tri_mask & (U_sm < flory_rg * 3.1)
    ind_i, ind_j = torch.where(indirect_mask)
    ind_lo = L_sm[ind_i, ind_j]
    ind_hi = U_sm[ind_i, ind_j]

    # Secondary structure masks for CA virtual bond angles theta(i) and chiral pseudo-dihedrals tau(i)
    # theta at i in 1..L-2 uses (i-1, i, i+1)
    ss_t = torch.tensor(ss_full, dtype=torch.long, device=dev)
    helix_ang_mask = (ss_t[:-2] == 1) & (ss_t[1:-1] == 1) & (ss_t[2:] == 1)
    strand_ang_mask = (ss_t[:-2] == 2) & (ss_t[1:-1] == 2) & (ss_t[2:] == 2)

    # tau at i in 1..L-3 uses (i-1, i, i+1, i+2)
    helix_tau_mask = (ss_t[:-3] == 1) & (ss_t[1:-2] == 1) & (ss_t[2:-1] == 1) & (ss_t[3:] == 1)
    strand_tau_mask = (ss_t[:-3] == 2) & (ss_t[1:-2] == 2) & (ss_t[2:-1] == 2) & (ss_t[3:] == 2)

    # Beta-sheet right-handed twist quadruples: (i, i+1, j_next, j) where (i,j) and (i+1, j_next) are paired
    bp_q = (
        torch.tensor([[q[0], q[1], q[2], q[3]] for q in beta_pair_quads], dtype=torch.long, device=dev)
        if beta_pair_quads
        else None
    )

    opt = torch.optim.Adam([ca], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)

    for step in range(steps):
        opt.zero_grad()
        prog = step / max(1, steps - 1)

        # 1. Exact sequential CA-CA bond length (~3.80 A)
        d_seq = torch.linalg.norm(ca[:, 1:] - ca[:, :-1], dim=-1)
        l_seq = ((d_seq - 3.805) ** 2).mean(dim=-1)

        # 2. Undiluted explicit pairwise distance restraints!
        l_exp = torch.zeros(B, device=dev)
        if len(exp_i) > 0:
            d_exp = torch.linalg.norm(ca[:, exp_i] - ca[:, exp_j], dim=-1)
            l_exp = (_flat_bottom_loss(d_exp, exp_lo[None], exp_hi[None], beta=0.8) * exp_w[None]).sum(dim=-1) / exp_w_sum

        # 3. Soft triangle-smoothed indirect metric envelope (zero penalty inside [L_sm, U_sm]!)
        l_ind = torch.zeros(B, device=dev)
        if len(ind_i) > 0:
            d_ind = torch.linalg.norm(ca[:, ind_i] - ca[:, ind_j], dim=-1)
            l_ind = _flat_bottom_loss(d_ind, ind_lo[None], ind_hi[None], beta=1.5).mean(dim=-1)

        # 4. Virtual CA bond angles & SIGNED chiral pseudo-dihedrals (breaks mirror ambiguity!)
        theta = _batch_bond_angle(ca[:, :-2], ca[:, 1:-1], ca[:, 2:])
        l_ang = torch.zeros(B, device=dev)
        if helix_ang_mask.any():
            # Ideal alpha-helix CA-CA-CA angle = 90 deg (1.57 rad)
            l_ang = l_ang + ((theta[:, helix_ang_mask] - math.radians(90.0)) ** 2).mean(dim=-1)
        if strand_ang_mask.any():
            # Ideal beta-strand CA-CA-CA angle = 123 deg (2.15 rad)
            l_ang = l_ang + ((theta[:, strand_ang_mask] - math.radians(123.0)) ** 2).mean(dim=-1)
        # Physical angle bounds for all residues [75 deg, 155 deg]
        l_ang = l_ang + 0.5 * (
            F.relu(math.radians(75.0) - theta) ** 2 + F.relu(theta - math.radians(155.0)) ** 2
        ).mean(dim=-1)

        tau = _batch_dihedral(ca[:, :-3], ca[:, 1:-2], ca[:, 2:-1], ca[:, 3:])
        l_tau = torch.zeros(B, device=dev)
        if helix_tau_mask.any():
            # Right-handed alpha-helix: tau = +50 deg (LEFT-handed is -50 deg!)
            l_tau = l_tau + (1.0 - torch.cos(tau[:, helix_tau_mask] - math.radians(50.0))).mean(dim=-1) * 2.5
        if strand_tau_mask.any():
            # Right-handed twisted beta-strand: tau ≈ -155 deg (i.e. +205 deg)
            l_tau = l_tau + (1.0 - torch.cos(tau[:, strand_tau_mask] - math.radians(-155.0))).mean(dim=-1) * 1.2

        # Right-handed beta-sheet twist (Chothia 1973):
        # For paired strand ladder (i -> i+1) paired with (j -> j_next), dihedral(i, i+1, j_next, j) ≈ -20 deg
        if bp_q is not None:
            sheet_tw = _batch_dihedral(
                ca[:, bp_q[:, 0]], ca[:, bp_q[:, 1]], ca[:, bp_q[:, 2]], ca[:, bp_q[:, 3]]
            )
            # Gentle right-handed sheet twist bias (~ -18 deg for antiparallel / +18 deg depending on vector order)
            # Keep soft so real sheet geometry dominates while breaking exact flat mirror symmetry
            l_tau = l_tau + 0.35 * (1.0 - torch.cos(sheet_tw - math.radians(-18.0))).mean(dim=-1)

        # 5. All-pairs CA steric clash repulsion (d_CA >= 3.70 A for |i-j| >= 2)
        diff = ca[:, :, None, :] - ca[:, None, :, :]
        dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-6)
        l_clash = ((F.relu(3.75 - dist) ** 2) * tri_mask.float()[None]).sum(dim=(1, 2)) / L

        # 6. Soft Flory Rg compactness + Macro-FAPE chiral SSE anchor guidance
        center = ca.mean(dim=1, keepdim=True)
        rg = torch.sqrt(((ca - center) ** 2).sum(dim=-1).mean(dim=-1) + 1e-6)
        l_rg = _flat_bottom_loss(rg, torch.full_like(rg, flory_rg * 0.75), torch.full_like(rg, flory_rg * 1.25), beta=1.0)

        l_macro = torch.zeros(B, device=dev)
        if anc_idx is not None and anc_xyz is not None and len(anc_idx) >= 4:
            l_macro = _macro_fape_loss(ca, anc_idx, anc_xyz, tol=1.8, clamp_max=10.0)

        loss = (
            15.0 * l_seq
            + 20.0 * l_exp
            + 3.0 * l_ind
            + 8.0 * l_macro
            + 6.0 * l_ang
            + (4.0 + 4.0 * prog) * l_tau
            + (2.0 + 6.0 * prog) * l_clash
            + 0.8 * l_rg
        )
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_([ca], 10.0)
        opt.step()
        sched.step()

    return ca.detach()


def solve_se3_residue_gas(
    belief: FoldBelief,
    dg: DistanceGeometryResult,
    seq: str,
    steps_stage0: int = 240,
    steps_stage1: int = 240,
    steps_stage2: int = 200,
    lr_stage0: float = 0.18,
    lr_stage1: float = 0.06,
    lr_stage2: float = 0.02,
    use_hydrophobic_physics: bool = True,
    use_mj96: bool = True,
    use_hbond_orient: bool = True,
    use_stage0_chiral: bool = True,
    use_macro_fape: bool = False,
    device: str = "cpu",
) -> FoldTrajectoryResult:
    """Run Stage 0 (Chiral CA Embedding) -> Stage 1 (SE3 Gas) -> Stage 2 (Polish)."""
    dev = torch.device(device)
    L = len(seq)
    B = len(dg.mds_coords)
    ca_mds = torch.tensor(np.stack(dg.mds_coords, axis=0), dtype=torch.float32, device=dev)

    L_sm = torch.tensor(dg.L_smooth, dtype=torch.float32, device=dev)
    U_sm = torch.tensor(dg.U_smooth, dtype=torch.float32, device=dev)
    W_sm = torch.tensor(dg.pair_weights, dtype=torch.float32, device=dev)
    flory_rg = 2.2 * (L ** 0.38) * float(belief.rg_scale)

    # Secondary structure array & helix H-bonds (exclude Proline as amide donor — no amide H!)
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

    # Beta-sheet H-bond ladders with PARITY-FREE (even vs odd) automatic selection!
    # In a multi-strand sheet (e.g. E2-E1-E4), middle strand E1 uses one parity (even) for E2
    # and the opposite parity (odd) for E4. Hardcoding k%2==0 rips middle strands in half!
    # Storing (even_bonds, odd_bonds, weight) per BetaPairing lets each pairing auto-select
    # the physically compatible H-bond face via min(E_even, E_odd)!
    beta_pairing_groups: List[Tuple[List[Tuple[int, int]], List[Tuple[int, int]], float]] = []
    beta_pair_quads: List[Tuple[int, int, int, int, str]] = []
    for bp in belief.beta_pairings:
        w = float(bp.confidence)
        even_b: List[Tuple[int, int]] = []
        odd_b: List[Tuple[int, int]] = []
        for k, (i1, j1) in enumerate(bp.pairs):
            i0, j0 = i1 - 1, j1 - 1
            target_list = even_b if (k % 2 == 0) else odd_b
            if bp.orientation == "antiparallel":
                if seq[j0] != "P":
                    target_list.append((j0, i0))
                if seq[i0] != "P":
                    target_list.append((i0, j0))
            else:
                if j0 + 1 < L and seq[j0 + 1] != "P":
                    target_list.append((j0 + 1, i0))
                if j0 - 1 >= 0 and seq[i0] != "P":
                    target_list.append((i0, j0 - 1))
        if even_b or odd_b:
            beta_pairing_groups.append((even_b, odd_b, w))
        for k in range(len(bp.pairs) - 1):
            ia, ja = bp.pairs[k][0] - 1, bp.pairs[k][1] - 1
            ib, jb = bp.pairs[k + 1][0] - 1, bp.pairs[k + 1][1] - 1
            beta_pair_quads.append((ia, ib, jb, ja, bp.orientation))

    # Extract optional macro-scale chiral SSE anchors for Macro-FAPE
    anc_idx_t = None
    anc_xyz_t = None
    if use_macro_fape:
        anc_idxs_l, anc_pts_l = _extract_sse_anchors(belief)
        if len(anc_idxs_l) >= 4:
            anc_idx_t = torch.tensor(anc_idxs_l, dtype=torch.long, device=dev)
            anc_xyz_t = torch.tensor(anc_pts_l, dtype=torch.float32, device=dev)

    # Beta-sheet co-facial CB pairs (paired residues on adjacent strands have parallel CB vectors!)
    beta_cofacial_i: List[int] = []
    beta_cofacial_j: List[int] = []
    for bp in belief.beta_pairings:
        for i1, j1 in bp.pairs:
            i0, j0 = i1 - 1, j1 - 1
            if seq[i0] != "G" and seq[j0] != "G":
                beta_cofacial_i.append(i0)
                beta_cofacial_j.append(j0)
    bf_i = torch.tensor(beta_cofacial_i, dtype=torch.long, device=dev) if beta_cofacial_i else None
    bf_j = torch.tensor(beta_cofacial_j, dtype=torch.long, device=dev) if beta_cofacial_j else None

    # Stage 0: Chiral CA Embedding!
    if use_stage0_chiral and steps_stage0 > 0:
        ca_stage0 = _stage0_ca_chiral_embedding(
            ca_mds,
            L_sm=L_sm,
            U_sm=U_sm,
            W_sm=W_sm,
            ss_full=ss_full,
            beta_pair_quads=beta_pair_quads,
            flory_rg=flory_rg,
            anc_idx=anc_idx_t,
            anc_xyz=anc_xyz_t,
            steps=steps_stage0,
            lr=lr_stage0,
        )
    else:
        ca_stage0 = ca_mds

    # Initialize SE(3) frames directly from converged Stage-0 CA traces
    t_init, r6_init = _init_frames_from_ca(ca_stage0)
    t_param = torch.nn.Parameter(t_init.clone())
    r6_param = torch.nn.Parameter(r6_init.clone())

    # Undiluted explicit & indirect distance restraint index sets
    tri_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=dev), diagonal=2)
    explicit_mask = (W_sm > 0) & tri_mask
    exp_i, exp_j = torch.where(explicit_mask)
    exp_lo = L_sm[exp_i, exp_j]
    exp_hi = U_sm[exp_i, exp_j]
    exp_w = W_sm[exp_i, exp_j]
    exp_w_sum = exp_w.sum().clamp_min(1.0)

    indirect_mask = (~explicit_mask) & tri_mask & (U_sm < flory_rg * 3.1)
    ind_i, ind_j = torch.where(indirect_mask)
    ind_lo = L_sm[ind_i, ind_j]
    ind_hi = U_sm[ind_i, ind_j]

    ss_mid = torch.tensor(ss_full[1:-1], dtype=torch.long, device=dev)
    is_gly = torch.tensor([a == "G" for a in seq[1:-1]], dtype=torch.bool, device=dev)
    is_pro = torch.tensor([a == "P" for a in seq[1:-1]], dtype=torch.bool, device=dev)

    # Explicit atom-specific contacts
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

    # Levitt (1976) virtual side-chain centroid parameters & Miyazawa-Jernigan (1996) contact energy matrix
    sc_dist_np, sc_rad_np = sequence_levitt_params(seq)
    sc_dist_t = torch.tensor(sc_dist_np, dtype=torch.float32, device=dev)
    sc_rad_t = torch.tensor(sc_rad_np, dtype=torch.float32, device=dev)
    # Pairwise minimum side-chain VdW distance (0.82 soft scaling for coarse centroid)
    sc_rmin = 0.82 * (sc_rad_t[:, None] + sc_rad_t[None, :])
    sc_non_adj = torch.triu(torch.ones((L, L), dtype=torch.bool, device=dev), diagonal=3) & (
        has_cb[:, None] & has_cb[None, :]
    )
    mj_mat_np = sequence_mj_matrix(seq, specific=True)
    mj_mat_t = torch.tensor(mj_mat_np, dtype=torch.float32, device=dev)
    non_local_mj = torch.triu(torch.ones((L, L), dtype=torch.bool, device=dev), diagonal=4)

    res_id3 = torch.arange(L, device=dev).repeat(3)
    non_adj3 = torch.triu((res_id3[:, None] - res_id3[None, :]).abs() >= 2, diagonal=1)

    def compute_losses(stage: int, progress: float) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        N, CA, C, O, CB, H = frames_to_backbone(t_param, r6_param)

        # 1. Peptide chain continuity & trans-omega geometry
        d_cn = torch.linalg.norm(C[:, :-1] - N[:, 1:], dim=-1)
        d_can = torch.linalg.norm(CA[:, :-1] - N[:, 1:], dim=-1)
        d_cca = torch.linalg.norm(C[:, :-1] - CA[:, 1:], dim=-1)
        d_caca = torch.linalg.norm(CA[:, :-1] - CA[:, 1:], dim=-1)
        omega = _batch_dihedral(CA[:, :-1], C[:, :-1], N[:, 1:], CA[:, 1:])

        l_pep = (
            ((d_cn - 1.329) ** 2).mean(dim=-1) * 14.0
            + ((d_can - 2.433) ** 2).mean(dim=-1) * 5.0
            + ((d_cca - 2.466) ** 2).mean(dim=-1) * 5.0
            + ((d_caca - 3.805) ** 2).mean(dim=-1) * 3.0
            + (1.0 + torch.cos(omega)).mean(dim=-1) * 3.0
        )

        # 2. Undiluted pairwise CA distance bounds (explicit + triangle-smoothed envelope)
        l_dist_exp = torch.zeros(B, device=dev)
        if len(exp_i) > 0:
            d_exp = torch.linalg.norm(CA[:, exp_i] - CA[:, exp_j], dim=-1)
            l_dist_exp = (_flat_bottom_loss(d_exp, exp_lo[None], exp_hi[None], beta=0.7) * exp_w[None]).sum(dim=-1) / exp_w_sum
        l_dist_ind = torch.zeros(B, device=dev)
        if len(ind_i) > 0:
            d_ind = torch.linalg.norm(CA[:, ind_i] - CA[:, ind_j], dim=-1)
            l_dist_ind = _flat_bottom_loss(d_ind, ind_lo[None], ind_hi[None], beta=1.5).mean(dim=-1)
        l_dist_env = l_dist_exp + 0.25 * l_dist_ind

        # Explicit atom-level contacts (undiluted!)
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

        # 3. Backbone Hydrogen Bonds + Co-facial Beta-Sheet CB Pleating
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
                    e_even = None
                    e_odd = None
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
                        # Smooth soft-minimum between even and odd H-bond parities -> zero middle-strand tearing!
                        tau_p = 0.15
                        e_pair = -tau_p * torch.logsumexp(torch.stack([-e_even / tau_p, -e_odd / tau_p], dim=0), dim=0)
                    else:
                        e_pair = e_even if e_even is not None else e_odd
                    b_sum = b_sum + bw * e_pair
                    w_sum += bw
                l_hb = l_hb + b_sum / max(1e-6, w_sum)
            if bf_i is not None:
                # Paired beta-sheet residues have co-facial CB vectors (cos > 0.5) -> eliminates upside-down strands!
                cb_u = F.normalize(CB - CA, dim=-1, eps=1e-6)
                cos_bf = (cb_u[:, bf_i] * cb_u[:, bf_j]).sum(dim=-1)
                l_hb = l_hb + 0.45 * F.relu(0.55 - cos_bf).mean(dim=-1)

        # 3b. Macro-FAPE chiral SSE anchor guidance (prevents face/diagonal flips without overfitting!)
        l_macro = torch.zeros(B, device=dev)
        if anc_idx_t is not None and anc_xyz_t is not None:
            l_macro = _macro_fape_loss(CA, anc_idx_t, anc_xyz_t, tol=2.0, clamp_max=10.0)

        # 4. Ramachandran dihedral energy
        phi = _batch_dihedral(C[:, :-2], N[:, 1:-1], CA[:, 1:-1], C[:, 1:-1])
        psi = _batch_dihedral(N[:, 1:-1], CA[:, 1:-1], C[:, 1:-1], N[:, 2:])
        l_rama = _rama_energy(phi, psi, ss_mid, is_gly, is_pro)

        # 5. Steric clashes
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

        # Levitt (1976) virtual side-chain centroid packing (bulky side chains prevent hollow-barrel collapse!)
        cb_dir_unit = F.normalize(CB - CA, dim=-1, eps=1e-6)
        SC = CA + sc_dist_t[None, :, None] * cb_dir_unit
        diff_sc = SC[:, :, None, :] - SC[:, None, :, :]
        dist_sc = torch.sqrt((diff_sc * diff_sc).sum(dim=-1) + 1e-6)
        c_sc = (F.relu(sc_rmin[None] - dist_sc) ** 2) * sc_non_adj.float()[None]

        l_clash = (
            c_ca.sum(dim=(1, 2))
            + 0.8 * c_cb.sum(dim=(1, 2))
            + 1.2 * c_bb.sum(dim=(1, 2))
            + (0.35 * c_sc.sum(dim=(1, 2)) if use_mj96 else 0.0)
        ) / L

        # 6. Compactness & Classical Hydrophobic Burial + Miyazawa-Jernigan (1996) Contact Potential
        ca_center = CA.mean(dim=1, keepdim=True)
        rg = torch.sqrt(((CA - ca_center) ** 2).sum(dim=-1).mean(dim=-1) + 1e-6)
        l_rg = _flat_bottom_loss(rg, torch.full_like(rg, flory_rg * 0.78), torch.full_like(rg, flory_rg * 1.25), beta=1.0)

        l_hydro = torch.zeros(B, device=dev)
        if use_hydrophobic_physics:
            to_center = F.normalize(ca_center.detach() - CA.detach(), dim=-1, eps=1e-6)
            inward = (cb_dir_unit * to_center).sum(dim=-1)
            l_hydro = -(kd_vec[None, :] * 0.35 * inward).mean(dim=-1)
            if use_mj96:
                # Smooth MJ96 contact energy over side-chain centroids (cutoff ~ 6.8 A)
                contact_prob = torch.sigmoid((6.8 - dist_sc) * 1.2) * non_local_mj.float()[None]
                l_mj = (contact_prob * mj_mat_t[None]).sum(dim=(1, 2)) / L
                l_hydro = l_hydro + 0.15 * l_mj

        if stage == 1:
            w_pep = 2.0 + 5.0 * progress
            w_dist = 18.0
            w_cont = 16.0
            w_macro = 6.0
            w_hb = 4.5 * (0.3 + 0.7 * progress)
            w_rama = 1.2 + 1.0 * progress
            w_clash = 1.5 + 4.5 * progress
            w_rg = 0.6
            w_hyd = 0.6
        else:
            w_pep = 14.0 + 10.0 * progress
            w_dist = 14.0
            w_cont = 14.0
            w_macro = 4.0
            w_hb = 6.5
            w_rama = 2.2
            w_clash = 9.0 + 6.0 * progress
            w_rg = 0.4
            w_hyd = 0.5

        total = (
            w_pep * l_pep
            + w_dist * l_dist_env
            + w_cont * l_contacts
            + w_macro * l_macro
            + w_hb * l_hb
            + w_rama * l_rama
            + w_clash * l_clash
            + w_rg * l_rg
            + w_hyd * l_hydro
        )
        parts = {
            "peptide": l_pep,
            "dist_env": l_dist_env,
            "contacts": l_contacts,
            "macro_fape": l_macro,
            "hbond": l_hb,
            "rama": l_rama,
            "clash": l_clash,
            "rg": l_rg,
            "hydro": l_hydro,
        }
        return total, parts

    # Stage 1
    opt1 = torch.optim.Adam([t_param, r6_param], lr=lr_stage1)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=steps_stage1, eta_min=lr_stage1 * 0.2)
    for step in range(steps_stage1):
        opt1.zero_grad()
        tot, _ = compute_losses(stage=1, progress=step / max(1, steps_stage1 - 1))
        tot.sum().backward()
        torch.nn.utils.clip_grad_norm_([t_param, r6_param], 10.0)
        opt1.step()
        sched1.step()

    # Stage 2
    opt2 = torch.optim.Adam([t_param, r6_param], lr=lr_stage2)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=steps_stage2, eta_min=lr_stage2 * 0.08)
    for step in range(steps_stage2):
        opt2.zero_grad()
        tot, _ = compute_losses(stage=2, progress=step / max(1, steps_stage2 - 1))
        tot.sum().backward()
        torch.nn.utils.clip_grad_norm_([t_param, r6_param], 5.0)
        opt2.step()
        sched2.step()

    with torch.no_grad():
        final_tot, final_parts = compute_losses(stage=2, progress=1.0)
        N, CA, C, O, CB, H = frames_to_backbone(t_param, r6_param)
        bb_batch = torch.stack([N, CA, C, O], dim=2).cpu().numpy().astype(np.float64)
        cb_batch = CB.cpu().numpy().astype(np.float64)
        final_tot_np = final_tot.cpu().numpy()
        parts_np = {k: v.cpu().numpy() for k, v in final_parts.items()}

    # Pairwise TM-score ensemble consensus (cluster-aware: top half nearest neighbors so mirror seeds don't cancel!)
    tm_mat = np.eye(B, dtype=np.float64)
    for a in range(B):
        for b in range(a + 1, B):
            tm_ab = compute_tm_score(bb_batch[a, :, 1, :], bb_batch[b, :, 1, :])
            tm_mat[a, b] = tm_mat[b, a] = tm_ab

    # Compute hypothesis-independent physical quality + sequence-structure compatibility + consensus score
    # Unbiased between alpha-helices and beta-sheets (NO free local i->i+4 helix H-bond inflation!)
    from llmfold.eval.metrics import compute_phi_psi as _eval_phi_psi

    def _hypothesis_independent_score(bb_b: np.ndarray, cb_b: np.ndarray, g: Dict[str, float], cons_tm: float) -> float:
        N_b, CA_b, O_b = bb_b[:, 0], bb_b[:, 1], bb_b[:, 3]
        d_no_b = np.linalg.norm(N_b[:, None, :] - O_b[None, :, :], axis=-1)
        sep_b = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
        non_pro = np.array([a != "P" for a in seq])
        # Non-local tertiary H-bonds & CB contacts (|i-j| >= 6) — ZERO fake local-helix inflation!
        nonlocal_hb = float(min(0.6, ((sep_b >= 6) & (d_no_b >= 2.5) & (d_no_b <= 3.4) & non_pro[:, None]).any(axis=1).mean()))
        d_cb_b = np.linalg.norm(cb_b[:, None, :] - cb_b[None, :, :], axis=-1)
        nonlocal_pack = float(min(1.0, ((sep_b >= 6) & (d_cb_b < 8.5)).sum(axis=1).mean() / 4.5))

        # Classical Chou-Fasman (1978) sequence-to-structure (phi, psi) compatibility!
        # Penalizes hallucinating helices on beta-strand sequences and vice versa!
        phi_b, psi_b = _eval_phi_psi(bb_b)
        cf_compat = []
        for i in range(1, L - 1):
            pa_i = CF_ALPHA.get(seq[i], 1.0)
            pb_i = CF_BETA.get(seq[i], 1.0)
            if -100 <= phi_b[i] <= -35 and -70 <= psi_b[i] <= -10:
                cf_compat.append(pa_i - pb_i)  # positive if sequence favors helix
            elif -175 <= phi_b[i] <= -60 and (psi_b[i] >= 80 or psi_b[i] <= -140):
                cf_compat.append(pb_i - pa_i)  # positive if sequence favors strand
            else:
                cf_compat.append(0.0)
        ss_seq_compat = float(np.mean(cf_compat)) if cf_compat else 0.0

        # Realized hydrophobic core burial & inward CB orientation
        nbrs_b = ((d_cb_b < 8.5) & (sep_b >= 3)).sum(axis=1)
        ca_c = CA_b.mean(axis=0, keepdims=True)
        to_c = (ca_c - CA_b) / np.maximum(1e-6, np.linalg.norm(ca_c - CA_b, axis=1, keepdims=True))
        cb_d = (cb_b - CA_b) / np.maximum(1e-6, np.linalg.norm(cb_b - CA_b, axis=1, keepdims=True))
        inw = (cb_d * to_c).sum(axis=1)
        kd_np = np.array([KD_HYDRO.get(a, 0.0) / 4.5 for a in seq])
        hydro_fit = float(np.mean(kd_np * (0.20 * np.tanh(nbrs_b / 8.0) + 0.45 * inw)))

        # Compactness relative to Flory Rg
        flory_base = 2.2 * (L ** 0.38)
        rg_ratio = g["rg"] / max(1.0, flory_base)
        rg_pen = max(0.0, rg_ratio - 1.55) + max(0.0, 0.72 - rg_ratio)
        n_restraints = len(belief.sse) + len(belief.beta_pairings) + len(belief.sse_contacts) + len(belief.contacts)
        empty_pen = 3.0 if n_restraints < 2 else 0.0
        # Gentle tie-breaker for LLM primary hypothesis H1 (unless alternative clearly wins on physics)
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
    # Within-hypothesis selection balances physical score + restraint satisfaction
    within_scores = np.zeros(B, dtype=np.float64)
    indep_scores = np.zeros(B, dtype=np.float64)
    k_nbr = max(1, (B - 1) // 2)
    cluster_tms = np.zeros(B, dtype=np.float64)
    for b in range(B):
        others = np.sort([tm_mat[b, j] for j in range(B) if j != b])[::-1]
        cluster_tms[b] = float(np.mean(others[:k_nbr])) if len(others) > 0 else 1.0
        g = geoms[b]
        indep = _hypothesis_independent_score(bb_batch[b], cb_batch[b], g, cluster_tms[b])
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
    cross_hyp_rank_score = float(indep_scores[best_idx])

    # Unsupervised per-residue iLDDT over same-cluster nearest neighbors of best_idx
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

    restraint_diag = _build_recycling_diagnostics(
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
        restraint_diagnostics=restraint_diag,
        composite_rank_score=round(cross_hyp_rank_score, 4),
    )


def _build_recycling_diagnostics(
    best_bb: np.ndarray,
    best_cb: np.ndarray,
    belief: FoldBelief,
    dg: DistanceGeometryResult,
    seq: str,
    per_res_ilddt: np.ndarray,
    geom: Dict[str, float],
    consensus_tm: float,
) -> Dict[str, Any]:
    """Compute concise, quantitative 3D structural feedback for LLM Recycling."""
    L = len(seq)
    N, CA, C, O = best_bb[:, 0], best_bb[:, 1], best_bb[:, 2], best_bb[:, 3]
    d_ca = np.linalg.norm(CA[:, None, :] - CA[None, :, :], axis=-1)
    d_cb = np.linalg.norm(best_cb[:, None, :] - best_cb[None, :, :], axis=-1)
    d_no = np.linalg.norm(N[:, None, :] - O[None, :, :], axis=-1)

    violated_contacts = []
    for c in belief.contacts:
        i0, j0 = c.i - 1, c.j - 1
        actual = float(d_ca[i0, j0] if c.atom == "CA" else (d_cb[i0, j0] if c.atom == "CB" else d_no[i0, j0]))
        viol = max(0.0, c.d_min - actual, actual - c.d_max)
        if viol > 0.8:
            violated_contacts.append(
                {
                    "pair": f"{seq[i0]}{c.i}-{seq[j0]}{c.j}({c.atom})",
                    "target": [round(c.d_min, 1), round(c.d_max, 1)],
                    "actual": round(actual, 2),
                    "viol_A": round(viol, 2),
                }
            )
    violated_contacts.sort(key=lambda x: -x["viol_A"])

    beta_diag = []
    for bp in belief.beta_pairings:
        ca_ds = [float(d_ca[i - 1, j - 1]) for i, j in bp.pairs]
        # Evaluate BOTH parities and report the satisfied H-bond face (matching parity-free optimizer!)
        best_ok, best_tot = 0, 0
        for parity in (0, 1):
            hb_ok, hb_tot = 0, 0
            for k, (i, j) in enumerate(bp.pairs):
                if k % 2 != parity:
                    continue
                i0, j0 = i - 1, j - 1
                cands = []
                if bp.orientation == "antiparallel":
                    if seq[j0] != "P":
                        cands.append(float(d_no[j0, i0]))
                    if seq[i0] != "P":
                        cands.append(float(d_no[i0, j0]))
                else:
                    if j0 + 1 < L and seq[j0 + 1] != "P":
                        cands.append(float(d_no[j0 + 1, i0]))
                    if j0 - 1 >= 0 and seq[i0] != "P":
                        cands.append(float(d_no[i0, j0 - 1]))
                for d_val in cands:
                    hb_tot += 1
                    if d_val < 3.4:
                        hb_ok += 1
            if hb_ok > best_ok or (hb_ok == best_ok and hb_tot > best_tot):
                best_ok, best_tot = hb_ok, hb_tot
        beta_diag.append(
            {
                "sheets": f"{bp.strand1}-{bp.strand2}({bp.orientation})",
                "mean_ca_dist": round(float(np.mean(ca_ds)), 2) if ca_ds else 0.0,
                "hbond_sat": f"{best_ok}/{best_tot}",
            }
        )

    sse_realized = []
    for a in range(len(belief.sse)):
        for b in range(a + 1, len(belief.sse)):
            e1, e2 = belief.sse[a], belief.sse[b]
            m1 = CA[e1.start - 1 : e1.end].mean(axis=0)
            m2 = CA[e2.start - 1 : e2.end].mean(axis=0)
            dist_mid = float(np.linalg.norm(m1 - m2))
            if dist_mid < 14.0:
                sse_realized.append(f"{e1.id}-{e2.id}: {dist_mid:.1f}A")

    non_adj = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]) >= 3
    nbrs = ((d_cb < 8.5) & non_adj).sum(axis=1)
    exposed_hydro = [f"{aa}{i+1}(nbrs={int(nbrs[i])})" for i, aa in enumerate(seq) if aa in "IVLFMW" and nbrs[i] <= 3]

    low_conf_regions = []
    in_seg = False
    seg_s = 0
    for i in range(L):
        if per_res_ilddt[i] < 0.65 and not in_seg:
            in_seg = True
            seg_s = i + 1
        elif (per_res_ilddt[i] >= 0.65 or i == L - 1) and in_seg:
            seg_e = i if per_res_ilddt[i] >= 0.65 else i + 1
            if seg_e - seg_s + 1 >= 3:
                low_conf_regions.append(f"{seg_s}-{seg_e}(iLDDT={per_res_ilddt[seg_s-1:seg_e].mean():.2f})")
            in_seg = False

    return {
        "mean_iLDDT": round(float(per_res_ilddt.mean()), 3),
        "ensemble_consensus_TM": round(consensus_tm, 3),
        "triangle_contradictions": dg.contradictions[:6],
        "violated_contacts": violated_contacts[:8],
        "beta_sheet_status": beta_diag,
        "close_sse_pairs": sse_realized[:12],
        "exposed_hydrophobics": exposed_hydro[:12],
        "low_confidence_regions": low_conf_regions[:8],
        "rg_A": geom["rg"],
        "flory_rg_A": round(2.2 * (L ** 0.38), 2),
        "rama_allowed_frac": geom["rama_allowed_frac"],
        "clash_pairs": geom["clash_pairs"],
        "peptide_cn_mae": geom["peptide_cn_mae"],
    }
