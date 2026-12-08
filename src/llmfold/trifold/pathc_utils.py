"""Shared Path C Utilities: Admissibility Predicate, S* Diagnostic Panel, Certificates, and Sparse FrameGas Adapter.

Implements Codex Review #10 specifications verbatim:
  1. `check_backbone_admissibility`: peptide C-N [1.20, 1.48]A, residue-class-specific L-protein
     Ramachandran outliers <= 2% (General, Gly, Pro, Pre-Pro), zero nonbonded heavy-atom clash < 2.0A
     (excluding <= 3 covalent bonds).
  2. `select_diagnostic_panel_s_star`: native-blind K=12 panel ranked by max standardized discrepancy
     (|d0-d1| >= 4.0A or angular diff >= 45deg with both d < 20A), <= 2 incidences/residue, <= 3 per SSE-pair block.
  3. `compute_gaussian_ambiguity_certificate`: exact equal-prior optimal Bayes error Phi(-sqrt(d^T Sigma^{-1} d)/2).
  4. `solve_frame_gas_sparse_gpu`: runs FrameGas v3 SE(3) rigid frames (250/350/200 frozen schedule)
     on the exact same serialized sparse restraint dictionary consumed by `solve_torsion_lbfgs_sparse_gpu`.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from llmfold.eval.metrics import evaluate_prediction
from llmfold.trifold.frame_gas_dense import (
    DIST_MAX,
    DIST_MIN,
    DIST_N_BINS,
    DIST_STEP,
    OMEGA_N_BINS,
    PHI_N_BINS,
    THETA_N_BINS,
    compute_gt_geometry_tensors,
)
from llmfold.trifold.frame_gas_gpu import (
    _ideal_local_atoms,
    compute_dihedrals_batch,
    frames_to_atoms,
)


def _dihedral_np(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_u = b1 / (np.linalg.norm(b1, axis=-1, keepdims=True) + 1e-8)
    v = b0 - np.sum(b0 * b1_u, axis=-1, keepdims=True) * b1_u
    w = b2 - np.sum(b2 * b1_u, axis=-1, keepdims=True) * b1_u
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1_u, v) * w, axis=-1)
    return np.arctan2(y, x + 1e-8)


def _circular_abs_diff_rad(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(np.arctan2(np.sin(a - b), np.cos(a - b)))


def compute_backbone_torsions_np(bb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-residue (phi, psi, omega) in degrees from (L, 4, 3) backbone [N, CA, C, O]."""
    L = bb.shape[0]
    N, CA, C = bb[:, 0].astype(np.float64), bb[:, 1].astype(np.float64), bb[:, 2].astype(np.float64)
    phi = np.full(L, np.nan, dtype=np.float64)
    psi = np.full(L, np.nan, dtype=np.float64)
    omega = np.full(L, np.nan, dtype=np.float64)
    if L >= 2:
        phi[1:] = np.degrees(_dihedral_np(C[:-1], N[1:], CA[1:], C[1:]))
        psi[:-1] = np.degrees(_dihedral_np(N[:-1], CA[:-1], C[:-1], N[1:]))
        omega[1:] = np.degrees(_dihedral_np(CA[:-1], C[:-1], N[1:], CA[1:]))
    return phi, psi, omega


def _is_rama_allowed(phi_deg: float, psi_deg: float, aa: str, next_aa: str) -> bool:
    """Residue-class-specific L-protein Ramachandran allowed regions (General, Gly, Pro, Pre-Pro)."""
    if np.isnan(phi_deg) or np.isnan(psi_deg):
        return True
    if aa == "G":
        # Glycine is nearly symmetric across +/- phi
        in_l = (-180 <= phi_deg <= -25) or (25 <= phi_deg <= 180)
        in_core = (-180 <= psi_deg <= 180)
        # Disallow extreme steric dead-zone near (0, 0)
        if abs(phi_deg) < 25 and abs(psi_deg) < 60:
            return False
        return in_l and in_core
    if aa == "P":
        # Proline restricted strictly to phi in [-105, -35]
        return (-105 <= phi_deg <= -35) and ((-80 <= psi_deg <= 25) or (95 <= psi_deg <= 180) or (-180 <= psi_deg <= -155))
    if next_aa == "P":
        # Pre-Proline: restricted beta/PPII + narrow helical / left-handed bridge
        in_beta = (-175 <= phi_deg <= -45) and ((55 <= psi_deg <= 180) or (-180 <= psi_deg <= -145))
        in_hel = (-125 <= phi_deg <= -45) and (-65 <= psi_deg <= 20)
        in_left = (35 <= phi_deg <= 95) and (-10 <= psi_deg <= 75)
        return in_beta or in_hel or in_left
    # General L-amino acid (strictly rejects D-helix mirror region +40..+120, +20..+90 outside narrow L-alpha-L!)
    in_alpha = (-175 <= phi_deg <= -25) and (-85 <= psi_deg <= 50)
    in_beta = (-180 <= phi_deg <= -35) and ((50 <= psi_deg <= 180) or (-180 <= psi_deg <= -135))
    in_alpha_l = (30 <= phi_deg <= 95) and (-25 <= psi_deg <= 75)
    in_gamma = (50 <= phi_deg <= 115) and (-180 <= psi_deg <= -120)
    return in_alpha or in_beta or in_alpha_l or in_gamma


def assign_backbone_sse(bb: np.ndarray) -> np.ndarray:
    """Deterministic geometry-based 3-class SSE assignment (0=C, 1=H, 2=E) from (L,4,3) backbone."""
    L = bb.shape[0]
    phi, psi, _ = compute_backbone_torsions_np(bb)
    sse = np.zeros(L, dtype=np.int64)
    ca = bb[:, 1].astype(np.float64)
    dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    for i in range(1, L - 1):
        # Helix basin + local i..i+3/i+4 CA compactness
        if (-115 <= phi[i] <= -30) and (-75 <= psi[i] <= 10):
            h_ok = (i + 3 < L and dmat[i, i + 3] < 6.2) or (i - 3 >= 0 and dmat[i - 3, i] < 6.2)
            if h_ok:
                sse[i] = 1
                continue
        if (-175 <= phi[i] <= -60) and ((80 <= psi[i] <= 180) or (-180 <= psi[i] <= -145)):
            # Extended beta check: local i..i+2 CA distance > 5.8A
            e_ok = (i + 2 < L and dmat[i, i + 2] > 5.6) or (i - 2 >= 0 and dmat[i - 2, i] > 5.6)
            if e_ok:
                sse[i] = 2
    return sse


def check_backbone_admissibility(bb: np.ndarray, seq: str) -> Dict[str, object]:
    """Codex Review #10 strict backbone-admissibility predicate."""
    L = len(seq)
    if bb.shape != (L, 4, 3) or not np.isfinite(bb).all():
        return {"admissible": False, "reason": "non_finite_or_shape"}

    N, CA, C, O = bb[:, 0].astype(np.float64), bb[:, 1].astype(np.float64), bb[:, 2].astype(np.float64), bb[:, 3].astype(np.float64)
    cn = np.linalg.norm(C[:-1] - N[1:], axis=-1)
    cn_min, cn_max = float(cn.min()), float(cn.max())
    cn_ok = (cn_min >= 1.20) and (cn_max <= 1.48)

    # Residue-class-specific Ramachandran outlier fraction + D-helix chirality check
    phi, psi, omega = compute_backbone_torsions_np(bb)
    outliers = 0
    pos_phi_run = 0
    max_pos_phi_run = 0
    for i in range(1, L - 1):
        nxt = seq[i + 1] if i + 1 < L else "A"
        if not _is_rama_allowed(phi[i], psi[i], seq[i], nxt):
            outliers += 1
        if seq[i] != "G" and (not np.isnan(phi[i])) and (20.0 <= phi[i] <= 140.0) and (-20.0 <= psi[i] <= 100.0):
            pos_phi_run += 1
            max_pos_phi_run = max(max_pos_phi_run, pos_phi_run)
        else:
            pos_phi_run = 0
    rama_outlier_frac = float(outliers) / float(max(1, L - 2))
    chirality_ok = (max_pos_phi_run <= 3)
    rama_ok = (rama_outlier_frac <= 0.02) and chirality_ok

    # Nonbonded heavy backbone atom distances < 2.0 A excluding pairs separated by <= 3 covalent bonds
    # Atom ordering per residue: 0=N, 1=CA, 2=C, 3=O
    # Within same residue: all pairs <= 2 bonds except N-O (3 bonds).
    # Adjacent residues (j = i+1):
    #   C(i)-N(i+1)=1, CA(i)-N(i+1)=2, O(i)-N(i+1)=2, C(i)-CA(i+1)=2,
    #   N(i)-N(i+1)=3, CA(i)-CA(i+1)=3, O(i)-CA(i+1)=3, C(i)-C(i+1)=3, C(i)-O(i+1)=4!
    # For |i-j| >= 2: all atom pairs are > 3 covalent bonds!
    atoms = bb.reshape(L * 4, 3).astype(np.float64)
    d_all = np.linalg.norm(atoms[:, None, :] - atoms[None, :, :], axis=-1)
    # Build mask of pairs with > 3 covalent bonds
    res_idx = np.repeat(np.arange(L), 4)
    atm_idx = np.tile(np.arange(4), L)
    d_res = res_idx[None, :] - res_idx[:, None]
    valid_nb = np.abs(d_res) >= 2
    # Also include adjacent residue pairs with > 3 bonds (N(i)-CA(i+1) is 4, N(i)-C(i+1) is 5, N(i)-O(i+1) is 6, CA(i)-C(i+1) is 4, CA(i)-O(i+1) is 5, O(i)-C(i+1) is 4, O(i)-O(i+1) is 5, C(i)-O(i+1) is 4)
    adj = (d_res == 1)
    adj_gt3 = adj & (
        ((atm_idx[:, None] == 0) & (atm_idx[None, :] >= 1))
        | ((atm_idx[:, None] == 1) & (atm_idx[None, :] >= 2))
        | ((atm_idx[:, None] == 2) & (atm_idx[None, :] == 3))
        | ((atm_idx[:, None] == 3) & (atm_idx[None, :] >= 2))
    )
    nb_mask = valid_nb | adj_gt3 | adj_gt3.T
    min_nb_dist = float(d_all[nb_mask].min()) if np.any(nb_mask) else 99.0
    n_clashes = int(np.sum(d_all[nb_mask] < 2.0)) // 2
    clash_ok = (n_clashes == 0)

    # Check L-chirality indirectly via D-helix fraction (non-Gly residues with phi>30 and psi>10)
    rg = float(np.sqrt(np.mean(np.sum((CA - CA.mean(axis=0)) ** 2, axis=-1))))
    sse = assign_backbone_sse(bb)
    f_h = float(np.mean(sse == 1))
    f_e = float(np.mean(sse == 2))

    admissible = bool(cn_ok and rama_ok and clash_ok)
    return {
        "admissible": admissible,
        "cn_ok": cn_ok,
        "cn_min": round(cn_min, 3),
        "cn_max": round(cn_max, 3),
        "rama_ok": rama_ok,
        "rama_outlier_frac": round(rama_outlier_frac, 4),
        "clash_ok": clash_ok,
        "min_nb_dist": round(min_nb_dist, 3),
        "n_clashes": n_clashes,
        "rg": round(rg, 3),
        "f_helix": round(f_h, 4),
        "f_sheet": round(f_e, 4),
    }


def check_witness_pair_match(bb0: np.ndarray, bb1: np.ndarray, seq: str, relax_admissibility: bool = False) -> Dict[str, object]:
    """Verify two candidates form a matched, backbone-admissible competing topology witness pair."""
    a0 = check_backbone_admissibility(bb0, seq)
    a1 = check_backbone_admissibility(bb1, seq)
    tm_01 = float(evaluate_prediction(bb0, bb1, seq)["tm_score"])
    rg_rel = abs(a0["rg"] - a1["rg"]) / max(1e-6, 0.5 * (a0["rg"] + a1["rg"]))
    dh = abs(a0["f_helix"] - a1["f_helix"])
    de = abs(a0["f_sheet"] - a1["f_sheet"])
    dr = abs(a0["rama_outlier_frac"] - a1["rama_outlier_frac"])

    adm_ok = (a0["admissible"] and a1["admissible"]) if not relax_admissibility else (a0["cn_ok"] and a1["cn_ok"] and a0["clash_ok"] and a1["clash_ok"])
    matched = bool(adm_ok and (tm_01 < 0.50) and (rg_rel <= 0.10) and (dh <= 0.05) and (de <= 0.05) and (dr <= 0.01))
    return {
        "matched": matched,
        "admissible_both": bool(a0["admissible"] and a1["admissible"]),
        "tm_01": round(tm_01, 4),
        "rg_rel_diff": round(rg_rel, 4),
        "dh": round(dh, 4),
        "de": round(de, 4),
        "dr_rama": round(dr, 4),
        "a0": a0,
        "a1": a1,
    }


def _sse_segments(ss_chars: List[str]) -> np.ndarray:
    """Map each residue to an SSE block index (consecutive H/E runs get unique IDs, coils get nearest/own block)."""
    L = len(ss_chars)
    blk = np.zeros(L, dtype=np.int64)
    cur = 0
    for i in range(L):
        if i > 0 and ss_chars[i] != ss_chars[i - 1]:
            cur += 1
        blk[i] = cur
    return blk


def select_diagnostic_panel_s_star(
    bb0: np.ndarray,
    bb1: np.ndarray,
    seq: str,
    pred_ss_chars: List[str],
    K: int = 12,
    min_sep: int = 12,
) -> Dict[str, object]:
    """Codex Review #10 native-blind K=12 diagnostic panel selector.

    Ranks pairs (i < j, j - i >= min_sep) by max componentwise standardized disagreement
    between X0 and X1 (scales: 2.0 A for dist, 30 deg for omega/theta/phi), requiring
    |d0 - d1| >= 4.0 A OR angular diff >= 45 deg (with both d0, d1 < 20 A).
    Greedily selects up to K=12 with <= 2 incidences per residue and <= 3 per SSE-pair block,
    deterministic tie-breaking by (i, j).
    """
    L = len(seq)
    g0 = compute_gt_geometry_tensors(bb0, seq)
    g1 = compute_gt_geometry_tensors(bb1, seq)
    blk = _sse_segments(pred_ss_chars)

    candidates = []
    deg45 = math.radians(45.0)
    scale_d = 2.0
    scale_ang = math.radians(30.0)

    for i in range(L):
        for j in range(i + min_sep, L):
            d0, d1 = float(g0["dist"][i, j]), float(g1["dist"][i, j])
            dd = abs(d0 - d1)
            both_near = (d0 < 20.0) and (d1 < 20.0)
            if both_near:
                d_om = float(_circular_abs_diff_rad(g0["omega"][i, j], g1["omega"][i, j]))
                d_t1 = float(_circular_abs_diff_rad(g0["theta"][i, j], g1["theta"][i, j]))
                d_t2 = float(_circular_abs_diff_rad(g0["theta"][j, i], g1["theta"][j, i]))
                d_p1 = abs(float(g0["phi"][i, j] - g1["phi"][i, j]))
                d_p2 = abs(float(g0["phi"][j, i] - g1["phi"][j, i]))
                max_ang = max(d_om, d_t1, d_t2, d_p1, d_p2)
            else:
                max_ang = 0.0
                d_om = d_t1 = d_t2 = d_p1 = d_p2 = 0.0

            eligible = (dd >= 4.0) or (both_near and max_ang >= deg45)
            # Also require at least one candidate to be within modeled range (< 20A) so pair is informative!
            if not eligible or (d0 >= 20.0 and d1 >= 20.0):
                continue
            score = max(dd / scale_d, max_ang / scale_ang)
            candidates.append((score, i, j, dd, math.degrees(max_ang), d0, d1))

    # Sort descending by score, tie-break deterministically by ascending (i, j)
    candidates.sort(key=lambda x: (-round(x[0], 6), x[1], x[2]))

    res_cnt: Dict[int, int] = {}
    blk_cnt: Dict[Tuple[int, int], int] = {}
    selected = []
    for item in candidates:
        score, i, j, dd, max_ang_deg, d0, d1 = item
        if res_cnt.get(i, 0) >= 2 or res_cnt.get(j, 0) >= 2:
            continue
        bpair = (min(int(blk[i]), int(blk[j])), max(int(blk[i]), int(blk[j])))
        if blk_cnt.get(bpair, 0) >= 3:
            continue
        selected.append({
            "i": int(i), "j": int(j), "sep": int(j - i),
            "score": round(float(score), 4),
            "delta_d": round(float(dd), 3),
            "max_delta_ang_deg": round(float(max_ang_deg), 2),
            "d0": round(float(d0), 3), "d1": round(float(d1), 3),
        })
        res_cnt[i] = res_cnt.get(i, 0) + 1
        res_cnt[j] = res_cnt.get(j, 0) + 1
        blk_cnt[bpair] = blk_cnt.get(bpair, 0) + 1
        if len(selected) >= K:
            break

    return {
        "eligible": len(selected) == K,
        "n_selected": len(selected),
        "pairs": selected,
    }


def compute_gaussian_ambiguity_certificate(delta: np.ndarray, cov: np.ndarray) -> Dict[str, float]:
    """Exact equal-prior optimal Bayes error for multivariate Gaussian channel N(mu0, Sigma) vs N(mu1, Sigma).

    Exact TV(P0, P1) = 1 - 2 * Phi(-m / 2), where m = sqrt(delta^T Sigma^{-1} delta).
    Therefore exact minimum equal-prior binary error = (1 - TV) / 2 = Phi(-m / 2).
    """
    d = np.asarray(delta, dtype=np.float64).reshape(-1)
    S = np.asarray(cov, dtype=np.float64)
    # Regularize gently only if needed for strict numerical PD
    S_sym = 0.5 * (S + S.T)
    eig_min = float(np.linalg.eigvalsh(S_sym).min())
    if eig_min <= 1e-8:
        S_sym = S_sym + (1e-6 - eig_min) * np.eye(len(d))
    sol = np.linalg.solve(S_sym, d)
    m2 = max(0.0, float(d @ sol))
    m = math.sqrt(m2)
    # Standard normal CDF Phi(-m/2) = 0.5 * erfc(m / (2 * sqrt(2)))
    bayes_err = 0.5 * math.erfc(m / (2.0 * math.sqrt(2.0)))
    tv = max(0.0, min(1.0, 1.0 - 2.0 * bayes_err))
    return {
        "mahalanobis": round(m, 4),
        "tv_distance": round(tv, 4),
        "bayes_error": round(bayes_err, 4),
    }


def inject_oracle_pairs_into_probs(
    base_probs: Dict[str, np.ndarray],
    gt_geo: Dict[str, np.ndarray],
    pairs: List[Tuple[int, int]],
    sigma_dist_bins: float = 0.65,
    sigma_ang_bins: float = 0.70,
) -> Dict[str, np.ndarray]:
    """Replace dense probability entries at EXACTLY `pairs` with calibrated oracle geometry distributions.

    Applies the IDENTICAL rule to both S* and matched oracle-control panels (Codex #10 T1.3!).
    For pairs with native d >= 20 A, cleanly sets p_dist[..., 36] = 0.96 (far sentinel) and uniform orientations!
    """
    out = {k: v.copy() for k, v in base_probs.items()}
    d_grid = np.arange(DIST_N_BINS, dtype=np.float32)
    o_grid = np.arange(OMEGA_N_BINS, dtype=np.float32)
    t_grid = np.arange(THETA_N_BINS, dtype=np.float32)
    p_grid = np.arange(PHI_N_BINS, dtype=np.float32)

    def _gauss_1d(idx: int, grid: np.ndarray, n_bins: int, sig: float, periodic: bool) -> np.ndarray:
        diff = np.abs(grid - float(idx))
        if periodic:
            diff = np.minimum(diff, float(n_bins) - diff)
        w = np.exp(-0.5 * (diff / sig) ** 2)
        w = w / (w.sum() + 1e-8)
        res = np.zeros(n_bins + 1, dtype=np.float32)
        res[:n_bins] = 0.98 * w
        res[n_bins] = 0.02
        return res

    for (i, j) in pairs:
        di = int(gt_geo["dist_idx"][i, j])
        if di >= DIST_N_BINS:
            # Far sentinel (> 20 A): expose true far distance cleanly!
            pd_far = np.full(DIST_N_BINS + 1, 0.04 / DIST_N_BINS, dtype=np.float32)
            pd_far[DIST_N_BINS] = 0.96
            out["p_dist"][i, j] = pd_far
            out["p_dist"][j, i] = pd_far
            # Uninformative orientations beyond 20 A
            po_u = np.full(OMEGA_N_BINS + 1, 0.05 / OMEGA_N_BINS, dtype=np.float32); po_u[OMEGA_N_BINS] = 0.95
            pt_u = np.full(THETA_N_BINS + 1, 0.05 / THETA_N_BINS, dtype=np.float32); pt_u[THETA_N_BINS] = 0.95
            pp_u = np.full(PHI_N_BINS + 1, 0.05 / PHI_N_BINS, dtype=np.float32); pp_u[PHI_N_BINS] = 0.95
            out["p_omega"][i, j] = out["p_omega"][j, i] = po_u
            out["p_theta"][i, j] = out["p_theta"][j, i] = pt_u
            out["p_phi"][i, j] = out["p_phi"][j, i] = pp_u
        else:
            pd_near = _gauss_1d(di, d_grid, DIST_N_BINS, sigma_dist_bins, periodic=False)
            out["p_dist"][i, j] = pd_near
            out["p_dist"][j, i] = pd_near

            po = _gauss_1d(int(gt_geo["omega_idx"][i, j]), o_grid, OMEGA_N_BINS, sigma_ang_bins, periodic=True)
            out["p_omega"][i, j] = po
            out["p_omega"][j, i] = po

            out["p_theta"][i, j] = _gauss_1d(int(gt_geo["theta_idx"][i, j]), t_grid, THETA_N_BINS, sigma_ang_bins, periodic=True)
            out["p_theta"][j, i] = _gauss_1d(int(gt_geo["theta_idx"][j, i]), t_grid, THETA_N_BINS, sigma_ang_bins, periodic=True)

            out["p_phi"][i, j] = _gauss_1d(int(gt_geo["phi_idx"][i, j]), p_grid, PHI_N_BINS, sigma_ang_bins, periodic=False)
            out["p_phi"][j, i] = _gauss_1d(int(gt_geo["phi_idx"][j, i]), p_grid, PHI_N_BINS, sigma_ang_bins, periodic=False)

    return out


def solve_frame_gas_sparse_gpu(
    restraints: Dict[str, np.ndarray],
    seq: str,
    ss_chars: Optional[List[str]] = None,
    n_starts: int = 8,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Run FrameGas v3 SE(3) rigid-frame gas (frozen 250/350/200 schedule) on serialized sparse restraints.

    Consumes the EXACT same `restraints` dict as `solve_torsion_lbfgs_sparse_gpu` (Codex #10 T1.2!).
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    L = len(seq)
    B = int(n_starts)
    gly_mask = torch.tensor([aa == "G" for aa in seq], dtype=torch.bool, device=dev)
    local_atoms = _ideal_local_atoms(dev)

    ss_idx_t = None
    if ss_chars is not None:
        mp = {"C": 0, "H": 1, "E": 2}
        ss_idx_t = torch.tensor([mp.get(c, 0) for c in ss_chars], dtype=torch.long, device=dev)

    ii = torch.tensor(restraints["i"], dtype=torch.long, device=dev)
    jj = torch.tensor(restraints["j"], dtype=torch.long, device=dev)
    d_tgt = torch.tensor(restraints["dist"], dtype=torch.float32, device=dev)
    d_sig = torch.tensor(restraints["dist_sigma"], dtype=torch.float32, device=dev).clamp(min=0.5)
    wt = torch.tensor(restraints["weight"], dtype=torch.float32, device=dev)
    has_ori = torch.tensor(restraints["has_ori"], dtype=torch.bool, device=dev)
    om_tgt = torch.tensor(restraints["omega"], dtype=torch.float32, device=dev)
    t1_tgt = torch.tensor(restraints["theta_ij"], dtype=torch.float32, device=dev)
    t2_tgt = torch.tensor(restraints["theta_ji"], dtype=torch.float32, device=dev)
    p1_tgt = torch.tensor(restraints["phi_ij"], dtype=torch.float32, device=dev)
    p2_tgt = torch.tensor(restraints["phi_ji"], dtype=torch.float32, device=dev)
    ang_w = torch.tensor(restraints["ang_weight"], dtype=torch.float32, device=dev)

    # Compact-to-extended MDS + random initialization (matching FrameGas v3!)
    rng = np.random.default_rng(seed)
    D_mat = np.zeros((L, L), dtype=np.float64)
    for a in range(L):
        for b in range(a + 1, L):
            D_mat[a, b] = D_mat[b, a] = min(3.8 * (b - a), 3.8 * ((b - a) ** 0.55) + 4.0)
    for k in range(len(restraints["i"])):
        a, b = int(restraints["i"][k]), int(restraints["j"][k])
        D_mat[a, b] = D_mat[b, a] = float(restraints["dist"][k])

    # Classical MDS seed
    D2 = D_mat ** 2
    J = np.eye(L) - np.ones((L, L)) / L
    B_mds = -0.5 * (J @ D2 @ J)
    evals, evecs = np.linalg.eigh(B_mds)
    idx_top = np.argsort(evals)[::-1][:3]
    vals = np.maximum(evals[idx_top], 1e-4)
    ca_mds = evecs[:, idx_top] * np.sqrt(vals)[None, :]

    trans_init = np.zeros((B, L, 3), dtype=np.float32)
    rot_init = np.zeros((B, L, 6), dtype=np.float32)
    for b in range(B):
        if b < max(1, (3 * B) // 4):
            scale = 0.85 + 0.30 * (b / max(1, B))
            coords = ca_mds * scale + rng.normal(0.0, 1.5, size=(L, 3))
            if b % 2 == 1:
                coords[:, 2] *= -1.0
        else:
            coords = np.cumsum(rng.normal(0.0, 2.2, size=(L, 3)), axis=0)
        trans_init[b] = coords
        R0 = np.eye(3, dtype=np.float32)
        rot_init[b, :, 0:3] = R0[:, 0] + rng.normal(0.0, 0.25, size=(L, 3))
        rot_init[b, :, 3:6] = R0[:, 1] + rng.normal(0.0, 0.25, size=(L, 3))

    rot6d = torch.tensor(rot_init, dtype=torch.float32, device=dev, requires_grad=True)
    trans = torch.tensor(trans_init, dtype=torch.float32, device=dev, requires_grad=True)

    idx_l = torch.arange(L, device=dev)
    sep_l = (idx_l[:, None] - idx_l[None, :]).abs()
    clash_mask = (sep_l >= 2).unsqueeze(0)
    n_norm = float(max(1, L))

    def _dihed_b(p0, p1, p2, p3):
        b0 = -(p1 - p0); b1 = p2 - p1; b2 = p3 - p2
        b1_u = b1 / torch.linalg.norm(b1, dim=-1, keepdim=True).clamp(min=1e-7)
        v = b0 - (b0 * b1_u).sum(dim=-1, keepdim=True) * b1_u
        w = b2 - (b2 * b1_u).sum(dim=-1, keepdim=True) * b1_u
        return torch.atan2((torch.linalg.cross(b1_u, v, dim=-1) * w).sum(dim=-1), (v * w).sum(dim=-1) + 1e-8)

    def _ang_b(p0, p1, p2):
        a = p0 - p1; b = p2 - p1
        au = a / torch.linalg.norm(a, dim=-1, keepdim=True).clamp(min=1e-7)
        bu = b / torch.linalg.norm(b, dim=-1, keepdim=True).clamp(min=1e-7)
        return torch.acos((au * bu).sum(dim=-1).clamp(-0.99999, 0.99999))

    def _eval_batch(ori_scale: float):
        N, CA, C, O, CB, CB_v = frames_to_atoms(rot6d, trans, local_atoms, gly_mask)
        # Peptide covalent bond + bond angles
        d_cn = torch.linalg.norm(C[:, :-1] - N[:, 1:], dim=-1)
        d_cac = torch.linalg.norm(CA[:, :-1] - CA[:, 1:], dim=-1)
        d_can = torch.linalg.norm(CA[:, :-1] - N[:, 1:], dim=-1)
        d_cca = torch.linalg.norm(C[:, :-1] - CA[:, 1:], dim=-1)
        e_cov = (
            (d_cn - 1.329).pow(2).mean(dim=-1)
            + 0.5 * (d_cac - 3.80).pow(2).mean(dim=-1)
            + 0.4 * (d_can - 2.42).pow(2).mean(dim=-1)
            + 0.4 * (d_cca - 2.43).pow(2).mean(dim=-1)
        )
        # Rama + SS prior
        phi = compute_dihedrals_batch(C[:, :-1], N[:, 1:], CA[:, 1:], C[:, 1:])[:, :-1]
        psi = compute_dihedrals_batch(N[:, :-1], CA[:, :-1], C[:, :-1], N[:, 1:])[:, 1:]
        g_mid = gly_mask[1:-1].unsqueeze(0)
        l_a = 4.5 * torch.cos(phi + 1.10) + 4.5 * torch.cos(psi + 0.75)
        l_b = -0.1 + 2.6 * torch.cos(phi + 2.18) + 2.6 * torch.cos(psi - 2.27)
        l_p = -0.5 + 2.8 * torch.cos(phi + 1.22) + 2.8 * torch.cos(psi - 2.44)
        l_l = torch.where(g_mid, torch.tensor(-0.2, device=dev), torch.tensor(-4.5, device=dev)) + 3.0 * torch.cos(phi - 1.05) + 3.0 * torch.cos(psi - 0.65)
        e_rama = -torch.logsumexp(torch.stack([l_a, l_b, l_p, l_l], dim=-1), dim=-1).mean(dim=-1)

        e_ss = torch.zeros(B, device=dev)
        if ss_idx_t is not None:
            ss_m = ss_idx_t[1:-1]
            if (ss_m == 1).any():
                e_ss = e_ss + ((1.0 - torch.cos(phi[:, ss_m == 1] + 1.10)) + (1.0 - torch.cos(psi[:, ss_m == 1] + 0.75))).mean(dim=-1)
            if (ss_m == 2).any():
                e_ss = e_ss + 0.6 * ((1.0 - torch.cos(phi[:, ss_m == 2] + 2.18)) + (1.0 - torch.cos(psi[:, ss_m == 2] - 2.27))).mean(dim=-1)

        # Clash
        dca_m = torch.cdist(CA, CA)
        dcb_m = torch.cdist(CB, CB)
        dno_m = torch.cdist(N, O)
        e_clash = (
            (F.relu(3.4 - dca_m).pow(2) * clash_mask).sum(dim=(1, 2))
            + (F.relu(3.1 - dcb_m).pow(2) * clash_mask).sum(dim=(1, 2))
            + (F.relu(2.5 - dno_m).pow(2) * clash_mask).sum(dim=(1, 2))
        ) / n_norm

        # Sparse distance + orientation restraints
        diff = CB[:, ii] - CB[:, jj]
        dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
        res_d = (dist - d_tgt.unsqueeze(0)) / d_sig.unsqueeze(0)
        e_d = (wt.unsqueeze(0) * F.huber_loss(res_d, torch.zeros_like(res_d), reduction="none", delta=2.5)).sum(dim=-1) / n_norm

        e_o = torch.zeros(B, device=dev)
        if ori_scale > 0.0 and has_ori.any():
            io, jo = ii[has_ori], jj[has_ori]
            om = _dihed_b(CA[:, io], CB_v[:, io], CB_v[:, jo], CA[:, jo])
            t1 = _dihed_b(N[:, io], CA[:, io], CB_v[:, io], CB_v[:, jo])
            t2 = _dihed_b(N[:, jo], CA[:, jo], CB_v[:, jo], CB_v[:, io])
            p1 = _ang_b(CA[:, io], CB_v[:, io], CB_v[:, jo])
            p2 = _ang_b(CA[:, jo], CB_v[:, jo], CB_v[:, io])
            eo_p = (
                (1.0 - torch.cos(om - om_tgt[has_ori].unsqueeze(0)))
                + 0.5 * ((1.0 - torch.cos(t1 - t1_tgt[has_ori].unsqueeze(0))) + (1.0 - torch.cos(t2 - t2_tgt[has_ori].unsqueeze(0))))
                + 0.5 * ((1.0 - torch.cos(p1 - p1_tgt[has_ori].unsqueeze(0))) + (1.0 - torch.cos(p2 - p2_tgt[has_ori].unsqueeze(0))))
            )
            e_o = (wt[has_ori].unsqueeze(0) * ang_w[has_ori].unsqueeze(0) * eo_p).sum(dim=-1) / n_norm

        return 6.0 * e_cov + 0.6 * e_rama + 0.5 * e_ss + 2.5 * e_d + (1.6 * ori_scale) * e_o + 4.0 * e_clash, (N, CA, C, O)

    # Frozen FrameGas v3 250 / 350 / 200 schedule!
    import time
    t0 = time.time()
    for n_st, lr, o_sc, noise in [(250, 0.14, 0.4, 0.08), (350, 0.06, 1.0, 0.02), (200, 0.02, 1.0, 0.0)]:
        opt = torch.optim.Adam([rot6d, trans], lr=lr)
        for step in range(n_st):
            opt.zero_grad()
            e_b, _ = _eval_batch(o_sc)
            e_b.sum().backward()
            torch.nn.utils.clip_grad_norm_([rot6d, trans], 5.0)
            opt.step()
            if noise > 0 and step < int(0.7 * n_st):
                with torch.no_grad():
                    trans.add_(torch.randn_like(trans) * (noise * (1.0 - step / (0.7 * n_st))))

    with torch.no_grad():
        e_fin, (N, CA, C, O) = _eval_batch(1.0)
        all_bb = torch.stack([N, CA, C, O], dim=2).cpu().numpy()
        energies = e_fin.cpu().numpy()
        best_idx = int(np.argmin(energies))
    return {
        "best_bb": all_bb[best_idx],
        "best_idx": best_idx,
        "all_bb": all_bb,
        "energies": energies,
        "wall_s": time.time() - t0,
    }
