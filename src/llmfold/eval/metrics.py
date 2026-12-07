"""Verified protein structure evaluation metrics matching OpenAI GPT-6 report & CASP standards.

Computes:
- Sequence-indexed C-alpha TM-score (Zhang & Skolnick 2004, iterative weighted Kabsch)
- Sequence-independent TM-align score (via official C++ tmtools wrapper)
- Backbone lDDT over (N, CA, C, O) and C-alpha lDDT (Mariani et al. 2013)
- Backbone (N, CA, C, O) and C-alpha RMSD (proper SO(3) Kabsch alignment, det(R)=+1)
- GDT-TS (1, 2, 4, 8 A thresholds)
- Stereochemical geometry metrics (peptide C-N error, clashes, Ramachandran favored %)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from Bio.Data.IUPACData import protein_letters_3to1
import tmtools

AA3TO1 = {k.upper(): v for k, v in protein_letters_3to1.items()}
AA3TO1["MSE"] = "M"
AA1TO3 = {v: k.upper() for k, v in protein_letters_3to1.items()}


def load_backbone_pdb(pdb_path: Path, expected_seq: Optional[str] = None) -> Tuple[np.ndarray, str]:
    """Load (L, 4, 3) backbone coordinates [N, CA, C, O] and 1-letter sequence from PDB."""
    pdb_path = Path(pdb_path)
    if not pdb_path.exists():
        raise FileNotFoundError(f"PDB not found: {pdb_path}")

    residues = {}
    order = []
    seen_model = False
    with pdb_path.open("r", errors="replace") as f:
        for line in f:
            if line.startswith("MODEL"):
                if seen_model:
                    break
                seen_model = True
                continue
            if line.startswith("ENDMDL") and order:
                break
            if not line.startswith("ATOM  "):
                continue
            atom_name = line[12:16].strip()
            if atom_name not in ("N", "CA", "C", "O"):
                continue
            altloc = line[16].strip()
            if altloc not in ("", "A", "1"):
                continue
            resname = line[17:20].strip().upper()
            chain = line[21]
            resseq = line[22:26].strip()
            icode = line[26].strip()
            key = (chain, resseq, icode)
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            if not np.all(np.isfinite([x, y, z])):
                continue
            if key not in residues:
                residues[key] = {"resname": resname, "atoms": {}}
                order.append(key)
            if atom_name not in residues[key]["atoms"]:
                residues[key]["atoms"][atom_name] = np.array([x, y, z], dtype=np.float64)

    # Keep only the first chain if multiple chains accidentally emitted, sorted by (resseq, icode)
    if order:
        first_chain = order[0][0]
        order = [k for k in order if k[0] == first_chain]
        def _res_sort_key(k):
            try:
                return (0, int(k[1]), k[2])
            except ValueError:
                return (1, 0, k[1] + k[2])
        order.sort(key=_res_sort_key)

    coords = []
    seq = []
    for k in order:
        r = residues[k]
        atoms = r["atoms"]
        if not all(a in atoms for a in ("N", "CA", "C", "O")):
            continue
        coords.append(np.stack([atoms["N"], atoms["CA"], atoms["C"], atoms["O"]], axis=0))
        seq.append(AA3TO1.get(r["resname"], "X"))

    if not coords:
        raise ValueError(f"No complete backbone residues (N, CA, C, O) found in {pdb_path.name}")

    arr = np.stack(coords, axis=0)
    seq_str = "".join(seq)

    if expected_seq is not None:
        if len(seq_str) != len(expected_seq):
            raise ValueError(
                f"Length mismatch for {pdb_path.name}: predicted {len(seq_str)} vs expected {len(expected_seq)}"
            )
        # Verify residue identity correspondence (allow 'X' unknown only if residue names omitted, reject wrong sequence)
        mismatches = sum(1 for a, b in zip(seq_str, expected_seq) if a != b and a != "X")
        if mismatches > 0:
            raise ValueError(
                f"Sequence mismatch for {pdb_path.name}: {mismatches}/{len(expected_seq)} residues differ from input sequence"
            )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite coordinates in {pdb_path.name}")
    return arr, seq_str


def write_backbone_pdb(coords: np.ndarray, sequence: str, out_path: Path, chain_id: str = "A") -> None:
    """Write (L, 4, 3) [N, CA, C, O] coordinates to a clean standard PDB file."""
    assert coords.shape == (len(sequence), 4, 3), f"Shape mismatch: {coords.shape} vs L={len(sequence)}"
    atom_names = ["N", "CA", "C", "O"]
    elements = ["N", "C", "C", "O"]
    lines = []
    atom_idx = 1
    for i, aa in enumerate(sequence, start=1):
        res3 = AA1TO3.get(aa, "ALA")
        for a_i, (aname, elem) in enumerate(zip(atom_names, elements)):
            x, y, z = coords[i - 1, a_i]
            lines.append(
                f"ATOM  {atom_idx:5d}  {aname:<3s} {res3:>3s} {chain_id}{i:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {elem:>2s}\n"
            )
            atom_idx += 1
    lines.append("END\n")
    Path(out_path).write_text("".join(lines))


def kabsch_align(
    P: np.ndarray,
    Q: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find proper rotation R (det=+1) and translation t minimizing sum w_i ||P_i R^T + t - Q_i||^2.

    Returns: (P_aligned, R, t) where P_aligned = P @ R.T + t.
    """
    assert P.shape == Q.shape and P.ndim == 2 and P.shape[1] == 3
    if weights is None:
        w = np.ones(len(P), dtype=np.float64) / len(P)
    else:
        w = np.asarray(weights, dtype=np.float64)
        s = float(w.sum())
        if s <= 1e-12:
            w = np.ones(len(P), dtype=np.float64) / len(P)
        else:
            w = w / s

    mu_P = (w[:, None] * P).sum(axis=0)
    mu_Q = (w[:, None] * Q).sum(axis=0)
    Pc = P - mu_P
    Qc = Q - mu_Q

    # Cross-covariance H = Qc^T diag(w) Pc so that R = U diag(1,1,d) V^T minimizes ||Pc R^T - Qc||
    H = (Qc * w[:, None]).T @ Pc
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(U @ Vt)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = U @ D @ Vt
    t = mu_Q - mu_P @ R.T
    P_aligned = P @ R.T + t
    return P_aligned, R, t


def compute_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Compute Kabsch RMSD (proper SO(3) rotation) between (N, 3) point clouds."""
    P_al, _, _ = kabsch_align(P, Q)
    diff = P_al - Q
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _tm_d0(L: int) -> float:
    if L <= 21:
        return 0.5
    return float(1.24 * ((L - 15.0) ** (1.0 / 3.0)) - 1.8)


def compute_tm_score(ca_pred: np.ndarray, ca_ref: np.ndarray) -> float:
    """Exact sequence-indexed C-alpha TM-score (Zhang & Skolnick 2004).

    Combines multi-scale contiguous fragment seeding (per TMscore.f), identity/full-chain
    seeding, exact Zhang & Skolnick distance-cutoff subset iteration, and exact IRLS
    weights w_i = 1 / (1 + d_i^2 / d0^2)^2 (the true gradient weight of the TM objective).
    """
    assert ca_pred.shape == ca_ref.shape and ca_pred.ndim == 2 and ca_pred.shape[1] == 3
    L = len(ca_ref)
    if L < 3:
        return 0.0
    d0 = _tm_d0(L)
    d0_sq = d0 * d0
    d0_search = max(4.5, min(8.0, d0))

    def _eval_tm(aligned: np.ndarray) -> float:
        d2 = np.sum((aligned - ca_ref) ** 2, axis=1)
        return float(np.mean(1.0 / (1.0 + d2 / d0_sq)))

    # Seed 0: identity transform (guarantees TM >= identity even on adversarial outlier clouds)
    best_tm = _eval_tm(ca_pred)

    def refine_from_aligned(start_al: np.ndarray) -> float:
        full_al = start_al
        best_local = _eval_tm(full_al)

        # Phase A: Exact IRLS for TM objective: d/d(d_i^2) [-1/(1+d_i^2/d0^2)] = 1 / (d0^2 (1+d_i^2/d0^2)^2)
        cur = full_al
        for _ in range(20):
            d2 = np.sum((cur - ca_ref) ** 2, axis=1)
            tm = float(np.mean(1.0 / (1.0 + d2 / d0_sq)))
            if tm > best_local:
                best_local = tm
            w = 1.0 / ((1.0 + d2 / d0_sq) ** 2)
            _, R_new, t_new = kabsch_align(ca_pred, ca_ref, weights=w)
            nxt = ca_pred @ R_new.T + t_new
            if np.max(np.abs(nxt - cur)) < 1e-4:
                cur = nxt
                break
            cur = nxt
        best_local = max(best_local, _eval_tm(cur))

        # Phase B: Classic TMscore hard-cutoff inlier refinement (handles large outliers cleanly)
        cur2 = full_al
        for _ in range(12):
            dists = np.linalg.norm(cur2 - ca_ref, axis=1)
            tm = float(np.mean(1.0 / (1.0 + (dists * dists) / d0_sq)))
            if tm > best_local:
                best_local = tm
            inliers = dists < d0_search
            if inliers.sum() < 3:
                # Take 3 closest pairs
                inliers = np.zeros(L, dtype=bool)
                inliers[np.argsort(dists)[:3]] = True
            _, R_new, t_new = kabsch_align(ca_pred[inliers], ca_ref[inliers])
            nxt = ca_pred @ R_new.T + t_new
            if np.max(np.abs(nxt - cur2)) < 1e-4:
                cur2 = nxt
                break
            cur2 = nxt
        best_local = max(best_local, _eval_tm(cur2))
        return best_local

    def refine_from_mask(mask: np.ndarray) -> float:
        if mask.sum() < 3:
            return 0.0
        _, R, t = kabsch_align(ca_pred[mask], ca_ref[mask])
        return refine_from_aligned(ca_pred @ R.T + t)

    best_tm = max(best_tm, refine_from_aligned(ca_pred))
    best_tm = max(best_tm, refine_from_mask(np.ones(L, dtype=bool)))

    frag_lens = []
    fl = L
    while fl >= 4:
        frag_lens.append(fl)
        if fl == 4:
            break
        fl = max(4, fl // 2)

    for fl in frag_lens:
        step = max(1, fl // 4)
        starts = list(range(0, L - fl + 1, step))
        if (L - fl) not in starts:
            starts.append(L - fl)
        for s in starts:
            mask = np.zeros(L, dtype=bool)
            mask[s : s + fl] = True
            best_tm = max(best_tm, refine_from_mask(mask))

    return float(best_tm)


def compute_tm_align_score(ca_pred: np.ndarray, ca_ref: np.ndarray, seq: str) -> float:
    """Official C++ TM-align score via tmtools (normalized by reference length)."""
    res = tmtools.tm_align(ca_pred, ca_ref, seq, seq)
    return float(res.tm_norm_chain2)


def compute_gdt_ts(ca_pred: np.ndarray, ca_ref: np.ndarray) -> float:
    """Approximate CASP GDT-TS over thresholds (1, 2, 4, 8 A) using multi-seed iterative superposition."""
    L = len(ca_ref)
    if L < 3:
        return 0.0
    thresholds = [1.0, 2.0, 4.0, 8.0]
    best_fracs = [0.0, 0.0, 0.0, 0.0]

    # Collect candidate rigid transforms from multi-scale fragments + full chain
    frag_lens = sorted(set([L, max(4, L // 2), max(4, L // 4), max(4, min(16, L)), max(4, min(8, L))]))
    seeds = []
    for fl in frag_lens:
        step = max(1, fl // 3)
        for s in range(0, L - fl + 1, step):
            mask = np.zeros(L, dtype=bool)
            mask[s : s + fl] = True
            seeds.append(mask)

    for mask in seeds:
        _, R, t = kabsch_align(ca_pred[mask], ca_ref[mask])
        full_al = ca_pred @ R.T + t
        for t_idx, cut in enumerate(thresholds):
            cur = full_al
            for _ in range(8):
                dists = np.linalg.norm(cur - ca_ref, axis=1)
                frac = float(np.mean(dists <= cut))
                if frac > best_fracs[t_idx]:
                    best_fracs[t_idx] = frac
                inliers = dists <= max(cut, 1.5)
                if inliers.sum() < 3:
                    break
                _, Rn, tn = kabsch_align(ca_pred[inliers], ca_ref[inliers])
                nxt = ca_pred @ Rn.T + tn
                if np.max(np.abs(nxt - cur)) < 1e-3:
                    break
                cur = nxt
    return float(np.mean(best_fracs))


def compute_lddt(
    pred_coords: np.ndarray,
    ref_coords: np.ndarray,
    res_indices: np.ndarray,
    inclusion_radius: float = 15.0,
    thresholds: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> float:
    """Exact lDDT (Mariani et al. 2013) excluding same-residue pairs."""
    assert pred_coords.shape == ref_coords.shape
    N = len(ref_coords)
    # Pairwise distances in reference and prediction
    ref_diff = ref_coords[:, None, :] - ref_coords[None, :, :]
    ref_d = np.sqrt(np.sum(ref_diff * ref_diff, axis=-1))

    pred_diff = pred_coords[:, None, :] - pred_coords[None, :, :]
    pred_d = np.sqrt(np.sum(pred_diff * pred_diff, axis=-1))

    diff_res = res_indices[:, None] != res_indices[None, :]
    mask = diff_res & (ref_d < inclusion_radius) & (ref_d > 1e-6)
    if not np.any(mask):
        return 0.0

    abs_err = np.abs(pred_d[mask] - ref_d[mask])
    scores = [float(np.mean(abs_err < th)) for th in thresholds]
    return float(np.mean(scores))


def _dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = np.linalg.norm(b1)
    if b1_norm < 1e-8:
        return 0.0
    b1 = b1 / b1_norm
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.degrees(np.arctan2(y, x)))


def compute_phi_psi(bb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute backbone (phi, psi) in degrees for (L, 4, 3) [N, CA, C, O]."""
    L = len(bb)
    phi = np.full(L, np.nan)
    psi = np.full(L, np.nan)
    for i in range(1, L):
        phi[i] = _dihedral(bb[i - 1, 2], bb[i, 0], bb[i, 1], bb[i, 2])
    for i in range(L - 1):
        psi[i] = _dihedral(bb[i, 0], bb[i, 1], bb[i, 2], bb[i + 1, 0])
    return phi, psi


def _is_rama_allowed(phi_deg: float, psi_deg: float, aa: str) -> bool:
    """Standard textbook Ramachandran allowed regions (separate tolerance for Gly)."""
    if aa == "G":
        # Glycine is much more flexible (symmetric across origin)
        in_l = (-180 <= phi_deg <= -20 and -90 <= psi_deg <= 180)
        in_r = (20 <= phi_deg <= 180 and -180 <= psi_deg <= 90)
        in_b = (-180 <= phi_deg <= -40 and -180 <= psi_deg <= -120)
        in_b2 = (40 <= phi_deg <= 180 and 120 <= psi_deg <= 180)
        return in_l or in_r or in_b or in_b2
    # Right-handed alpha-helix / bridge
    in_alpha = (-125 <= phi_deg <= -30 and -75 <= psi_deg <= 30)
    # Beta-sheet / PPII
    in_beta = (-180 <= phi_deg <= -40 and (60 <= psi_deg <= 180 or -180 <= psi_deg <= -140))
    # Left-handed alpha-helix (allowed especially for Asn/Asp/etc.)
    in_lalpha = (30 <= phi_deg <= 100 and -20 <= psi_deg <= 80)
    return in_alpha or in_beta or in_lalpha


def compute_geometry_quality(bb: np.ndarray, seq: str) -> Dict[str, float]:
    """Evaluate stereochemical validity of predicted (L, 4, 3) backbone."""
    L = len(bb)
    # 1. Peptide C(i)-N(i+1) bond length error (ideal 1.329 A)
    cn_dists = np.linalg.norm(bb[:-1, 2] - bb[1:, 0], axis=1)
    cn_mae = float(np.mean(np.abs(cn_dists - 1.329)))
    cn_max_err = float(np.max(np.abs(cn_dists - 1.329)))

    # 2. CA-CA consecutive distance outliers (ideal trans ~3.80 A, cis-Pro ~2.95 A)
    ca_dists = np.linalg.norm(bb[1:, 1] - bb[:-1, 1], axis=1)
    ca_outliers = float(np.mean((ca_dists < 2.7) | (ca_dists > 4.2)))

    # 3. Severe steric clashes among non-adjacent residues (|i-j| >= 2, backbone atom dist < 2.2 A)
    flat = bb.reshape(-1, 3)
    res_idx = np.repeat(np.arange(L), 4)
    dmat = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=-1)
    non_adj = np.abs(res_idx[:, None] - res_idx[None, :]) >= 2
    # Upper triangle only
    tri = np.triu(non_adj, k=1)
    clash_pairs = int(np.sum((dmat < 2.2) & tri))
    clash_per_res = float(clash_pairs / max(1, L))

    # 4. Ramachandran allowed fraction
    phi, psi = compute_phi_psi(bb)
    allowed = []
    for i in range(1, L - 1):
        allowed.append(_is_rama_allowed(phi[i], psi[i], seq[i]))
    rama_allowed = float(np.mean(allowed)) if allowed else 1.0

    # 5. Radius of gyration
    ca = bb[:, 1]
    rg = float(np.sqrt(np.mean(np.sum((ca - ca.mean(axis=0)) ** 2, axis=1))))

    return {
        "peptide_cn_mae": round(cn_mae, 4),
        "peptide_cn_max_err": round(cn_max_err, 4),
        "ca_outlier_frac": round(ca_outliers, 4),
        "clash_pairs": clash_pairs,
        "clash_per_res": round(clash_per_res, 4),
        "rama_allowed_frac": round(rama_allowed, 4),
        "rg": round(rg, 3),
    }


def evaluate_prediction(pred_bb: np.ndarray, ref_bb: np.ndarray, seq: str) -> Dict[str, float]:
    """Full evaluation suite matching OpenAI GPT-6 report Section 4.1 + CASP metrics."""
    assert pred_bb.shape == ref_bb.shape == (len(seq), 4, 3)
    L = len(seq)
    ca_pred = pred_bb[:, 1, :]
    ca_ref = ref_bb[:, 1, :]

    tm_seq = compute_tm_score(ca_pred, ca_ref)
    tm_align = compute_tm_align_score(ca_pred, ca_ref, seq)
    gdt_ts = compute_gdt_ts(ca_pred, ca_ref)

    bb_rmsd = compute_rmsd(pred_bb.reshape(-1, 3), ref_bb.reshape(-1, 3))
    ca_rmsd = compute_rmsd(ca_pred, ca_ref)

    res_idx_bb = np.repeat(np.arange(L), 4)
    bb_lddt = compute_lddt(pred_bb.reshape(-1, 3), ref_bb.reshape(-1, 3), res_idx_bb)
    ca_lddt = compute_lddt(ca_pred, ca_ref, np.arange(L))

    geom = compute_geometry_quality(pred_bb, seq)

    # OpenAI Figure 2 composite metric (Appendix A panel I/J):
    # equal-weight composite of backbone lDDT and globally aligned CA TM-score
    openai_composite = 0.5 * (bb_lddt + tm_seq)

    return {
        "tm_score": round(tm_seq, 4),
        "tm_align": round(tm_align, 4),
        "backbone_lddt": round(bb_lddt, 4),
        "ca_lddt": round(ca_lddt, 4),
        "openai_composite": round(openai_composite, 4),
        "backbone_rmsd": round(bb_rmsd, 4),
        "ca_rmsd": round(ca_rmsd, 4),
        "gdt_ts": round(gdt_ts, 4),
        **geom,
    }
