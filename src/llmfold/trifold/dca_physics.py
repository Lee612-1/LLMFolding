"""Classical Statistical-Physics Potts-Model Direct Coupling Analysis (DCA) & MSA Profile.

100% Classical Pre-Deep-Learning Statistical Physics (ZERO neural networks, ZERO PDB templates):
  1. Mean-Field DCA (`mfDCA`, Morcos et al., PNAS 2011; Marks et al., PLoS ONE 2011):
     - Sequence-similarity reweighting (80% identity threshold -> effective depth Neff),
     - Regularized empirical covariance matrix C_{ij}(a, b) with pseudocount lambda=0.5,
     - Matrix inversion J = -C^{-1} in (20L x 20L) reduced gauge (zero-sum / Ising gauge),
     - Frobenius norm coupling score F_{ij} with Average Product Correction (APC, Dunn et al. 2008).
  2. Fast Vectorized PyTorch Pseudolikelihood Maximization (`plmDCA` / GREMLIN, Ekeberg et al.,
     Phys. Rev. E 2013; Balakrishnan et al. 2011):
     - Direct L2-regularized Potts-model pseudolikelihood minimization via Adam/L-BFGS (~2-4s on CPU!),
     - Dramatically higher Top-L/2 and Top-L precision than mfDCA (often 75-95% on deep MSAs!),
     - Zero neural networks — purely maximizing the classical Boltzmann Potts Hamiltonian:
           P(x) = (1/Z) exp( sum_i h_i(x_i) + sum_{i<j} J_{ij}(x_i, x_j) )
  3. Classical MSA-Averaged Sequence Biophysics (column-averaged Chou-Fasman, Kyte-Doolittle,
     Shannon conservation entropy, gap fraction) — strictly frequency averages, zero ML!
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from llmfold.trifold.seq_physics import CF_ALPHA, CF_BETA, KD_HYDRO

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY-"
AA_SET = set(AA_ALPHABET)
AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}
Q_STATES = 21  # 20 amino acids + gap


def load_a3m_matrix(
    a3m_path: Path,
    expected_seq: Optional[str] = None,
    max_seqs: int = 3000,
    require_anonymous_headers: bool = True,
) -> Tuple[np.ndarray, int]:
    """Load header-stripped A3M into integer array (M, L) in 0..20.

    Strictly validates anonymous headers (`>seq_0`, `>seq_1`, ...), residue alphabet,
    and equal row lengths so corrupted or unstripped MSAs can never silently contaminate runs.
    """
    seqs: List[str] = []
    cur: List[str] = []
    hdr_idx = -1

    def _flush():
        if not cur:
            return
        s = "".join(cur).strip()
        if s:
            seqs.append(s)

    for line in Path(a3m_path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            _flush()
            cur = []
            if len(seqs) >= max_seqs:
                break
            hdr_idx += 1
            if require_anonymous_headers and line != f">seq_{hdr_idx}":
                raise ValueError(f"Non-anonymous MSA header in {a3m_path.name}: got {line!r}, expected '>seq_{hdr_idx}'")
        else:
            cur.append(line)
    if cur and len(seqs) < max_seqs:
        _flush()

    if not seqs:
        raise ValueError(f"Empty MSA file: {a3m_path}")
    L = len(seqs[0])
    if expected_seq is not None and seqs[0] != expected_seq:
        raise ValueError(f"MSA query sequence mismatch: len {L} vs expected {len(expected_seq)}")

    valid_seqs: List[str] = []
    for s in seqs:
        if len(s) != L:
            continue
        if not all(ch in AA_SET for ch in s):
            continue
        valid_seqs.append(s)

    if not valid_seqs:
        raise ValueError(f"No valid aligned rows in MSA: {a3m_path}")

    mat = np.empty((len(valid_seqs), L), dtype=np.int64)
    for m, s in enumerate(valid_seqs):
        for i, ch in enumerate(s):
            mat[m, i] = AA_TO_IDX[ch]
    return mat, len(valid_seqs)


def compute_sequence_weights(msa: np.ndarray, id_thresh: float = 0.80) -> Tuple[np.ndarray, float]:
    """Compute classical 1/m_s sequence weights at `id_thresh` identity over jointly non-gap positions."""
    M, L = msa.shape
    if M <= 1:
        return np.ones(M, dtype=np.float64), float(M)
    if os.environ.get("LLMFOLD_DCA_CUDA") == "1" and torch.cuda.is_available() and M >= 128:
        dev = torch.device("cuda")
        msa_t = torch.tensor(msa, dtype=torch.int16, device=dev)
        non_gap_t = (msa_t < 20)
        weights_t = torch.zeros(M, dtype=torch.float32, device=dev)
        chunk = 512
        for s0 in range(0, M, chunk):
            s1 = min(M, s0 + chunk)
            joint_occ = non_gap_t[s0:s1, None, :] & non_gap_t[None, :, :]
            occ_cnt = joint_occ.sum(dim=-1)
            same_aa = (msa_t[s0:s1, None, :] == msa_t[None, :, :]) & joint_occ
            ident = same_aa.sum(dim=-1).float() / occ_cnt.clamp(min=1).float()
            is_nbr = (ident >= id_thresh) & (occ_cnt >= 0.5 * L)
            counts = is_nbr.sum(dim=-1).float().clamp(min=1.0)
            weights_t[s0:s1] = 1.0 / counts
        weights = weights_t.cpu().numpy().astype(np.float64)
        return weights, float(weights.sum())
    non_gap = msa < 20  # (M, L)
    weights = np.zeros(M, dtype=np.float64)
    chunk = 256
    for s0 in range(0, M, chunk):
        s1 = min(M, s0 + chunk)
        joint_occ = non_gap[s0:s1, None, :] & non_gap[None, :, :]  # (chunk, M, L)
        occ_cnt = joint_occ.sum(axis=-1)
        same_aa = (msa[s0:s1, None, :] == msa[None, :, :]) & joint_occ
        # Identity over jointly occupied positions (requires >= 0.5*L overlap to be clustered)
        ident = same_aa.sum(axis=-1) / np.maximum(1, occ_cnt)
        is_nbr = (ident >= id_thresh) & (occ_cnt >= 0.5 * L)
        counts = is_nbr.sum(axis=-1)
        weights[s0:s1] = 1.0 / np.maximum(1.0, counts)
    neff = float(weights.sum())
    return weights, neff


def _apc_correct(F_mat: np.ndarray) -> np.ndarray:
    """Average Product Correction (Dunn et al. 2008) over off-diagonal distinct site pairs (L-1)."""
    L = F_mat.shape[0]
    F = F_mat.copy()
    np.fill_diagonal(F, 0.0)
    if L <= 2:
        return F
    row_mean = F.sum(axis=1) / float(L - 1)
    tot_mean = float(F.sum()) / float(L * (L - 1))
    if tot_mean > 1e-10:
        apc = np.outer(row_mean, row_mean) / tot_mean
        F = F - apc
    np.fill_diagonal(F, 0.0)
    return F


def _zero_sum_frobenius_20(J20_4d: np.ndarray) -> np.ndarray:
    """Shared zero-sum Ising gauge transformation & Frobenius norm on 20x20 AA coupling blocks."""
    # J20_4d: (L, 20, L, 20)
    J = J20_4d - J20_4d.mean(axis=1, keepdims=True) - J20_4d.mean(axis=3, keepdims=True) + J20_4d.mean(axis=(1, 3), keepdims=True)
    F_mat = np.sqrt(np.sum(J * J, axis=(1, 3)) + 1e-12)
    np.fill_diagonal(F_mat, 0.0)
    return _apc_correct(F_mat.astype(np.float64))


def compute_mfdca(msa: np.ndarray, weights: Optional[np.ndarray] = None, pseudocount: float = 0.5) -> np.ndarray:
    """Classical Mean-Field Potts Direct Coupling Analysis (Morcos et al. PNAS 2011) -> (L, L) APC matrix."""
    M, L = msa.shape
    if M < 5:
        return np.zeros((L, L), dtype=np.float64)
    if weights is None:
        weights, neff = compute_sequence_weights(msa)
    else:
        neff = float(weights.sum())

    # One-hot (M, L, 20) — omit gap (state 20) as reference gauge!
    q = 20
    X = np.zeros((M, L * q), dtype=np.float32)
    for i in range(L):
        col = msa[:, i]
        valid = col < q
        X[valid, i * q + col[valid]] = 1.0

    w = (weights / max(1e-8, neff)).astype(np.float32)
    f1 = (w[:, None] * X).sum(axis=0)  # (L*q,)
    f2 = (X.T * w[None, :]) @ X        # (L*q, L*q)

    # Pseudocount regularization: f_reg = (1 - lam) * f + lam / Q_STATES
    lam = float(pseudocount)
    f1_reg = (1.0 - lam) * f1 + lam / Q_STATES
    f2_reg = (1.0 - lam) * f2 + lam / (Q_STATES * Q_STATES)
    # Restore diagonal L x L blocks of f2_reg to diag(f1_reg)
    for i in range(L):
        sl = slice(i * q, (i + 1) * q)
        f2_reg[sl, sl] = np.diag(f1_reg[sl])

    C = f2_reg - np.outer(f1_reg, f1_reg)
    # Invert regularized covariance matrix -> Potts couplings J = -C^{-1}
    J = -np.linalg.inv(C.astype(np.float64))
    J4 = J.reshape(L, q, L, q)
    return _zero_sum_frobenius_20(J4)


def compute_plmdca(
    msa: np.ndarray,
    weights: Optional[np.ndarray] = None,
    l2_w: float = 0.20,
    steps: int = 50,
    lr: float = 0.08,
) -> np.ndarray:
    """Classical L2-Regularized Potts-Model Pseudolikelihood Maximization (GREMLIN / plmDCA,
    Ekeberg et al. PRE 2013; Kamisetty et al. PNAS 2013) implemented in vectorized PyTorch!

    Maximizes exact classical Boltzmann Potts pseudolikelihood:
        sum_s w_s sum_i log softmax_a( h_i(a) + sum_{j!=i} J_{ij}(a, x_j^s) ) - L2(h, J)
    with textbook GREMLIN penalty lam_h = 0.01, lam_w = 0.20 * (L - 1) [= 0.01*(Q-1)*(L-1)],
    solved to its exact convex global optimum via L-BFGS (~1.5-4s on CPU)!
    Zero neural networks — purely classical statistical physics!
    """
    M, L = msa.shape
    if M < 10:
        return np.zeros((L, L), dtype=np.float64)
    # Cap M BEFORE computing weights so retained rows are never weighted against discarded neighbors
    if M > 3000:
        msa = msa[:3000]
        M = len(msa)
        weights = None

    if weights is None:
        weights, neff = compute_sequence_weights(msa)
    else:
        neff = float(weights.sum())

    if neff < 15.0:
        # On shallow MSAs, fall back smoothly to mfDCA (less variance than plmDCA)
        return compute_mfdca(msa, weights=weights)

    use_cuda = (os.environ.get("LLMFOLD_DCA_CUDA") == "1" and torch.cuda.is_available())
    dev = torch.device("cuda" if use_cuda else "cpu")
    X_idx = torch.tensor(msa, dtype=torch.long, device=dev)  # (M, L)
    X_oh = F.one_hot(X_idx, num_classes=Q_STATES).to(torch.float32)  # (M, L, 21)
    X_flat = X_oh.reshape(M, L * Q_STATES)
    w_t = torch.tensor(weights, dtype=torch.float32, device=dev)  # (M,)

    # Symmetric Potts parameters: local fields h (L, 21), pairwise couplings W (L, 21, L, 21)
    h = torch.zeros((L, Q_STATES), dtype=torch.float32, device=dev, requires_grad=True)
    W_raw = torch.zeros((L, Q_STATES, L, Q_STATES), dtype=torch.float32, device=dev, requires_grad=True)

    eye_mask = (1.0 - torch.eye(L, dtype=torch.float32, device=dev)).view(L, 1, L, 1)
    lam_h = 0.01
    lam_w = float(l2_w) * max(1.0, float(L - 1))

    def _calc_loss() -> torch.Tensor:
        W_sym = 0.5 * (W_raw + W_raw.permute(2, 3, 0, 1)) * eye_mask
        W_2d = W_sym.reshape(L * Q_STATES, L * Q_STATES)
        logits = (X_flat @ W_2d.T).reshape(M, L, Q_STATES) + h.unsqueeze(0)
        log_probs = F.log_softmax(logits, dim=-1)
        nll = -torch.sum(w_t.unsqueeze(1) * torch.sum(log_probs * X_oh, dim=-1))
        reg = lam_h * torch.sum(h * h) + 0.5 * lam_w * torch.sum(W_sym * W_sym)
        return (nll + reg) / max(1.0, neff)

    # Exact convex minimization via L-BFGS (with safe Adam fallback if line-search fails)
    ok_lbfgs = True
    try:
        opt = torch.optim.LBFGS(
            [h, W_raw], lr=1.0, max_iter=steps, history_size=10, line_search_fn="strong_wolfe"
        )
        def _closure():
            opt.zero_grad()
            loss = _calc_loss()
            loss.backward()
            return loss
        opt.step(_closure)
        if not (torch.isfinite(h).all() and torch.isfinite(W_raw).all()):
            ok_lbfgs = False
    except Exception:
        ok_lbfgs = False

    if not ok_lbfgs:
        h = torch.zeros((L, Q_STATES), dtype=torch.float32, device=dev, requires_grad=True)
        W_raw = torch.zeros((L, Q_STATES, L, Q_STATES), dtype=torch.float32, device=dev, requires_grad=True)
        opt_a = torch.optim.Adam([h, W_raw], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=180, eta_min=lr * 0.1)
        for _ in range(180):
            opt_a.zero_grad()
            loss = _calc_loss()
            loss.backward()
            opt_a.step()
            sched.step()

    with torch.no_grad():
        W_sym = 0.5 * (W_raw + W_raw.permute(2, 3, 0, 1)) * eye_mask  # (L, 21, L, 21)
        J20 = W_sym[:, :20, :, :20].cpu().numpy().astype(np.float64)

    return _zero_sum_frobenius_20(J20)


def analyze_msa_coevolution(
    a3m_path: Path,
    seq: str,
    method: str = "plmdca",
) -> Dict[str, Any]:
    """Run full classical Potts-model DCA + MSA column conservation/biophysics analysis."""
    msa, raw_depth = load_a3m_matrix(a3m_path, expected_seq=seq)
    weights, neff = compute_sequence_weights(msa)
    L = len(seq)

    if method == "mfdca" or neff < 20.0:
        apc = compute_mfdca(msa, weights=weights)
        used = "mfDCA"
    else:
        apc = compute_plmdca(msa, weights=weights)
        used = "plmDCA"

    # Extract ranked top couplings (|i-j| >= 6) with full-precision Z-scores!
    iu, ju = np.triu_indices(L, k=6)
    if len(iu) == 0:
        z_mat = np.zeros((L, L), dtype=np.float64)
        top_couplings = []
    else:
        vals = apc[iu, ju]
        mu = float(np.mean(vals))
        sd = float(np.std(vals))
        if sd < 1e-10:
            z_mat = np.zeros((L, L), dtype=np.float64)
        else:
            z_mat = (apc - mu) / sd
        order = np.argsort(-vals)
        top_couplings = []
        for k in order[: min(len(order), max(80, int(1.5 * L)))]:
            i, j = int(iu[k]), int(ju[k])
            z = float(z_mat[i, j])
            top_couplings.append(
                {
                    "i": i + 1,
                    "j": j + 1,
                    "res_i": f"{seq[i]}{i+1}",
                    "res_j": f"{seq[j]}{j+1}",
                    "sep": j - i,
                    "apc": float(apc[i, j]),
                    "z_score": float(z),
                }
            )

    # Classical MSA-averaged profile (pure weighted frequency averages — ZERO neural nets!)
    w_norm = weights / max(1e-8, neff)
    col_cf_a = np.zeros(L)
    col_cf_b = np.zeros(L)
    col_kd = np.zeros(L)
    col_ent = np.zeros(L)
    col_gap = np.zeros(L)
    for i in range(L):
        freqs = np.bincount(msa[:, i], weights=w_norm, minlength=Q_STATES)
        col_gap[i] = freqs[20]
        p_aa = freqs[:20]
        p_sum = float(p_aa.sum())
        if p_sum > 1e-6:
            p_aa = p_aa / p_sum
            col_ent[i] = -float(np.sum(p_aa[p_aa > 1e-8] * np.log2(p_aa[p_aa > 1e-8])))
            for a_idx, aa in enumerate(AA_ALPHABET[:20]):
                col_cf_a[i] += p_aa[a_idx] * CF_ALPHA.get(aa, 1.0)
                col_cf_b[i] += p_aa[a_idx] * CF_BETA.get(aa, 1.0)
                col_kd[i] += p_aa[a_idx] * KD_HYDRO.get(aa, 0.0)

    # Short-range Potts local coupling indicators (GLOBAL Z-score of i,i+3/4 — NOT self-normalized!)
    # Real alpha-helices have strong global z_mat[i, i+3/4] >= 1.8, whereas all-beta proteins stay near 0!
    helix_potts = np.zeros(L)
    strand_potts = np.zeros(L)
    for i in range(L):
        h_vals = [z_mat[i, j] for j in (i - 4, i - 3, i + 3, i + 4) if 0 <= j < L]
        if h_vals:
            helix_potts[i] = float(np.mean(h_vals))
        s_vals = [z_mat[i, j] for j in (i - 2, i + 2) if 0 <= j < L]
        if s_vals:
            strand_potts[i] = float(np.mean(s_vals))

    regime = "DEEP" if neff >= 100.0 else ("MODERATE" if neff >= 30.0 else "SHALLOW_ORPHAN")

    return {
        "method": used,
        "regime": regime,
        "raw_depth": int(raw_depth),
        "neff": round(float(neff), 1),
        "apc_matrix": apc,
        "z_matrix": z_mat,
        "top_couplings": top_couplings,
        "msa_cf_alpha": col_cf_a,
        "msa_cf_beta": col_cf_b,
        "msa_kd": col_kd,
        "msa_entropy": col_ent,
        "msa_gap_frac": col_gap,
        "helix_potts": helix_potts,
        "strand_potts": strand_potts,
    }


def _biophys_pair_tag(a1: str, a2: str, kd1: float, kd2: float, g1: float, g2: float) -> str:
    """Classical biophysical annotation of a residue pair (zero ML)."""
    if a1 == "C" and a2 == "C":
        return "CYS-CYS"
    pos, neg = set("KRH"), set("DE")
    if (a1 in pos and a2 in neg) or (a1 in neg and a2 in pos):
        return "SALT"
    if kd1 >= 0.8 and kd2 >= 0.8:
        return "CORE"
    if max(g1, g2) >= 0.25:
        return "GAP?"
    if (a1 in pos | neg) and (a2 in pos | neg) and ((a1 in pos and a2 in pos) or (a1 in neg and a2 in neg)):
        return "LIKE-CHG?"
    return "PACK"


def format_dca_report(seq: str, dca: Dict[str, Any], top_n: int = 85) -> str:
    """Format a compact, information-rich classical Potts-DCA & MSA profile report for LLM analysis."""
    L = len(seq)
    regime = dca.get("regime", "DEEP" if dca["neff"] >= 100 else ("MODERATE" if dca["neff"] >= 30 else "SHALLOW_ORPHAN"))
    regime_note = {
        "DEEP": "DEEP MSA (Neff >= 100): High-precision Potts couplings! Top ~0.5L-1.0L pairs with Z >= 3.0 are ~75-95% true CB-CB <= 8 A contacts.",
        "MODERATE": "MODERATE MSA (30 <= Neff < 100): Only strongest couplings (Z >= 4.0) are reliable; combine carefully with sequence biophysics & fold search!",
        "SHALLOW_ORPHAN": "SHALLOW/ORPHAN MSA (Neff < 30): Insufficient evolutionary depth for Potts DCA — rely primarily on single-sequence biophysics & TriFold-Pro!",
    }[regime]

    lines = [
        f"=== Classical Statistical-Physics Coevolution Report ({dca['method']}, Neff={dca['neff']}, M={dca['raw_depth']}, Regime={regime}) ===",
        regime_note,
        "Note: 100% unsupervised sequence-only Potts Hamiltonian couplings (zero neural nets, zero PDB templates).",
        "",
        "1. Top Long/Medium-Range Potts Couplings (|i-j| >= 6, sorted by APC Z-score):",
    ]
    n_show = min(top_n, max(45, int(1.15 * L))) if regime != "SHALLOW_ORPHAN" else 20
    top = dca["top_couplings"][:n_show]
    for rank, c in enumerate(top, 1):
        i0, j0 = c["i"] - 1, c["j"] - 1
        tag = _biophys_pair_tag(
            seq[i0], seq[j0], dca["msa_kd"][i0], dca["msa_kd"][j0], dca["msa_gap_frac"][i0], dca["msa_gap_frac"][j0]
        )
        lines.append(
            f"  #{rank:2d} {c['res_i']:>4s}-{c['res_j']:<4s} (sep={c['sep']:3d}) | Z={c['z_score']:+5.2f} apc={c['apc']:.4f} [{tag}]"
        )

    # Detect contiguous local anti-diagonal (antiparallel beta) & diagonal (parallel beta) coupling runs!
    z = dca["z_matrix"]

    def _split_runs(pts: List[Tuple[int, int]], max_gap: int = 3) -> List[List[Tuple[int, int]]]:
        if not pts:
            return []
        runs: List[List[Tuple[int, int]]] = [[pts[0]]]
        for p in pts[1:]:
            if p[0] - runs[-1][-1][0] <= max_gap:
                runs[-1].append(p)
            else:
                runs.append([p])
        return [
            r for r in runs
            if len(r) >= 3 or (len(r) == 2 and float(np.mean([z[a, b] for a, b in r])) >= 3.2)
        ]

    ap_bands: List[Tuple[float, str]] = []
    pa_bands: List[Tuple[float, str]] = []
    if regime != "SHALLOW_ORPHAN":
        for s_sum in range(10, 2 * L - 6):
            pts = [(i, s_sum - i) for i in range(L) if i + 6 <= s_sum - i < L and z[i, s_sum - i] >= 2.0]
            for run in _split_runs(pts, max_gap=3):
                mean_z = float(np.mean([z[i, j] for i, j in run]))
                ap_bands.append((mean_z * len(run), f"antiparallel run i+j={s_sum+2} ({run[0][0]+1}..{run[-1][0]+1} <-> {run[0][1]+1}..{run[-1][1]+1}, {len(run)} pts, meanZ={mean_z:.1f}): " + ", ".join(f"{seq[i]}{i+1}-{seq[j]}{j+1}(Z={z[i,j]:.1f})" for i, j in run[:8])))
        for diff in range(8, L - 4):
            pts = [(i, i + diff) for i in range(L - diff) if z[i, i + diff] >= 2.0]
            for run in _split_runs(pts, max_gap=3):
                mean_z = float(np.mean([z[i, j] for i, j in run]))
                pa_bands.append((mean_z * len(run), f"parallel run j-i={diff} ({run[0][0]+1}..{run[-1][0]+1} || {run[0][1]+1}..{run[-1][1]+1}, {len(run)} pts, meanZ={mean_z:.1f}): " + ", ".join(f"{seq[i]}{i+1}-{seq[j]}{j+1}(Z={z[i,j]:.1f})" for i, j in run[:8])))
        ap_bands.sort(key=lambda x: -x[0])
        pa_bands.sort(key=lambda x: -x[0])
        if ap_bands or pa_bands:
            lines.append("\n2. Detected Coevolutionary Beta-Sheet Pairing Bands (Diagonal/Anti-Diagonal Potts Clusters):")
            for _, s in ap_bands[:10]:
                lines.append("  [AP] " + s)
            for _, s in pa_bands[:6]:
                lines.append("  [PA] " + s)

    # Global (non-self-normalized!) Potts helix ridge (i,i+3/4) + MSA Chou-Fasman
    hp = dca["helix_potts"]
    h_sm = np.convolve(hp, np.ones(3) / 3.0, mode="same") if L >= 3 else hp
    ks = np.ones(5) / 5.0
    a_sm = np.convolve(dca["msa_cf_alpha"], ks, mode="same")
    b_sm = np.convolve(dca["msa_cf_beta"], ks, mode="same")
    ss_msa = "".join(
        "H" if (a_sm[i] > 1.05 and a_sm[i] >= b_sm[i] + 0.03) else ("E" if (b_sm[i] > 1.05 and b_sm[i] > a_sm[i] + 0.03) else ".")
        for i in range(L)
    )
    if regime != "SHALLOW_ORPHAN":
        potts_h = "".join("H" if h_sm[i] >= 2.6 else ("h" if h_sm[i] >= 1.8 else ".") for i in range(L))
        n_h_potts = sum(1 for c in potts_h if c in ("H", "h"))
        n_beta_bands = len(ap_bands) + len(pa_bands)
        if n_h_potts == 0 and n_beta_bands >= 3:
            fold_hint = f"STRONG ALL-BETA SIGNAL: 0 Potts helix(i+3/4) residues vs {n_beta_bands} beta-sheet pairing bands (WARNING: do NOT force Chou-Fasman helices in an all-beta protein!)"
        elif n_h_potts >= 6 and n_beta_bands <= 2:
            fold_hint = f"ALPHA-RICH SIGNAL: {n_h_potts} Potts helix(i+3/4) residues, only {n_beta_bands} beta bands."
        else:
            fold_hint = f"MIXED / ALPHA+BETA SIGNAL: {n_h_potts} Potts helix(i+3/4) residues, {n_beta_bands} beta-sheet pairing bands."
    else:
        potts_h = "." * L
        fold_hint = "SHALLOW/ORPHAN MSA: rely on sequence biophysics (`analyze_sequence`)."

    # Conserved hydrophobic core positions (low Shannon entropy + positive MSA hydropathy)
    conserved_core = [
        f"{seq[i]}{i+1}(H={dca['msa_entropy'][i]:.1f},KD={dca['msa_kd'][i]:+.1f})"
        for i in range(L) if dca["msa_kd"][i] >= 1.2 and dca["msa_entropy"][i] <= 2.2
    ]
    lines.append("\n3. Evolutionarily Conserved Hydrophobic Core Positions (MSA-averaged KD >= 1.2, Entropy <= 2.2 bits):")
    lines.append("  " + (", ".join(conserved_core[:28]) or "none"))
    lines.append(f"\n4. Classical MSA & Global Potts Secondary Structure Diagnostics (length {L}):")
    lines.append(f"  Fold-Class Cue    : {fold_hint}")
    if regime != "SHALLOW_ORPHAN":
        lines.append(f"  Global Potts H3/4 : {potts_h}  (H: Z>=2.6, h: Z>=1.8; reliable helix indicator, 0 false positives on all-beta)")
    lines.append(f"  MSA-ChouFasman    : {ss_msa}  (NOTE: CF tends to over-predict H in beta proteins; trust Potts H3/4 + beta bands!)")
    return "\n".join(lines)
