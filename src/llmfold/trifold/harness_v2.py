"""Phase 1.3 Clean Multi-Hypothesis Folding Harness (gpt-6.2-astra vs Matched-NoLLM).

Designed strictly to Codex Review #6 specifications:
  1. Single common immutable physical + plmDCA evidence ranker (`score_candidate_common`)
     that NEVER sees LLM-emitted self-reward weights.
  2. Strictly matched 0-LLM control (`Matched-NoLLM`): same H=4 hypotheses x B=32 GPU starts
     x 2 rounds, using real `helix_potts`, automatic Potts beta-band extraction, and
     deterministic Round-2 violation-pruning + emergent H-bond promotion.
  3. Clean 2x2 ablation support: (Deterministic vs LLM Proposer) x (Deterministic vs LLM Refiner).
  4. Full replayability logging (raw prompts, responses, tokens, latencies, FoldBeliefs).
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from openai import OpenAI

from llmfold.trifold.dca_physics import KD_HYDRO, format_dca_report
from llmfold.trifold.frame_gas_gpu import compute_dihedrals_batch, solve_frame_gas_gpu
from llmfold.trifold.schema import BetaPairing, FoldBelief, ResidueContact, SSEElement


def _virtual_cb_np(bb: np.ndarray, seq: str) -> np.ndarray:
    N, CA, C = bb[:, 0], bb[:, 1], bb[:, 2]
    b, c = CA - N, C - CA
    cb = -0.58273431 * np.cross(b, c) + 0.56802827 * b - 0.54067466 * c + CA
    for i, aa in enumerate(seq):
        if aa == "G":
            cb[i] = CA[i]
    return cb


def _rg_np(ca: np.ndarray) -> float:
    ctr = ca.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum((ca - ctr) ** 2, axis=-1))))


def extract_potts_beta_bands(dca: Dict[str, Any], L: int, z_thresh: float = 2.4) -> List[BetaPairing]:
    """Deterministic unsupervised extractor of antiparallel & parallel beta-strand registers from z_matrix."""
    z = np.asarray(dca["z_matrix"], dtype=np.float64)
    bps: List[BetaPairing] = []

    def _split_runs(pts: List[Tuple[int, int]], max_gap: int = 3) -> List[List[Tuple[int, int]]]:
        if not pts:
            return []
        runs = [[pts[0]]]
        for p in pts[1:]:
            if p[0] - runs[-1][-1][0] <= max_gap:
                runs[-1].append(p)
            else:
                runs.append([p])
        return runs

    # Antiparallel bands: i + j = s (constant sum)
    anti_cands = []
    for s in range(6, 2 * L - 6):
        pts = []
        for i in range(max(0, s - L + 1), min(L, (s - 5) // 2 + 1)):
            j = s - i
            if j - i >= 6 and z[i, j] >= z_thresh:
                pts.append((i, j))
        for run in _split_runs(pts, max_gap=3):
            if len(run) >= 3:
                score = float(np.mean([z[a, b] for a, b in run]) * math.sqrt(len(run)))
                # Fill 1-step contiguous ladder between run[0] and run[-1]
                i0, i1 = run[0][0], run[-1][0]
                filled = [(k + 1, s - k + 1) for k in range(i0, i1 + 1) if 0 <= k < L and 0 <= s - k < L and (s - k) - k >= 5]
                anti_cands.append((score, "antiparallel", filled))

    # Parallel bands: j - i = d (constant diff)
    para_cands = []
    for d in range(12, L - 3):
        pts = [(i, i + d) for i in range(0, L - d) if z[i, i + d] >= z_thresh]
        for run in _split_runs(pts, max_gap=3):
            if len(run) >= 3:
                score = float(np.mean([z[a, b] for a, b in run]) * math.sqrt(len(run)))
                i0, i1 = run[0][0], run[-1][0]
                filled = [(k + 1, k + d + 1) for k in range(i0, i1 + 1) if 0 <= k < L and 0 <= k + d < L]
                para_cands.append((score, "parallel", filled))

    all_cands = sorted(anti_cands + para_cands, key=lambda x: -x[0])
    used_pairs = set()
    for idx, (sc, ori, pairs) in enumerate(all_cands):
        pset = set(pairs)
        if len(pset & used_pairs) > 1 or len(pairs) < 3:
            continue
        used_pairs.update(pset)
        bps.append(BetaPairing(
            strand1=f"P{idx+1}a", strand2=f"P{idx+1}b", orientation=ori,
            pairs=pairs, confidence=min(0.95, 0.5 + 0.1 * sc),
        ))
        if len(bps) >= 6:
            break
    return bps


def extract_unsupervised_potts_sse(dca: Dict[str, Any], seq: str) -> Tuple[List[SSEElement], List[BetaPairing]]:
    """Fixed unsupervised Potts SSE + beta-band parser using REAL `helix_potts` & z_matrix bands!"""
    L = len(seq)
    h34 = np.asarray(dca.get("helix_potts", np.zeros(L)), dtype=np.float64)
    a_cf = np.convolve(np.asarray(dca["msa_cf_alpha"], dtype=np.float64), np.ones(5) / 5.0, mode="same")
    b_cf = np.convolve(np.asarray(dca["msa_cf_beta"], dtype=np.float64), np.ones(5) / 5.0, mode="same")
    bps = extract_potts_beta_bands(dca, L, z_thresh=2.4)

    chars = ["C"] * L
    for i in range(L):
        if h34[i] >= 1.55 or (h34[i] >= 1.05 and a_cf[i] > 1.06):
            chars[i] = "H"
        elif b_cf[i] > 1.05 and h34[i] < 0.95:
            chars[i] = "E"
    # Promote residues in high-confidence Potts beta bands to E (unless strong helix)
    for bp in bps:
        for i1, j1 in bp.pairs:
            for k in (i1 - 1, j1 - 1):
                if 0 <= k < L and h34[k] < 1.35:
                    chars[k] = "E"

    elems: List[SSEElement] = []
    i, hc, ec = 0, 0, 0
    while i < L:
        if chars[i] == "C":
            i += 1
            continue
        j = i
        while j < L and chars[j] == chars[i]:
            j += 1
        if j - i >= (4 if chars[i] == "H" else 3):
            if chars[i] == "H":
                hc += 1
                elems.append(SSEElement(id=f"H{hc}", ss_type="H", start=i + 1, end=j, confidence=0.75))
            else:
                ec += 1
                elems.append(SSEElement(id=f"E{ec}", ss_type="E", start=i + 1, end=j, confidence=0.75))
        i = j
    return elems, bps


def _base_dca_contacts(
    dca: Dict[str, Any],
    L: int,
    frac: float = 1.05,
    z_min: float = 1.6,
    d_max: float = 8.2,
    lr_boost: float = 1.0,
) -> List[ResidueContact]:
    dca_top = [c for c in dca["top_couplings"] if abs(c["j"] - c["i"]) >= 6]
    k = int(round(frac * L))
    out: List[ResidueContact] = []
    for c in dca_top[:k]:
        if c["z_score"] < z_min:
            break
        w = min(2.0, max(0.35, (float(c["z_score"]) - 1.2) / 2.2))
        if abs(c["j"] - c["i"]) >= 12:
            w *= lr_boost
        out.append(ResidueContact(i=int(c["i"]), j=int(c["j"]), d_min=3.5, d_max=d_max, atom="CB", weight=float(w)))
    return out


def score_candidate_common(bb: np.ndarray, seq: str, dca: Dict[str, Any]) -> Dict[str, float]:
    """Single immutable hypothesis-independent physical + plmDCA evidence ranker (`E_common`).

    NEVER sees LLM-invented self-reward weights or hypothesis-specific subsets.
    Lower `total` is better.
    """
    L = len(seq)
    N, CA, C, O = bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3]
    CB = _virtual_cb_np(bb, seq)

    # 1. Covalent & steric validity
    d_cn = np.linalg.norm(C[:-1] - N[1:], axis=-1)
    d_caca = np.linalg.norm(CA[:-1] - CA[1:], axis=-1)
    e_cov = float(15.0 * np.mean((d_cn - 1.329) ** 2) + 4.0 * np.mean((d_caca - 3.805) ** 2))

    ii3, jj3 = np.triu_indices(L, k=3)
    d_ca3 = np.linalg.norm(CA[ii3] - CA[jj3], axis=-1)
    d_cb3 = np.linalg.norm(CB[ii3] - CB[jj3], axis=-1)
    e_clash = float((np.sum(np.maximum(0.0, 3.65 - d_ca3) ** 2) + np.sum(np.maximum(0.0, 3.40 - d_cb3) ** 2)) / L)

    # 2. Backbone Ramachandran & universal CA virtual-dihedral chirality
    def _dihed(p0, p1, p2, p3):
        b0 = -(p1 - p0); b1 = p2 - p1; b2 = p3 - p2
        b1 = b1 / (np.linalg.norm(b1, axis=-1, keepdims=True) + 1e-8)
        v = b0 - np.sum(b0 * b1, axis=-1, keepdims=True) * b1
        w = b2 - np.sum(b2 * b1, axis=-1, keepdims=True) * b1
        return np.arctan2(np.sum(np.cross(b1, v) * w, axis=-1), np.sum(v * w, axis=-1) + 1e-8)

    phi = _dihed(C[:-1], N[1:], CA[1:], C[1:])
    psi = _dihed(N[:-1], CA[:-1], C[:-1], N[1:])
    non_gly = np.array([aa != "G" for aa in seq[1:-1]])
    if non_gly.any():
        pm, qm = phi[:-1][non_gly], psi[1:][non_gly]
        da = 1.0 - np.cos(pm - math.radians(-63.0)) + 1.0 - np.cos(qm - math.radians(-43.0))
        db = 1.0 - np.cos(pm - math.radians(-122.0)) + 1.0 - np.cos(qm - math.radians(130.0))
        dp = 1.0 - np.cos(pm - math.radians(-70.0)) + 1.0 - np.cos(qm - math.radians(145.0))
        dl = 1.0 - np.cos(pm - math.radians(58.0)) + 1.0 - np.cos(qm - math.radians(38.0)) + 0.65
        m_arr = np.stack([-4.0 * da, -4.0 * db, -4.0 * dp, -4.0 * dl], axis=-1)
        m_max = np.max(m_arr, axis=-1)
        lse = m_max + np.log(np.sum(np.exp(m_arr - m_max[:, None]), axis=-1))
        e_rama = float(np.mean(-0.25 * lse))
    else:
        e_rama = 0.0

    # 3. Immutable top-0.85L plmDCA Cauchy-Huber agreement (delta = 3.5 A)
    ref_cts = _base_dca_contacts(dca, L, frac=0.85, z_min=1.8, d_max=8.2)
    if ref_cts:
        ci = np.array([c.i - 1 for c in ref_cts], dtype=int)
        cj = np.array([c.j - 1 for c in ref_cts], dtype=int)
        cw = np.array([c.weight for c in ref_cts], dtype=np.float64)
        d_c = np.linalg.norm(CB[ci] - CB[cj], axis=-1)
        err = np.maximum(0.0, d_c - 8.2) + np.maximum(0.0, 3.5 - d_c)
        s2 = 3.5 * 3.5
        cauchy = s2 * np.log1p((err * err) / s2)
        e_dca = float(np.sum(cw * cauchy) / (np.sum(cw) + 1e-8))
        dca_sat = float(np.mean(d_c <= 9.0))
    else:
        e_dca = 0.0
        dca_sat = 0.0

    # 4. Emergent backbone H-bonds with strict physical donor/acceptor valence cap (<= 1 per N/O)
    # Prevents accidental tight packing from racking up fake H-bond counts!
    d_hb_h = np.linalg.norm(O[:-4] - N[4:], axis=-1) if L >= 5 else np.array([])
    n_hb_h = float(np.sum((d_hb_h >= 2.55) & (d_hb_h <= 3.35)))
    ii5, jj5 = np.triu_indices(L, k=5)
    d_on = np.linalg.norm(O[ii5] - N[jj5], axis=-1)
    d_no = np.linalg.norm(N[ii5] - O[jj5], axis=-1)
    hb_o_used = np.zeros(L, dtype=np.float64)
    hb_n_used = np.zeros(L, dtype=np.float64)
    for idx_k in np.where((d_on >= 2.55) & (d_on <= 3.35))[0]:
        a, b = int(ii5[idx_k]), int(jj5[idx_k])
        hb_o_used[a] = 1.0
        hb_n_used[b] = 1.0
    for idx_k in np.where((d_no >= 2.55) & (d_no <= 3.35))[0]:
        a, b = int(ii5[idx_k]), int(jj5[idx_k])
        hb_n_used[a] = 1.0
        hb_o_used[b] = 1.0
    n_hb_b = float(0.5 * (hb_o_used.sum() + hb_n_used.sum()))
    hb_per_res = (n_hb_h + n_hb_b) / float(L)

    # 4b. Calibrated negative-Z non-contact check (z < -0.55, |i-j| >= 12 -> penalize folding below 8.5A)
    z_mat = np.asarray(dca["z_matrix"], dtype=np.float64)
    ii12, jj12 = np.triu_indices(L, k=12)
    neg_m = z_mat[ii12, jj12] < -0.55
    if neg_m.any():
        d_neg = np.linalg.norm(CB[ii12[neg_m]] - CB[jj12[neg_m]], axis=-1)
        e_neg = float(np.mean(np.maximum(0.0, 8.5 - d_neg) ** 2))
    else:
        e_neg = 0.0

    # Emergent CA virtual dihedral right-handedness + emergent Chothia beta-sheet twist
    # (100% hypothesis-independent: inferred purely from the candidate 3D backbone phi/psi!)
    e_chiral = 0.0
    if L >= 4:
        alpha_ca = _dihed(CA[:-3], CA[1:-2], CA[2:-1], CA[3:])
        # Residues in helical phi/psi vs extended phi/psi (indices 1..L-2)
        p_deg = np.degrees(phi[:-1]); q_deg = np.degrees(psi[1:])
        is_h_em = (p_deg > -105) & (p_deg < -30) & (q_deg > -75) & (q_deg < -10)
        is_e_em = (p_deg > -170) & (p_deg < -75) & ((q_deg > 80) | (q_deg < -160))
        h_m = is_h_em[:-1] & is_h_em[1:]
        e_m = is_e_em[:-1] & is_e_em[1:]
        if h_m.any():
            e_chiral += float(np.mean(1.0 - np.cos(alpha_ca[h_m] - math.radians(51.0))))
        if e_m.any():
            e_chiral += float(np.mean(1.0 - np.cos(alpha_ca[e_m] - math.radians(-155.0))))
        # Emergent Chothia right-handed beta-sheet twist (67/69 = 97.1% native have stp < 0, median -0.28!)
        e_full = np.zeros(L, dtype=bool)
        e_full[1:-1] = is_e_em
        e_runs: List[Tuple[int, int]] = []
        s_run = None
        for k_idx in range(L + 1):
            if k_idx < L and e_full[k_idx]:
                if s_run is None:
                    s_run = k_idx
            elif s_run is not None:
                if k_idx - s_run >= 3:
                    e_runs.append((s_run, k_idx))
                s_run = None
        if len(e_runs) >= 2:
            D_ca_em = np.linalg.norm(CA[:, None, :] - CA[None, :, :], axis=-1)
            tw_sum, tw_w = 0.0, 0.0
            for a_i in range(len(e_runs)):
                s1, e1 = e_runs[a_i]
                for b_i in range(a_i + 1, len(e_runs)):
                    s2, e2 = e_runs[b_i]
                    if s2 < e1 + 2:
                        continue
                    d12 = D_ca_em[s1:e1, s2:e2]
                    m_min = float(np.mean(np.min(d12, axis=-1)))
                    if m_min < 6.0:
                        u1 = CA[e1 - 1] - CA[s1]; u1 /= (np.linalg.norm(u1) + 1e-8)
                        u2 = CA[e2 - 1] - CA[s2]; u2 /= (np.linalg.norm(u2) + 1e-8)
                        if float(np.dot(u1, u2)) < 0.0:
                            u2 = -u2
                        v12 = 0.5 * (CA[s2] + CA[e2 - 1]) - 0.5 * (CA[s1] + CA[e1 - 1])
                        v12 /= (np.linalg.norm(v12) + 1e-8)
                        stp = float(np.dot(np.cross(u1, u2), v12))
                        tw_sum += max(0.0, stp + 0.14) ** 2
                        tw_w += 1.0
            if tw_w > 0.0:
                e_chiral += 5.0 * tw_sum / tw_w

    # 5. Hydrophobic burial correlation (zero Rg bias!)
    D_cb = np.linalg.norm(CB[:, None, :] - CB[None, :, :], axis=-1)
    burial = np.sum((D_cb > 1e-3) & (D_cb <= 10.0), axis=-1).astype(np.float64)
    kd = np.asarray(dca.get("msa_kd", [KD_HYDRO.get(a, 0.0) for a in seq]), dtype=np.float64)
    if np.std(burial) > 1e-5 and np.std(kd) > 1e-5:
        corr_bur = float(np.corrcoef(burial, kd)[0, 1])
    else:
        corr_bur = 0.0

    # Frozen linear combination (calibrated on physical energy scale)
    total = (
        5.0 * e_cov
        + 6.0 * e_clash
        + 1.2 * e_rama
        + 2.5 * e_chiral
        + 12.0 * e_dca
        + 2.5 * e_neg
        - 3.5 * hb_per_res
        - 1.5 * corr_bur
    )
    return {
        "total": float(total),
        "e_cov": float(e_cov),
        "e_clash": float(e_clash),
        "e_rama": float(e_rama),
        "e_chiral": float(e_chiral),
        "e_dca": float(e_dca),
        "dca_sat": float(dca_sat),
        "hb_per_res": float(hb_per_res),
        "n_hb_h": float(n_hb_h),
        "n_hb_b": float(n_hb_b),
        "corr_bur": float(corr_bur),
        "rg": _rg_np(CA),
    }


def _generic_band_separation_contacts(dca: Dict[str, Any], L: int) -> List[ResidueContact]:
    """Generic unsupervised domain/rod separation rule (fairly available to 0-LLM control!).
    If long-range plmDCA coupling density at |i-j| >= max(35, L//2) is near zero (<=1 high-Z pair),
    add soft non-contact lower bounds (d_CA >= 22 A) between distant uncoupled segments."""
    if L < 70:
        return []
    z = np.asarray(dca["z_matrix"], dtype=np.float64)
    sep_cut = max(35, L // 2)
    ii, jj = np.triu_indices(L, k=sep_cut)
    n_strong_lr = int(np.sum(z[ii, jj] >= 3.0))
    if n_strong_lr > 1:
        return []
    out: List[ResidueContact] = []
    step = max(12, L // 8)
    for a in range(5, L - sep_cut, step):
        for b in range(a + sep_cut, L - 4, step):
            if z[a, b] < 1.5:
                out.append(ResidueContact(i=a + 1, j=b + 1, d_min=24.0, d_max=300.0, atom="CA", weight=1.0, kind="non_contact"))
    return out


def build_deterministic_hypotheses(tid: str, seq: str, dca: Dict[str, Any]) -> List[Tuple[FoldBelief, str, float]]:
    """Strictly matched 0-LLM Round-1 proposer (H=4 structured hypotheses covering precision/recall + generic rod separation)."""
    L = len(seq)
    sse, bps = extract_unsupervised_potts_sse(dca, seq)
    sse_strict = [e for e in sse if (e.end - e.start + 1) >= (5 if e.ss_type == "H" else 4)]
    sep_cts = _generic_band_separation_contacts(dca, L)
    return [
        (FoldBelief(hypothesis_id=f"{tid}_D1", fold_summary="det 0.65L huber + Potts SSE/BP",
                    sse=sse, beta_pairings=bps, contacts=_base_dca_contacts(dca, L, 0.65, 2.0, 8.0) + sep_cts), "huber", 4.0),
        (FoldBelief(hypothesis_id=f"{tid}_D2", fold_summary="det 0.80L huber + Potts SSE/BP",
                    sse=sse, beta_pairings=bps, contacts=_base_dca_contacts(dca, L, 0.80, 1.8, 8.2) + sep_cts), "huber", 3.5),
        (FoldBelief(hypothesis_id=f"{tid}_D3", fold_summary="det 1.00L huber + Potts SSE/BP",
                    sse=sse, beta_pairings=bps, contacts=_base_dca_contacts(dca, L, 1.00, 1.6, 8.2)), "huber", 3.5),
        (FoldBelief(hypothesis_id=f"{tid}_D4", fold_summary="det 0.90L LR-boost cauchy",
                    sse=sse_strict, beta_pairings=bps, contacts=_base_dca_contacts(dca, L, 0.90, 1.7, 8.2, lr_boost=1.35) + sep_cts), "cauchy", 3.0),
    ]


def _extract_emergent_bp_from_bb(bb: np.ndarray, L: int) -> List[BetaPairing]:
    """Detect emergent cross-strand backbone H-bond ladders in a folded 3D candidate."""
    N, O, CA = bb[:, 0], bb[:, 3], bb[:, 1]
    ii, jj = np.triu_indices(L, k=5)
    d_hb = np.minimum(np.linalg.norm(O[ii] - N[jj], axis=-1), np.linalg.norm(N[ii] - O[jj], axis=-1))
    d_ca = np.linalg.norm(CA[ii] - CA[jj], axis=-1)
    mask = (d_hb <= 3.45) & (d_ca <= 5.8)
    hits = set(zip(ii[mask].tolist(), jj[mask].tolist()))
    if not hits:
        return []
    # Group into antiparallel (i+j const) or parallel (j-i const) ladders of len >= 3
    by_sum: Dict[int, List[Tuple[int, int]]] = {}
    by_diff: Dict[int, List[Tuple[int, int]]] = {}
    for a, b in hits:
        by_sum.setdefault(a + b, []).append((a, b))
        by_diff.setdefault(b - a, []).append((a, b))
    bps: List[BetaPairing] = []
    idx = 0
    for ori, grp in [("antiparallel", by_sum), ("parallel", by_diff)]:
        for _, pts in sorted(grp.items(), key=lambda kv: -len(kv[1])):
            pts = sorted(pts)
            if len(pts) >= 3 and (pts[-1][0] - pts[0][0]) <= len(pts) + 3:
                idx += 1
                bps.append(BetaPairing(
                    strand1=f"EM{idx}a", strand2=f"EM{idx}b", orientation=ori,
                    pairs=[(a + 1, b + 1) for a, b in pts], confidence=0.8,
                ))
                if len(bps) >= 5:
                    break
    return bps


def deterministic_refine_hypotheses(
    tid: str,
    seq: str,
    dca: Dict[str, Any],
    r1_top4: List[Dict[str, Any]],
) -> List[Tuple[FoldBelief, str, float, Optional[np.ndarray]]]:
    """Strictly matched 0-LLM Round-2 refiner (H=4 refined hypotheses)."""
    L = len(seq)
    out: List[Tuple[FoldBelief, str, float, Optional[np.ndarray]]] = []
    for k, cand in enumerate(r1_top4[:4]):
        bb = cand["bb"]
        cb = _virtual_cb_np(bb, seq)
        base_b: FoldBelief = cand["belief"]
        # Identify top-15% most violated contacts and downweight them (outlier pruning)
        dists = []
        for c in base_b.contacts:
            d = float(np.linalg.norm(cb[c.i - 1] - cb[c.j - 1]))
            dists.append((d - c.d_max, c))
        dists.sort(key=lambda x: -x[0])
        n_prune = max(1, int(0.15 * len(dists)))
        pruned_pairs = {(c.i, c.j) for viol, c in dists[:n_prune] if viol > 2.2}
        new_cts = []
        for c in base_b.contacts:
            w = c.weight * (0.25 if (c.i, c.j) in pruned_pairs else 1.0)
            new_cts.append(ResidueContact(i=c.i, j=c.j, d_min=c.d_min, d_max=c.d_max, atom=c.atom, weight=w))
        em_bp = _extract_emergent_bp_from_bb(bb, L)
        # Merge non-overlapping emergent beta-pairings onto parent BPs (never discard new ladders!)
        existing_pairs = {p for bp in base_b.beta_pairings for p in bp.pairs}
        merged_bp = list(base_b.beta_pairings)
        for ebp in em_bp:
            if len(set(ebp.pairs) & existing_pairs) <= 1:
                merged_bp.append(ebp)
                existing_pairs.update(ebp.pairs)
        # On child k==2, test a generic +1 register shift on the weakest/longest beta pairing (parity with LLM register edits!)
        if k == 2 and merged_bp:
            shifted = []
            for b_idx, bp in enumerate(merged_bp):
                if b_idx == len(merged_bp) - 1:
                    sp = [(a, b + 1) for (a, b) in bp.pairs if 1 <= a <= L and 1 <= b + 1 <= L and abs(b + 1 - a) >= 5]
                    if len(sp) >= 3:
                        shifted.append(BetaPairing(strand1=bp.strand1, strand2=bp.strand2, orientation=bp.orientation, pairs=sp, confidence=bp.confidence))
                        continue
                shifted.append(bp)
            merged_bp = shifted
        new_b = FoldBelief(
            hypothesis_id=f"{tid}_DR{k+1}",
            fold_summary=f"det-ref prune {len(pruned_pairs)} outliers + {len(merged_bp)} BP",
            sse=base_b.sse, beta_pairings=merged_bp, contacts=new_cts,
        )
        # Fixed symmetric allocation: 2 warm-start (k=0,2) + 2 fresh MDS (k=1,3)
        out.append((new_b, "cauchy", 3.0, bb if k % 2 == 0 else None))
    return out


def _get_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is required")
    return OpenAI(api_key=api_key, base_url=base_url, timeout=180.0)


def _extract_json_block(text: str) -> Dict[str, Any]:
    text = text.strip()
    # Try fenced block first
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.S)
    if m:
        return json.loads(m.group(1))
    # Fallback to outermost braces
    a = text.find("{")
    b = text.rfind("}")
    if a != -1 and b > a:
        return json.loads(text[a : b + 1])
    raise ValueError(f"Could not extract JSON from LLM output: {text[:300]}")


def _merge_llm_hypothesis_with_dca(
    h_dict: Dict[str, Any],
    tid: str,
    idx: int,
    seq: str,
    dca: Dict[str, Any],
) -> Tuple[FoldBelief, str, float]:
    """Merge an LLM structural hypothesis cleanly onto the base plmDCA restraint pool."""
    L = len(seq)
    base_belief = FoldBelief.from_dict(h_dict, seq_len=L, default_id=f"{tid}_L{idx+1}")
    # Start from calibrated top-0.80L plmDCA contacts (80-95% precision sweet spot; range [0.55, 1.25])
    dca_frac = float(h_dict.get("dca_frac", 0.80))
    dca_frac = max(0.55, min(1.25, dca_frac))
    z_mat = np.asarray(dca["z_matrix"], dtype=np.float64)
    cts_map: Dict[Tuple[int, int, str], ResidueContact] = {}
    for c in _base_dca_contacts(dca, L, frac=dca_frac, z_min=1.7, d_max=8.2):
        key = (min(c.i, c.j), max(c.i, c.j), c.atom)
        cts_map[key] = c

    # Apply LLM drop_pairs (downweight suspected false positives rather than zeroing completely)
    for pair in (h_dict.get("drop_pairs") or []):
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            try:
                a, b = int(pair[0]), int(pair[1])
                for atom_k in ("CB", "CA", "NO"):
                    key = (min(a, b), max(a, b), atom_k)
                    if key in cts_map:
                        cts_map[key].weight *= 0.15
            except Exception:
                pass

    # Apply LLM boost_pairs (structurally critical topology locks)
    for pair in (h_dict.get("boost_pairs") or []):
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            try:
                a, b = int(pair[0]), int(pair[1])
                if 1 <= a <= L and 1 <= b <= L and abs(a - b) >= 4:
                    key = (min(a, b), max(a, b), "CB")
                    if key in cts_map:
                        cts_map[key].weight = min(2.5, cts_map[key].weight * 1.6)
                    else:
                        cts_map[key] = ResidueContact(i=key[0], j=key[1], d_min=3.5, d_max=8.0, atom="CB", weight=1.4)
            except Exception:
                pass

    # Atom-aware merge of explicit LLM contacts (preserves atom type AND both d_min/d_max bounds!)
    for c in base_belief.contacts:
        key = (min(c.i, c.j), max(c.i, c.j), c.atom)
        if key in cts_map:
            cts_map[key].d_min = max(cts_map[key].d_min, c.d_min)
            cts_map[key].d_max = min(cts_map[key].d_max, c.d_max)
            if cts_map[key].d_min > cts_map[key].d_max - 0.5:
                cts_map[key].d_min = max(3.2, cts_map[key].d_max - 1.5)
            cts_map[key].weight = max(cts_map[key].weight, min(2.0, c.weight))
        else:
            cts_map[key] = ResidueContact(i=key[0], j=key[1], d_min=c.d_min, d_max=c.d_max, atom=c.atom, weight=min(1.8, c.weight))

    # Add explicit LLM non-contacts (domain separation lower bounds; NEVER overwrite a strong z>=2.5 positive edge!)
    for item in (h_dict.get("non_contacts") or []):
        if isinstance(item, dict):
            try:
                a, b = int(item["i"]), int(item["j"])
                dmin = max(10.0, min(40.0, float(item.get("d_min", 18.0))))
                if 1 <= a <= L and 1 <= b <= L and abs(a - b) >= 12 and z_mat[a - 1, b - 1] < 2.5:
                    key = (min(a, b), max(a, b), "CA_NON")
                    cts_map[key] = ResidueContact(i=min(a, b), j=max(a, b), d_min=dmin, d_max=300.0, atom="CA", weight=1.2, kind="non_contact")
            except Exception:
                pass

    base_belief.contacts = list(cts_map.values())
    loss_mode = str(h_dict.get("loss_mode", "cauchy")).strip().lower()
    if loss_mode not in ("huber", "cauchy"):
        loss_mode = "cauchy"
    return base_belief, loss_mode, 3.5


def llm_propose_hypotheses(
    tid: str,
    seq: str,
    dca: Dict[str, Any],
    model: str = "gpt-6.2-astra",
    log_dir: Optional[Path] = None,
) -> Tuple[List[Tuple[FoldBelief, str, float]], Dict[str, Any]]:
    """Round-1 Multi-Hypothesis Proposer using frontier LLM (`gpt-6.2-astra`)."""
    L = len(seq)
    dca_txt = format_dca_report(seq, dca, top_n=min(140, int(1.4 * L)))
    potts_sse, potts_bp = extract_unsupervised_potts_sse(dca, seq)
    sse_hint = ", ".join(f"{e.id}:{e.ss_type}({e.start}-{e.end})" for e in potts_sse)
    bp_hint = "; ".join(f"{b.orientation}({b.pairs[0][0]}-{b.pairs[-1][0]}::{b.pairs[0][1]}-{b.pairs[-1][1]})" for b in potts_bp)

    # Compact per-10-residue sequence numbering for exact indexing
    numbered = " ".join(f"{i+1}:{seq[i:i+10]}" for i in range(0, L, 10))
    system_prompt = (
        "You are an expert structural biologist and protein folding physicist. "
        "Given ONLY the primary amino-acid sequence and an unsupervised classical Potts-model DCA + MSA biophysics report "
        "(zero neural networks, zero PDB templates), deduce the 3D fold topology and output 4 genuinely distinct, physically "
        "coherent structural hypotheses in strict JSON.\n\n"
        "Your output drives an SE(3) rigid-frame physics solver (`FrameGas`) that ALREADY starts from the top plmDCA pairs. "
        "Your HIGHEST-LEVERAGE contributions are:\n"
        "1. **Exact Secondary Structure Boundaries (`sse`)**: Carefully refine alpha-helix (`H`) and beta-strand (`E`) start/end "
        "indices using helix-capping motifs, Pro/Gly breakers, hydrophobic periodicity (3.6 for H, alternating 2.0 for E), "
        "and the Potts local scores. Accurate SSE boundaries dramatically improve 3D folding!\n"
        "2. **Exact Beta-Sheet Pairing Registers (`beta_pairings`)**: Read the antiparallel (i+j=const) and parallel (j-i=const) "
        "plmDCA ladders + alternating hydrophobic faces to specify exact residue-by-residue hydrogen-bonded strand registers!\n"
        "3. **False-Positive Pruning & Topology Locking (`drop_pairs`, `boost_pairs`, `contacts`)**: Flag suspected false-positive "
        "couplings (`drop_pairs`) that contradict the global fold topology (e.g., phylogenetic noise, like-charge, high-gap), "
        "boost the key long-range contacts that lock the tertiary fold (`boost_pairs`), and add missing contacts (`contacts`) "
        "implied by beta-sheets or helix-helix packing (with realistic `[d_min, d_max]` CB bounds!).\n"
        "4. **Elongated / Multi-Domain Separation (`non_contacts`)**: CRITICAL! If the plmDCA contact map is strictly band-diagonal "
        "or forms 2+ separated blocks (e.g., coiled-coils, elongated rods, or 2-domain proteins with ZERO inter-block couplings), "
        "explicitly add `non_contacts` (`d_min: 18-30 A`) between non-interacting distant segments so the solver does NOT fold the rod in half!\n"
        "5. **Genuine Diversity across H1-H4**: Make H1 your primary best-evidence topology, H2 an alternative register/SSE-boundary "
        "hypothesis, H3 a tighter Cauchy outlier-robust hypothesis (higher `dca_frac: 1.25`), and H4 an alternative packing/domain-separation hypothesis."
    )
    user_prompt = (
        f"Target length L={L}.\n"
        f"Numbered sequence (1-indexed):\n{numbered}\n\n"
        f"Unsupervised Potts SSE hint: {sse_hint or 'none'}\n"
        f"Detected Potts beta-bands hint: {bp_hint or 'none'}\n\n"
        f"{dca_txt}\n\n"
        "Return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "analysis": "concise 3-5 sentence biophysical fold diagnosis",\n'
        '  "hypotheses": [\n'
        "    {\n"
        '      "hypothesis_id": "H1",\n'
        '      "fold_summary": "concise description of predicted fold architecture",\n'
        '      "dca_frac": 0.85,\n'
        '      "loss_mode": "huber",\n'
        '      "sse": [{"id": "E1", "type": "E", "start": 5, "end": 11, "confidence": 0.9}],\n'
        '      "beta_pairings": [{"strand1": "E1", "strand2": "E2", "orientation": "antiparallel", "pairs": [[5,28],[6,27],[7,26]], "confidence": 0.9}],\n'
        '      "drop_pairs": [[i, j]],\n'
        '      "boost_pairs": [[i, j]],\n'
        '      "contacts": [{"i": 10, "j": 42, "d_min": 4.0, "d_max": 7.5, "atom": "CB", "weight": 1.3}],\n'
        '      "non_contacts": [{"i": 10, "j": 110, "d_min": 25.0}]\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Emit exactly 4 hypotheses (H1, H2, H3, H4). No markdown prose outside JSON."
    )

    client = _get_client()
    t0 = time.time()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.4,
        max_tokens=4500,
    )
    dt = time.time() - t0
    raw = resp.choices[0].message.content or ""
    usage = {
        "prompt_tokens": getattr(resp.usage, "prompt_tokens", 0),
        "completion_tokens": getattr(resp.usage, "completion_tokens", 0),
        "latency_s": round(dt, 2),
        "model": model,
    }
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "r1_prompt.txt").write_text(system_prompt + "\n\n---\n\n" + user_prompt)
        (log_dir / "r1_response.txt").write_text(raw)

    parsed = _extract_json_block(raw)
    raw_hyps = (parsed.get("hypotheses") or [])[:4]
    out: List[Tuple[FoldBelief, str, float]] = []
    for idx, hd in enumerate(raw_hyps):
        out.append(_merge_llm_hypothesis_with_dca(hd, tid, idx, seq, dca))
    # Pad cleanly with deterministic if LLM returned < 4
    if len(out) < 4:
        det = build_deterministic_hypotheses(tid, seq, dca)
        out.extend(det[len(out):4])
    return out, usage


def format_round1_3d_diagnostics(
    seq: str,
    dca: Dict[str, Any],
    r1_top4: List[Dict[str, Any]],
) -> str:
    """Build concrete residue-level 3D geometric feedback from Round-1 folded structures."""
    L = len(seq)
    ref_cts = _base_dca_contacts(dca, L, frac=1.0, z_min=1.6, d_max=8.2)
    lines = ["=== Round-1 3D Folded Candidate Diagnostics (Ranked by Immutable E_common) ==="]
    for rank, cand in enumerate(r1_top4[:4], 1):
        bb = cand["bb"]
        cb = _virtual_cb_np(bb, seq)
        ca = bb[:, 1]
        sc = cand["common_score"]
        bel: FoldBelief = cand["belief"]
        span = float(np.max(np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)))
        # Top violated immutable plmDCA contacts
        viols = []
        for c in ref_cts:
            d = float(np.linalg.norm(cb[c.i - 1] - cb[c.j - 1]))
            if d > 9.5:
                viols.append((d - 8.2, c.i, c.j, round(c.weight, 2), round(d, 1)))
        viols.sort(key=lambda x: -x[0])
        v_str = ", ".join(f"({i}-{j} d={d}A)" for _, i, j, _, d in viols[:12]) or "none"
        sse_str = ", ".join(f"{e.id}:{e.ss_type}({e.start}-{e.end})" for e in bel.sse)
        bp_str = "; ".join(f"{b.orientation}({b.pairs[0][0]}-{b.pairs[-1][0]}::{b.pairs[0][1]}-{b.pairs[-1][1]})" for b in bel.beta_pairings) or "none"
        lines.append(
            f"\nCandidate C{rank}: {bel.fold_summary}\n"
            f"  E_common={sc['total']:.2f} | DCA_sat(<=9A)={sc['dca_sat']*100:.0f}% | e_dca={sc['e_dca']:.2f} | "
            f"H-bonds: helix={int(sc['n_hb_h'])}, sheet={int(sc['n_hb_b'])} | clash={sc['e_clash']:.3f} | "
            f"Rg={sc['rg']:.1f}A, max_span={span:.1f}A | burial_corr={sc['corr_bur']:+.2f}\n"
            f"  SSE: {sse_str}\n"
            f"  Beta-pairings: {bp_str}\n"
            f"  Top violated plmDCA contacts (>9.5A): {v_str}"
        )
    return "\n".join(lines)


def llm_refine_hypotheses(
    tid: str,
    seq: str,
    dca: Dict[str, Any],
    r1_top4: List[Dict[str, Any]],
    model: str = "gpt-6.2-astra",
    log_dir: Optional[Path] = None,
) -> Tuple[List[Tuple[FoldBelief, str, float, Optional[np.ndarray]]], Dict[str, Any]]:
    """Round-2 Geometry-Aware LLM Refiner inspecting real Round-1 3D violations."""
    L = len(seq)
    diag_txt = format_round1_3d_diagnostics(seq, dca, r1_top4)
    dca_short = format_dca_report(seq, dca, top_n=min(45, int(0.8 * L)))
    numbered = " ".join(f"{i+1}:{seq[i:i+10]}" for i in range(0, L, 10))
    system_prompt = (
        "You are an expert protein folding physicist performing Round-2 3D geometric refinement. "
        "You are shown the actual 3D folding results of Round-1 anonymous candidates C1-C4 (their E_common energy, H-bond counts, "
        "Rg/max_span, and the EXACT list of violated plmDCA contacts) plus the primary Potts-DCA report.\n\n"
        "Diagnose WHY the Round-1 candidates had violations or missing H-bonds, and emit 4 targeted Round-2 repair hypotheses:\n"
        "- Shift misaligned beta-strand registers by +-1 or +-2 if sheet H-bonds are low or strand contacts are violated.\n"
        "- Prune (`drop_pairs`) genuinely inconsistent outlier contacts that conflict with the consensus topology.\n"
        "- Fix SSE boundaries where a helix or strand was over-/under-extended.\n"
        "- Add `non_contacts` if an elongated/band-diagonal protein collapsed too tightly, OR tighten core `contacts` if a globular core stayed loose."
    )
    user_prompt = (
        f"Target length L={L}.\nNumbered sequence:\n{numbered}\n\n"
        f"{diag_txt}\n\n{dca_short}\n\n"
        "Return ONLY valid JSON with key `hypotheses` (exact same schema as Round 1). "
        "Emit 4 refined hypotheses (R1, R2, R3, R4)."
    )
    client = _get_client()
    t0 = time.time()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.35,
        max_tokens=4500,
    )
    dt = time.time() - t0
    raw = resp.choices[0].message.content or ""
    usage = {
        "prompt_tokens": getattr(resp.usage, "prompt_tokens", 0),
        "completion_tokens": getattr(resp.usage, "completion_tokens", 0),
        "latency_s": round(dt, 2),
        "model": model,
    }
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "r2_prompt.txt").write_text(system_prompt + "\n\n---\n\n" + user_prompt)
        (log_dir / "r2_response.txt").write_text(raw)

    parsed = _extract_json_block(raw)
    raw_hyps = (parsed.get("hypotheses") or [])[:4]
    out: List[Tuple[FoldBelief, str, float, Optional[np.ndarray]]] = []
    for idx, hd in enumerate(raw_hyps):
        bel, lmode, delta = _merge_llm_hypothesis_with_dca(hd, tid, idx, seq, dca)
        bel.hypothesis_id = f"{tid}_LR{idx+1}"
        # Strict warm-start parity with Matched-NoLLM control: even idx warm-start from r1_top4[idx], odd idx fresh MDS!
        init_bb = r1_top4[idx]["bb"] if (idx % 2 == 0 and idx < len(r1_top4)) else None
        out.append((bel, lmode, delta, init_bb))
    if len(out) < 4:
        det_r = deterministic_refine_hypotheses(tid, seq, dca, r1_top4)
        out.extend(det_r[len(out):4])
    return out, usage


def solve_and_rank_hypotheses(
    hyp_specs: List[Tuple[Any, ...]],
    seq: str,
    dca: Dict[str, Any],
    n_starts: int = 32,
    device: Optional[torch.device] = None,
    seed_base: int = 42,
) -> List[Dict[str, Any]]:
    """Solve each hypothesis on GPU with FrameGas v2.1 and score EVERY trajectory under immutable E_common."""
    pool: List[Dict[str, Any]] = []
    for h_idx, spec in enumerate(hyp_specs):
        if len(spec) == 3:
            bel, lmode, delta = spec
            init_bb = None
        else:
            bel, lmode, delta, init_bb = spec
        res = solve_frame_gas_gpu(
            belief=bel, seq=seq, n_starts=n_starts,
            dca_z_matrix=dca["z_matrix"], use_noncontact=True,
            loss_mode=lmode, huber_delta=delta,
            seed=seed_base + 17 * h_idx, device=device,
            init_bb=init_bb, use_chiral_terms=True, mirror_polish=True,
        )
        # Score EVERY SINGLE candidate trajectory (originals + symmetric unreflected/reflected polish)
        # strictly under immutable E_common — ZERO pre-filtering by hypothesis-specific solver energy!
        best_c = None
        for traj_i in range(len(res["all_bb"])):
            bb = res["all_bb"][traj_i]
            c_sc = score_candidate_common(bb, seq, dca)
            entry = {
                "hypothesis_id": bel.hypothesis_id,
                "belief": bel,
                "bb": bb,
                "solver_energy": float(res["energies"][traj_i]),
                "common_score": c_sc,
                "total": float(c_sc["total"]),
            }
            if best_c is None or entry["total"] < best_c["total"]:
                best_c = entry
        if best_c is not None:
            # Also save all trajectories' bb so we can audit true Oracle across the whole pool!
            best_c["all_bb"] = res["all_bb"]
            pool.append(best_c)
    pool.sort(key=lambda x: x["total"])
    return pool
