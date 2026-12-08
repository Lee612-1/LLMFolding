"""Pure sequence-intrinsic classical biophysical analysis (zero neural models, zero external DB).

Computes textbook 1974-1982 biophysical profiles directly from the single input sequence:
- Exact 1-indexed residue coordinate map (eliminates LLM sequence counting errors)
- Kyte-Doolittle (1982) hydropathy profile
- Eisenberg (1982) amphipathic hydrophobic moments at 100 deg (alpha-helix) & 160 deg (beta-strand)
- Chou-Fasman / Levitt (1978) classical statistical helix/strand/turn propensities
- Turn/breaker landmarks (Pro, Gly, Cys, charged patches, tight-turn dipeptides)
- Internal repeat autocorrelation (detects tandem repeats without external search)
- Flory globular radius of gyration estimate
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

# Kyte & Doolittle (1982) hydropathy scale
KD_HYDRO = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# Eisenberg (1982) consensus normalized hydrophobicity scale (for hydrophobic moments)
EISENBERG_H = {
    "I": 1.38, "F": 1.19, "V": 1.08, "L": 1.06, "W": 0.81,
    "M": 0.64, "A": 0.62, "G": 0.48, "C": 0.29, "Y": 0.26,
    "P": 0.12, "T": -0.05, "S": -0.18, "H": -0.40, "E": -0.74,
    "N": -0.78, "Q": -0.85, "D": -0.90, "K": -1.50, "R": -2.53,
}

# Chou & Fasman (1978) classical propensities (P_alpha, P_beta, P_turn)
CF_ALPHA = {
    "E": 1.51, "M": 1.45, "A": 1.42, "L": 1.21, "K": 1.16,
    "F": 1.13, "Q": 1.11, "W": 1.08, "I": 1.08, "V": 1.06,
    "D": 1.01, "H": 1.00, "R": 0.98, "T": 0.83, "S": 0.77,
    "C": 0.70, "Y": 0.69, "N": 0.67, "P": 0.57, "G": 0.57,
}
CF_BETA = {
    "V": 1.70, "I": 1.60, "Y": 1.47, "F": 1.38, "W": 1.37,
    "L": 1.30, "T": 1.19, "C": 1.19, "Q": 1.10, "M": 1.05,
    "R": 0.93, "N": 0.89, "H": 0.87, "A": 0.83, "S": 0.75,
    "G": 0.75, "K": 0.74, "P": 0.55, "D": 0.54, "E": 0.37,
}
CF_TURN = {
    "N": 1.56, "G": 1.56, "P": 1.52, "D": 1.46, "S": 1.43,
    "C": 1.19, "Y": 1.14, "K": 1.01, "Q": 0.98, "T": 0.96,
    "W": 0.96, "R": 0.95, "H": 0.95, "E": 0.74, "A": 0.66,
    "M": 0.60, "F": 0.60, "L": 0.59, "V": 0.50, "I": 0.47,
}


def _moving_avg(arr: np.ndarray, w: int) -> np.ndarray:
    pad = w // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    kernel = np.ones(w, dtype=np.float64) / w
    return np.convolve(padded, kernel, mode="valid")[: len(arr)]


def hydrophobic_moment(seq: str, angle_deg: float, window: int = 7) -> np.ndarray:
    """Eisenberg (1982) hydrophobic moment profile mu(i) at angular periodicity `angle_deg`."""
    L = len(seq)
    h = np.array([EISENBERG_H.get(aa, 0.0) for aa in seq], dtype=np.float64)
    rad = math.radians(angle_deg)
    mu = np.zeros(L, dtype=np.float64)
    half = window // 2
    for i in range(L):
        s = max(0, i - half)
        e = min(L, i + half + 1)
        idx = np.arange(s, e)
        cos_sum = np.sum(h[s:e] * np.cos(idx * rad))
        sin_sum = np.sum(h[s:e] * np.sin(idx * rad))
        mu[i] = math.sqrt(cos_sum * cos_sum + sin_sum * sin_sum) / max(1, (e - s))
    return mu


def detect_internal_repeats(seq: str) -> List[Tuple[int, float]]:
    """Detect internal sequence repeat lags (e.g., ankyrin 33aa, propeller 42aa, heptad 7aa)."""
    L = len(seq)
    if L < 30:
        return []
    # Compare exact + physicochemical group similarity at each lag
    groups = {}
    for g_idx, chars in enumerate(["ILVM", "FYW", "DE", "KRH", "STNQ", "AG", "P", "C"]):
        for ch in chars:
            groups[ch] = g_idx
    g_seq = np.array([groups.get(c, -1) for c in seq])
    s_arr = np.array(list(seq))
    hits = []
    for lag in range(7, L // 2 + 1):
        n = L - lag
        if n < 18:
            continue
        exact = float(np.mean(s_arr[:n] == s_arr[lag:]))
        group_sim = float(np.mean(g_seq[:n] == g_seq[lag:]))
        score = 0.6 * exact + 0.4 * group_sim
        if exact >= 0.22 or score >= 0.36:
            hits.append((lag, round(exact, 3), round(group_sim, 3)))
    hits.sort(key=lambda x: -(x[1] + 0.5 * x[2]))
    return hits[:5]


def analyze_sequence(seq: str) -> Dict[str, object]:
    """Run full pure-sequence biophysical analysis."""
    L = len(seq)
    kd = np.array([KD_HYDRO.get(a, 0.0) for a in seq], dtype=np.float64)
    kd_smooth = _moving_avg(kd, 5)
    pa = _moving_avg(np.array([CF_ALPHA.get(a, 1.0) for a in seq]), 5)
    pb = _moving_avg(np.array([CF_BETA.get(a, 1.0) for a in seq]), 5)
    pt = _moving_avg(np.array([CF_TURN.get(a, 1.0) for a in seq]), 3)

    mu_a = hydrophobic_moment(seq, 100.0, window=9)
    mu_b = hydrophobic_moment(seq, 160.0, window=7)

    # Rough classical biophysical SS hint (H/E/C) purely from Chou-Fasman + amphipathicity
    ss_hint = []
    for i in range(L):
        aa = seq[i]
        h_score = pa[i] + 0.35 * mu_a[i] - (0.4 if aa in ("P", "G") else 0.0)
        e_score = pb[i] + 0.35 * mu_b[i] - (0.35 if aa == "P" else 0.0)
        t_score = pt[i] + (0.25 if aa in ("P", "G", "N", "D") else 0.0)
        if t_score > 1.25 and t_score > max(h_score, e_score):
            ss_hint.append("T")
        elif h_score >= e_score and h_score >= 1.10:
            ss_hint.append("H")
        elif e_score > h_score and e_score >= 1.10:
            ss_hint.append("E")
        else:
            ss_hint.append(".")

    cys_pos = [i + 1 for i, a in enumerate(seq) if a == "C"]
    pro_pos = [i + 1 for i, a in enumerate(seq) if a == "P"]
    gly_pos = [i + 1 for i, a in enumerate(seq) if a == "G"]
    hydro_core_cands = [i + 1 for i, a in enumerate(seq) if a in ("I", "V", "L", "F", "W", "M", "Y")]

    # Tight turn motifs (classic beta-hairpin / loop signals)
    turn_motifs = []
    for i in range(L - 1):
        di = seq[i : i + 2]
        if di in ("NG", "DG", "PG", "NP", "DP", "GP", "GG", "GN", "GD"):
            turn_motifs.append(f"{di}@{i+1}-{i+2}")

    repeats = detect_internal_repeats(seq)
    flory_rg = round(2.2 * (L ** 0.38), 2)

    return {
        "length": L,
        "flory_rg_A": flory_rg,
        "kd_raw": kd,
        "kd_smooth": kd_smooth,
        "mu_alpha": mu_a,
        "mu_beta": mu_b,
        "cf_alpha": pa,
        "cf_beta": pb,
        "ss_hint_str": "".join(ss_hint),
        "cys_positions": cys_pos,
        "pro_positions": pro_pos,
        "gly_positions": gly_pos,
        "hydrophobic_positions": hydro_core_cands,
        "turn_motifs": turn_motifs[:25],
        "internal_repeats": repeats,
    }


def format_sequence_profile(seq: str, analysis: Dict[str, object]) -> str:
    """Format a compact, exact 1-indexed biophysical table for LLM reasoning."""
    L = len(seq)
    ss_hint = analysis["ss_hint_str"]
    kd = analysis["kd_raw"]
    mu_a = analysis["mu_alpha"]
    mu_b = analysis["mu_beta"]

    lines = [
        f"Length: {L} residues | Expected globular Flory Rg ≈ {analysis['flory_rg_A']} Å",
        f"Cysteines (1-idx): {analysis['cys_positions'] or 'None'}",
        f"Prolines (1-idx): {analysis['pro_positions'][:30]}",
        f"Tight-turn dipeptides: {', '.join(analysis['turn_motifs'][:18]) or 'None'}",
    ]
    if analysis["internal_repeats"]:
        rep_str = ", ".join(
            f"lag={lag} (exact={ex:.2f}, group={gs:.2f})"
            for lag, ex, gs in analysis["internal_repeats"]
        )
        lines.append(f"Detected internal repeat periodicity: {rep_str}")

    lines.append("\nExact 1-indexed sequence with classical biophysical tracks:")
    lines.append("  Row 1: Residue index & 1-letter sequence")
    lines.append("  Row 2: Hydropathy (+ = hydrophobic I/V/L/F/M/W/Y/C, - = charged D/E/K/R, . = neutral)")
    lines.append("  Row 3: Classical Chou-Fasman+amphipathicity hint (H=helix, E=strand, T=turn, .=coil)")
    lines.append("  Row 4: Dominant amphipathic periodicity (a=alpha 100deg, b=beta 160deg, .=weak)")

    hydro_track = []
    amp_track = []
    for i, aa in enumerate(seq):
        if aa in "IVLFMWYC":
            hydro_track.append("+")
        elif aa in "DEKR":
            hydro_track.append("-")
        elif aa == "P":
            hydro_track.append("P")
        elif aa == "G":
            hydro_track.append("G")
        else:
            hydro_track.append(".")

        if mu_a[i] > 0.38 and mu_a[i] >= mu_b[i] + 0.05:
            amp_track.append("a")
        elif mu_b[i] > 0.38 and mu_b[i] > mu_a[i] + 0.05:
            amp_track.append("b")
        else:
            amp_track.append(".")

    hydro_s = "".join(hydro_track)
    amp_s = "".join(amp_track)

    block = 50
    for start in range(0, L, block):
        end = min(L, start + block)
        # Ruler every 10 residues
        ruler = ""
        for idx in range(start + 1, end + 1):
            if idx % 10 == 0:
                s = str(idx)
                ruler = ruler[: max(0, len(ruler) - len(s) + 1)] + s
            elif len(ruler) < (idx - start):
                ruler += " "
        lines.append(f"  pos  {start+1:>3d}: {ruler}")
        lines.append(f"  seq  {start+1:>3d}: {seq[start:end]}")
        lines.append(f"  hyd  {start+1:>3d}: {hydro_s[start:end]}")
        lines.append(f"  cf   {start+1:>3d}: {ss_hint[start:end]}")
        lines.append(f"  amp  {start+1:>3d}: {amp_s[start:end]}")
        lines.append("")

    return "\n".join(lines)
