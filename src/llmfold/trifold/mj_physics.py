"""Classical Statistical Physics Potentials for Protein Folding (Zero Neural Networks).

Contains strictly textbook pre-deep-learning biophysical constants:
1. Levitt (1976) coarse-grained side-chain centroid offsets & van der Waals radii (J. Mol. Biol. 104:59-107).
2. Miyazawa & Jernigan (1996) 20x20 residue-residue contact energy matrix (J. Mol. Biol. 256:623-644,
   Table 3, e_ij contact energies in RT units — negative = favorable attraction).
"""
from __future__ import annotations

import numpy as np

AA_ORDER = "CMFILVWYAGTSNQDEHRKP"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ORDER)}

# Levitt (1976) side-chain centroid distance along CA->CB axis (A) and effective VdW radius (A)
# (Glycine has 0 offset, radius 0; bulky aromatics/hydrophobes naturally prevent barrel collapse!)
LEVITT_SC_DIST = {
    "G": 0.00, "A": 1.53, "S": 1.95, "C": 2.08, "T": 1.96,
    "P": 1.90, "V": 1.97, "D": 2.48, "N": 2.48, "I": 2.38,
    "L": 2.61, "M": 2.86, "E": 3.05, "Q": 3.08, "H": 3.16,
    "K": 3.45, "F": 3.40, "Y": 3.74, "R": 4.05, "W": 3.85,
}

LEVITT_SC_RAD = {
    "G": 0.00, "A": 1.85, "S": 1.95, "C": 2.15, "T": 2.15,
    "P": 2.15, "V": 2.35, "D": 2.25, "N": 2.25, "I": 2.60,
    "L": 2.60, "M": 2.65, "E": 2.50, "Q": 2.50, "H": 2.65,
    "K": 2.65, "F": 2.85, "Y": 2.95, "R": 2.80, "W": 3.15,
}

# Miyazawa & Jernigan (1996) JMB 256:623-644 Table 3 contact energies e_ij (upper triangle, RT units)
# Order: C M F I L V W Y A G T S N Q D E H R K P
_MJ96_UPPER = [
    [-5.44, -4.99, -5.80, -5.50, -5.83, -4.96, -4.95, -4.16, -3.57, -3.16, -3.11, -2.86, -2.59, -2.85, -2.41, -2.27, -3.60, -2.57, -1.95, -3.07],
    [-5.46, -6.56, -6.02, -6.41, -5.32, -5.55, -4.91, -3.94, -3.39, -3.51, -3.03, -2.95, -3.30, -2.57, -2.89, -3.98, -3.12, -2.48, -3.45],
    [-7.26, -6.84, -7.28, -6.29, -6.16, -5.66, -4.81, -4.13, -4.28, -4.02, -3.75, -4.10, -3.48, -3.56, -4.77, -3.98, -3.36, -4.25],
    [-6.54, -7.04, -6.05, -5.78, -5.25, -4.58, -3.78, -4.03, -3.52, -3.24, -3.67, -3.17, -3.27, -4.14, -3.63, -3.01, -3.76],
    [-7.37, -6.48, -6.14, -5.67, -4.91, -4.16, -4.34, -3.92, -3.74, -4.04, -3.40, -3.59, -4.54, -4.03, -3.37, -4.20],
    [-5.52, -5.18, -4.62, -4.04, -3.38, -3.46, -3.05, -2.83, -3.07, -2.48, -2.67, -3.58, -3.07, -2.49, -3.32],
    [-5.06, -4.66, -3.82, -3.42, -3.22, -2.99, -3.07, -3.11, -2.84, -2.99, -3.98, -3.41, -2.69, -3.73],
    [-4.17, -3.36, -3.01, -3.01, -2.78, -2.76, -2.97, -2.76, -2.79, -3.52, -3.16, -2.60, -3.19],
    [-2.72, -2.31, -2.32, -2.01, -1.84, -1.89, -1.70, -1.51, -2.41, -1.83, -1.31, -2.03],
    [-2.24, -2.08, -1.82, -1.74, -1.66, -1.59, -1.22, -2.15, -1.72, -1.15, -1.87],
    [-2.12, -1.96, -1.88, -1.90, -1.80, -1.74, -2.42, -1.90, -1.31, -1.90],
    [-1.67, -1.58, -1.49, -1.63, -1.48, -2.11, -1.62, -1.05, -1.57],
    [-1.68, -1.71, -1.68, -1.51, -2.08, -1.64, -1.21, -1.53],
    [-1.54, -1.46, -1.42, -1.98, -1.80, -1.29, -1.73],
    [-1.21, -1.02, -2.32, -2.29, -1.68, -1.33],
    [-0.91, -2.15, -2.27, -1.80, -1.26],
    [-3.05, -2.16, -1.35, -2.25],
    [-1.55, -0.59, -1.70],
    [-0.12, -0.97],
    [-1.75],
]


def build_mj96_matrix() -> np.ndarray:
    """Return symmetric (20, 20) Miyazawa-Jernigan (1996) contact energy matrix (mean-centered
    for specific interaction discrimination, plus raw matrix)."""
    M = np.zeros((20, 20), dtype=np.float64)
    for i, row in enumerate(_MJ96_UPPER):
        for offset, val in enumerate(row):
            j = i + offset
            M[i, j] = M[j, i] = val
    return M


MJ96_RAW = build_mj96_matrix()
# Subtract mean contact energy (~ -3.14) so hydrophobic-hydrophobic is strongly negative (-4.2)
# and polar-polar / like-charge contacts are positive (+1.5 to +3.0) -> prevents indiscriminate collapse!
MJ96_SPECIFIC = MJ96_RAW - float(np.mean(MJ96_RAW))


def sequence_mj_matrix(seq: str, specific: bool = True) -> np.ndarray:
    """Return (L, L) MJ96 pairwise contact energy matrix for sequence `seq`."""
    mat = MJ96_SPECIFIC if specific else MJ96_RAW
    idx = [AA_TO_IDX.get(a, AA_TO_IDX["A"]) for a in seq]
    return mat[np.ix_(idx, idx)]


def sequence_levitt_params(seq: str):
    """Return (sc_dist (L,), sc_rad (L,)) arrays for Levitt (1976) virtual side-chain centroids."""
    sc_dist = np.array([LEVITT_SC_DIST.get(a, 1.53) for a in seq], dtype=np.float32)
    sc_rad = np.array([LEVITT_SC_RAD.get(a, 1.85) for a in seq], dtype=np.float32)
    return sc_dist, sc_rad
