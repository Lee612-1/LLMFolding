"""Deterministic counterfactual perturbation utilities for Stage 2 evidence attribution.

Provides byte-identical display-order blinding, strict separation-bin score permutation,
exact-separation endpoint rewiring, and deterministic in-distribution sequence shuffling.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Tuple

import numpy as np


def _blind_order_perm(n: int, tid: str) -> List[int]:
    """Identical deterministic display-order permutation shared across ALL arms of family `tid`."""
    rng = np.random.default_rng(int(hashlib.sha256(f"p1b_disp_order|{tid}".encode()).hexdigest()[:8], 16))
    return [int(k) for k in rng.permutation(n)]


def _sep_bin_strict(sep: int, L: int) -> Tuple[int, int]:
    """Strict non-overlapping separation bins: [6, 23], [24, 47], [48, L-1]."""
    if sep <= 23:
        return 6, min(23, L - 1)
    if sep <= 47:
        return 24, min(47, L - 1)
    return 48, max(48, L - 1)


def _fixed_ep_score_perm(dca40: List[dict], tid: str) -> Tuple[List[dict], int]:
    """Keep exact endpoints, permute Z-scores within strict separation bins [6,23], [24,47], [48,L-1]."""
    if not dca40:
        return [], 0
    rng = np.random.default_rng(int(hashlib.sha256(f"c32_fixep|{tid}".encode()).hexdigest()[:8], 16))
    out = [dict(c) for c in dca40]
    bins: Dict[int, List[int]] = {0: [], 1: [], 2: []}
    for idx, c in enumerate(out):
        s = int(c["j"]) - int(c["i"])
        b = 0 if s <= 23 else (1 if s <= 47 else 2)
        bins[b].append(idx)
    changed = 0
    for idxs in bins.values():
        if len(idxs) > 1:
            zs = [out[k]["z"] for k in idxs]
            pzs = [zs[int(p)] for p in rng.permutation(len(zs))]
            for k, nz in zip(idxs, pzs):
                if abs(float(out[k]["z"]) - float(nz)) > 1e-6:
                    changed += 1
                out[k]["z"] = nz
    return out, changed


def _rewired_ep_perm_exact_sep(dca40: List[dict], L: int, tid: str) -> Tuple[List[dict], dict]:
    """Rewire endpoints with exact separation matching where feasible, strict same-side bin fallback."""
    if not dca40:
        return [], {"exact_sep": 0, "same_bin_fallback": 0, "orig_fallback": 0, "overlap": 0}
    rng = np.random.default_rng(int(hashlib.sha256(f"c32_rewire|{tid}".encode()).hexdigest()[:8], 16))
    orig_eps = {(int(c["i"]), int(c["j"])) for c in dca40}
    used = set()
    out = []
    n_exact = 0
    n_bin_fb = 0
    n_orig_fb = 0

    for c in dca40:
        sep = int(c["j"]) - int(c["i"])
        exact_cands = [
            (i, i + sep)
            for i in range(1, L - sep + 1)
            if (i, i + sep) not in orig_eps and (i, i + sep) not in used
        ]
        if exact_cands:
            pick = exact_cands[int(rng.integers(0, len(exact_cands)))]
            n_exact += 1
        else:
            lo, hi = _sep_bin_strict(sep, L)
            bin_cands = [
                (i, i + s)
                for s in range(lo, hi + 1)
                for i in range(1, L - s + 1)
                if (i, i + s) not in orig_eps and (i, i + s) not in used
            ]
            if bin_cands:
                pick = bin_cands[int(rng.integers(0, len(bin_cands)))]
                n_bin_fb += 1
            else:
                pick = (int(c["i"]), int(c["j"]))
                n_orig_fb += 1
        used.add(pick)
        out.append({"i": pick[0], "j": pick[1], "z": c["z"]})

    overlap = len(orig_eps & {(c["i"], c["j"]) for c in out})
    return out, {
        "exact_sep": n_exact,
        "same_bin_fallback": n_bin_fb,
        "orig_fallback": n_orig_fb,
        "overlap": overlap,
    }


def shuffle_sequence_in_dist(seq: str, tid: str) -> str:
    """Deterministic in-distribution amino-acid permutation (preserves exact composition, zero 'X')."""
    rng = np.random.default_rng(int(hashlib.sha256(f"s2_in_dist_shuffle|{tid}".encode()).hexdigest()[:8], 16))
    chars = list(seq)
    rng.shuffle(chars)
    return "".join(chars)
