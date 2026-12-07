"""Triangle-Inequality Bound Smoothing & Chiral Dual-Space Metric MDS (Evoformer Analogue).

Transforms an LLM-emitted FoldBelief into globally self-consistent pairwise C-alpha
distance bounds [L_smooth, U_smooth], detects metric contradictions (L_ij > U_ij)
for Recycling feedback, and generates diverse 3D initializations combining:
  1. Triangle-smoothed Classical Metric MDS embeddings, with proper SO(3) enantiomer
     disambiguation against macro-scale chiral SSE anchors (eliminating O(3) mirror
     blindness on all-beta and alpha+beta folds!).
  2. Direct idealized SSE-axis scaffolds built from the LLM's coarse SSE layout
     (start_xyz -> end_xyz), giving clean chiral starting basins for SE(3) refinement.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from llmfold.eval.metrics import kabsch_align
from llmfold.trifold.schema import FoldBelief, SSEElement


@dataclass
class DistanceGeometryResult:
    L_raw: np.ndarray              # (L, L) pre-smoothing lower bounds
    U_raw: np.ndarray              # (L, L) pre-smoothing upper bounds
    L_smooth: np.ndarray           # (L, L) triangle-smoothed lower bounds
    U_smooth: np.ndarray           # (L, L) triangle-smoothed upper bounds
    pair_weights: np.ndarray       # (L, L) confidence weights for soft distance restraints
    contradictions: List[Dict[str, object]] = field(default_factory=list)
    num_contradictions: int = 0
    mds_coords: List[np.ndarray] = field(default_factory=list)  # list of (L, 3) CA initializations


def _ideal_helix_ca_dist(k: int) -> float:
    rise = 1.50 * k
    chord = 2.0 * 2.30 * math.sin(math.radians(50.0 * k))
    return math.sqrt(rise * rise + chord * chord)


def _ideal_strand_ca_dist(k: int) -> float:
    if k == 1:
        return 3.80
    return 3.30 * k


def _extract_sse_anchors(belief: FoldBelief) -> Tuple[List[int], np.ndarray]:
    """Return (residue_0idx_list, xyz_array) for SSEs that have coarse start_xyz & end_xyz."""
    idxs: List[int] = []
    pts: List[np.ndarray] = []
    for e in belief.sse:
        if e.start_xyz is not None and e.end_xyz is not None:
            s0, e0 = e.start - 1, e.end - 1
            p_s = np.array(e.start_xyz, dtype=np.float64)
            p_e = np.array(e.end_xyz, dtype=np.float64)
            if np.linalg.norm(p_e - p_s) < 1.0:
                continue
            m0 = (s0 + e0) // 2
            idxs.extend([s0, m0, e0])
            pts.extend([p_s, 0.5 * (p_s + p_e), p_e])
    if len(idxs) < 4:
        return [], np.zeros((0, 3), dtype=np.float64)
    return idxs, np.stack(pts, axis=0)


def _build_sse_layout_seed(belief: FoldBelief, L: int, rng: np.random.Generator, noise: float = 0.0) -> Optional[np.ndarray]:
    """Construct an idealized right-handed 3D CA scaffold from coarse SSE start_xyz -> end_xyz."""
    anchored = [e for e in belief.sse if e.start_xyz is not None and e.end_xyz is not None]
    if len(anchored) < 2:
        return None
    X = np.full((L, 3), np.nan, dtype=np.float64)

    for e in anchored:
        s0, e0 = e.start - 1, e.end - 1
        n_res = e0 - s0 + 1
        p_s = np.array(e.start_xyz, dtype=np.float64)
        p_e = np.array(e.end_xyz, dtype=np.float64)
        axis = p_e - p_s
        norm_a = np.linalg.norm(axis)
        if norm_a < 1.0:
            continue
        u = axis / norm_a
        # Build orthonormal basis (v1, v2, u)
        ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
        v1 = ref - np.dot(ref, u) * u
        v1 /= np.linalg.norm(v1)
        v2 = np.cross(u, v1)

        mid = 0.5 * (p_s + p_e)
        if e.ss_type == "H":
            # Ideal right-handed alpha-helix centered at mid along u (1.5 A/res, r=2.3 A, 100 deg/res)
            total_len = 1.50 * (n_res - 1)
            origin = mid - 0.5 * total_len * u
            phase = rng.uniform(0, 2 * math.pi) if noise > 0 else 0.0
            for k in range(n_res):
                ang = phase + math.radians(100.0 * k)
                X[s0 + k] = origin + (1.50 * k) * u + 2.30 * (math.cos(ang) * v1 + math.sin(ang) * v2)
        else:
            # Ideal pleated beta-strand along u (3.30 A/res, zig-zag +-0.9 A)
            total_len = 3.30 * (n_res - 1)
            origin = mid - 0.5 * total_len * u
            for k in range(n_res):
                pleat = 0.90 if (k % 2 == 0) else -0.90
                X[s0 + k] = origin + (3.30 * k) * u + pleat * v1

    # Interpolate unplaced loop/terminal residues smoothly
    placed = np.where(np.all(np.isfinite(X), axis=1))[0]
    if len(placed) < 4:
        return None
    # Leading N-terminal tail
    first = int(placed[0])
    if first > 0:
        d_dir = X[first] - X[min(L - 1, first + 1)]
        dn = np.linalg.norm(d_dir)
        d_dir = d_dir / dn if dn > 1e-3 else np.array([1.0, 0.0, 0.0])
        for i in range(first - 1, -1, -1):
            X[i] = X[i + 1] + 3.5 * d_dir
    # Trailing C-terminal tail
    last = int(placed[-1])
    if last < L - 1:
        d_dir = X[last] - X[max(0, last - 1)]
        dn = np.linalg.norm(d_dir)
        d_dir = d_dir / dn if dn > 1e-3 else np.array([1.0, 0.0, 0.0])
        for i in range(last + 1, L):
            X[i] = X[i - 1] + 3.5 * d_dir
    # Internal loops: smooth arched interpolation between adjacent placed anchors
    for idx_p in range(len(placed) - 1):
        a, b = int(placed[idx_p]), int(placed[idx_p + 1])
        if b - a <= 1:
            continue
        pa, pb = X[a], X[b]
        gap = b - a
        # Slight arch perpendicular to chord so chain has slack
        chord = pb - pa
        cn = np.linalg.norm(chord)
        perp = np.cross(chord, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(perp) < 1e-3:
            perp = np.cross(chord, np.array([1.0, 0.0, 0.0]))
        perp = perp / max(1e-6, np.linalg.norm(perp))
        arch = max(0.0, 0.35 * (gap * 3.4 - cn))
        for k in range(1, gap):
            frac = k / gap
            X[a + k] = (1.0 - frac) * pa + frac * pb + arch * math.sin(math.pi * frac) * perp

    if noise > 0:
        X = X + rng.normal(0.0, noise, size=X.shape)
    return X


def build_raw_bounds(
    belief: FoldBelief,
    seq: str,
    use_sse_layout: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int, str]]]:
    """Convert structured FoldBelief into raw CA lower/upper bound matrices."""
    L = len(seq)
    idx = np.arange(L)
    sep = np.abs(idx[:, None] - idx[None, :])

    L_mat = np.zeros((L, L), dtype=np.float64)
    U_mat = np.minimum(sep * 3.82, 3.82 * L).astype(np.float64)
    W_mat = np.zeros((L, L), dtype=np.float64)

    L_mat[sep >= 2] = 3.60
    for i in range(L - 1):
        lo = 2.85 if seq[i + 1] == "P" else 3.70
        L_mat[i, i + 1] = L_mat[i + 1, i] = lo
        U_mat[i, i + 1] = U_mat[i + 1, i] = 3.90
        W_mat[i, i + 1] = W_mat[i + 1, i] = 2.0

    for i in range(L - 2):
        L_mat[i, i + 2] = L_mat[i + 2, i] = 4.60
        U_mat[i, i + 2] = U_mat[i + 2, i] = 7.30

    flory_diam = max(28.0, 2.2 * (L ** 0.38) * 3.4 * belief.rg_scale)
    U_mat = np.minimum(U_mat, flory_diam)
    np.fill_diagonal(U_mat, 0.0)
    np.fill_diagonal(L_mat, 0.0)

    provenance: List[Tuple[int, int, str]] = []

    def add_bound(i0: int, j0: int, lo: float, hi: float, w: float, tag: str):
        if i0 == j0 or i0 < 0 or j0 < 0 or i0 >= L or j0 >= L:
            return
        lo = max(3.55 if abs(i0 - j0) >= 2 else 2.85, lo)
        hi = max(lo + 0.2, hi)
        if lo <= U_mat[i0, j0] and hi >= L_mat[i0, j0]:
            L_mat[i0, j0] = L_mat[j0, i0] = max(L_mat[i0, j0], lo)
            U_mat[i0, j0] = U_mat[j0, i0] = min(U_mat[i0, j0], hi)
        else:
            if w > W_mat[i0, j0]:
                L_mat[i0, j0] = L_mat[j0, i0] = lo
                U_mat[i0, j0] = U_mat[j0, i0] = hi
        W_mat[i0, j0] = W_mat[j0, i0] = max(W_mat[i0, j0], w)
        provenance.append((i0, j0, tag))

    sse_by_id: Dict[str, SSEElement] = {e.id: e for e in belief.sse}

    # 1. Intra-SSE geometric bounds (extend along full helix up to k=22 so long helices stay crisp!)
    for elem in belief.sse:
        s0, e0 = elem.start - 1, elem.end - 1
        conf = elem.confidence
        if elem.ss_type == "H":
            for i in range(s0, e0 + 1):
                for k in range(2, min(23, e0 - i + 1)):
                    d_id = _ideal_helix_ca_dist(k)
                    tol = 0.30 + 0.06 * k
                    w_k = (1.5 if k <= 8 else 0.7) * conf
                    add_bound(i, i + k, d_id - tol, d_id + tol, w_k, f"helix:{elem.id}")
        elif elem.ss_type == "E":
            for i in range(s0, e0 + 1):
                for k in range(2, min(9, e0 - i + 1)):
                    d_id = _ideal_strand_ca_dist(k)
                    tol = 0.40 + 0.12 * k
                    add_bound(i, i + k, d_id - tol, d_id + tol, 1.3 * conf, f"strand:{elem.id}")

    # 2. Macro-scale soft pairwise distances implied by SSE start_xyz / end_xyz layout (wide tolerance +-3.2 A)
    anc_idxs, anc_pts = _extract_sse_anchors(belief) if use_sse_layout else ([], np.zeros((0, 3)))
    if len(anc_idxs) >= 4:
        for a in range(len(anc_idxs)):
            for b in range(a + 1, len(anc_idxs)):
                i0, j0 = anc_idxs[a], anc_idxs[b]
                if abs(i0 - j0) < 4:
                    continue
                d_anc = float(np.linalg.norm(anc_pts[a] - anc_pts[b]))
                if 4.0 <= d_anc <= flory_diam:
                    tol = max(2.8, 0.20 * d_anc)
                    add_bound(i0, j0, max(3.8, d_anc - tol), d_anc + tol, 0.55, "sse_layout")

    # 3. Beta-sheet register bounds
    for bp in belief.beta_pairings:
        w = 1.8 * bp.confidence
        pairs0 = [(i - 1, j - 1) for i, j in bp.pairs]
        for i0, j0 in pairs0:
            add_bound(i0, j0, 4.30, 5.45, w, f"beta:{bp.strand1}-{bp.strand2}")
        for idx_p in range(len(pairs0) - 1):
            i_a, j_a = pairs0[idx_p]
            i_b, j_b = pairs0[idx_p + 1]
            add_bound(i_a, j_b, 5.10, 7.10, 1.0 * w, f"beta_diag:{bp.strand1}-{bp.strand2}")
            add_bound(i_b, j_a, 5.10, 7.10, 1.0 * w, f"beta_diag:{bp.strand1}-{bp.strand2}")

    # 4. SSE-to-SSE packing bounds
    for sc in belief.sse_contacts:
        e1 = sse_by_id.get(sc.sse1)
        e2 = sse_by_id.get(sc.sse2)
        if e1 is None or e2 is None:
            continue
        r1 = list(range(e1.start - 1, e1.end))
        r2 = list(range(e2.start - 1, e2.end))
        d_target = sc.ca_dist
        w = 1.05 * sc.confidence

        if sc.packing in ("antiparallel", "parallel"):
            r2_ord = list(reversed(r2)) if sc.packing == "antiparallel" else r2
            n_pts = min(5, max(2, min(len(r1), len(r2_ord)) // 2))
            idx1 = np.linspace(0, len(r1) - 1, n_pts).round().astype(int)
            idx2 = np.linspace(0, len(r2_ord) - 1, n_pts).round().astype(int)
            for a, b in zip(idx1, idx2):
                i0, j0 = r1[a], r2_ord[b]
                if abs(i0 - j0) >= 3:
                    add_bound(i0, j0, max(4.2, d_target - 1.8), d_target + 2.0, w, f"pack:{sc.sse1}-{sc.sse2}")
        else:
            m1 = r1[len(r1) // 2]
            m2 = r2[len(r2) // 2]
            if abs(m1 - m2) >= 3:
                add_bound(m1, m2, max(4.5, d_target - 2.0), d_target + 2.2, w, f"pack_mid:{sc.sse1}-{sc.sse2}")
            for q1 in (r1[len(r1) // 4], r1[(3 * len(r1)) // 4]):
                for q2 in (r2[len(r2) // 4], r2[(3 * len(r2)) // 4]):
                    if abs(q1 - q2) >= 3:
                        add_bound(q1, q2, 4.2, d_target + 6.0, 0.35 * w, f"pack_env:{sc.sse1}-{sc.sse2}")

    # 5. Explicit residue-residue contacts
    for c in belief.contacts:
        i0, j0 = c.i - 1, c.j - 1
        if c.atom == "CA":
            lo, hi = c.d_min, c.d_max
        elif c.atom == "CB":
            lo, hi = max(3.8, c.d_min - 1.5), c.d_max + 2.8
        else:
            lo, hi = 4.2, 6.2
        add_bound(i0, j0, lo, hi, 1.3 * c.weight, f"contact:{c.kind}")

    return L_mat, U_mat, W_mat, provenance


def triangle_bound_smoothing(
    L_raw: np.ndarray,
    U_raw: np.ndarray,
    max_iters: int = 2,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, object]], int]:
    """Exact Floyd-Warshall / Havel (1983) Triangle Inequality Bound Smoothing."""
    L = L_raw.shape[0]
    U = U_raw.copy()
    Lo = L_raw.copy()

    for k in range(L):
        via_k = U[:, k : k + 1] + U[k : k + 1, :]
        np.minimum(U, via_k, out=U)
    np.fill_diagonal(U, 0.0)

    for _ in range(max_iters):
        for k in range(L):
            cand1 = Lo[:, k : k + 1] - U[k : k + 1, :]
            cand2 = Lo[k : k + 1, :] - U[:, k : k + 1]
            np.maximum(Lo, cand1, out=Lo)
            np.maximum(Lo, cand2, out=Lo)
        np.fill_diagonal(Lo, 0.0)

    contradictions: List[Dict[str, object]] = []
    viol = Lo - U
    ii, jj = np.where(np.triu(viol, k=1) > 1e-6)
    total_contras = int(len(ii))
    if total_contras > 0:
        order = np.argsort(-viol[ii, jj])
        for idx in order[:20]:
            i, j = int(ii[idx]), int(jj[idx])
            if viol[i, j] > 0.25:
                contradictions.append(
                    {
                        "i": i + 1,
                        "j": j + 1,
                        "lower": round(float(Lo[i, j]), 2),
                        "upper": round(float(U[i, j]), 2),
                        "violation_A": round(float(viol[i, j]), 2),
                    }
                )
        # Repair EVERY inverted interval (Lo > U), then re-close upper bounds and clip Lo <= U
        mask = Lo > U
        mid = 0.5 * (Lo[mask] + U[mask])
        Lo[mask] = np.maximum(3.5, mid - 0.5)
        U[mask] = mid + 0.5
        for k in range(L):
            np.minimum(U, U[:, k : k + 1] + U[k : k + 1, :], out=U)
        np.minimum(Lo, U, out=Lo)
        np.fill_diagonal(Lo, 0.0)
        np.fill_diagonal(U, 0.0)

    return Lo, U, contradictions, total_contras


def _metric_mds(D: np.ndarray) -> np.ndarray:
    D2 = D * D
    row_mean = D2.mean(axis=1, keepdims=True)
    col_mean = D2.mean(axis=0, keepdims=True)
    grand_mean = D2.mean()
    G = -0.5 * (D2 - row_mean - col_mean + grand_mean)
    G = 0.5 * (G + G.T)
    eigvals, eigvecs = np.linalg.eigh(G)
    idx = np.argsort(eigvals)[::-1][:3]
    vals = np.maximum(eigvals[idx], 1e-6)
    vecs = eigvecs[:, idx]
    return vecs * np.sqrt(vals)[None, :]


def _helix_chirality_score(X: np.ndarray, belief: FoldBelief) -> float:
    score = 0.0
    for elem in belief.sse:
        if elem.ss_type != "H":
            continue
        s0, e0 = elem.start - 1, elem.end - 1
        for i in range(s0, e0 - 2):
            v1 = X[i + 1] - X[i]
            v2 = X[i + 2] - X[i + 1]
            v3 = X[i + 3] - X[i + 2]
            score += float(np.dot(np.cross(v1, v2), v3))
    return score


def _disambiguate_chirality(
    X: np.ndarray,
    belief: FoldBelief,
    anc_idxs: List[int],
    anc_pts: np.ndarray,
    fallback_flip: bool = False,
) -> np.ndarray:
    """Resolve O(3) reflection ambiguity using non-coplanar macro-scale chiral SSE anchors or right-handed helices."""
    if len(anc_idxs) >= 4:
        X_mir = X.copy()
        X_mir[:, 2] *= -1.0
        p1, _, _ = kabsch_align(X[anc_idxs], anc_pts)
        p2, _, _ = kabsch_align(X_mir[anc_idxs], anc_pts)
        err1 = float(np.mean(np.sum((p1 - anc_pts) ** 2, axis=1)))
        err2 = float(np.mean(np.sum((p2 - anc_pts) ** 2, axis=1)))
        # Only trust anchor handedness when anchors are genuinely 3D (non-coplanar -> distinct mirror errors)
        if abs(err1 - err2) > 0.5:
            return X if err1 <= err2 else X_mir

    has_helices = any(e.ss_type == "H" and (e.end - e.start + 1) >= 5 for e in belief.sse)
    if has_helices:
        if _helix_chirality_score(X, belief) < 0:
            X = X.copy()
            X[:, 2] *= -1.0
        return X

    if fallback_flip:
        X = X.copy()
        X[:, 2] *= -1.0
    return X


def run_triangle_dg(
    belief: FoldBelief,
    seq: str,
    num_samples: int = 8,
    seed: int = 42,
    use_triangle_smoothing: bool = True,
    use_sse_layout_seeds: bool = True,
) -> DistanceGeometryResult:
    """Build bounds, apply triangle smoothing, and generate `num_samples` chiral 3D CA seeds."""
    L_raw, U_raw, W_mat, _ = build_raw_bounds(belief, seq, use_sse_layout=use_sse_layout_seeds)

    if use_triangle_smoothing:
        L_sm, U_sm, contradictions, total_contras = triangle_bound_smoothing(L_raw, U_raw)
    else:
        L_sm, U_sm, contradictions, total_contras = L_raw.copy(), np.maximum(L_raw, U_raw), [], 0

    rng = np.random.default_rng(seed)
    L = len(seq)
    anc_idxs, anc_pts = _extract_sse_anchors(belief) if use_sse_layout_seeds else ([], np.zeros((0, 3)))
    mds_coords: List[np.ndarray] = []

    if use_sse_layout_seeds and len(anc_idxs) >= 4 and num_samples >= 4:
        s0 = _build_sse_layout_seed(belief, L, rng, noise=0.0)
        s1 = _build_sse_layout_seed(belief, L, rng, noise=1.2)
        if s0 is not None:
            mds_coords.append(s0)
        if s1 is not None:
            mds_coords.append(s1)

    flory_diam = max(22.0, 2.2 * (L ** 0.38) * 2.5 * belief.rg_scale)
    U_mds = np.maximum(L_sm, np.minimum(U_sm, flory_diam))
    remaining = num_samples - len(mds_coords)
    for m in range(remaining):
        if m == 0:
            D = 0.65 * L_sm + 0.35 * U_mds
        else:
            u = rng.beta(1.5, 2.8, size=(L, L))
            u = 0.5 * (u + u.T)
            D = L_sm + u * (U_mds - L_sm)
            for i in range(L - 1):
                D[i, i + 1] = D[i + 1, i] = 3.80
        np.fill_diagonal(D, 0.0)
        X = _metric_mds(D)
        X = _disambiguate_chirality(X, belief, anc_idxs, anc_pts, fallback_flip=(m % 2 == 1))
        if m >= 2:
            X = X + rng.normal(0.0, 0.4, size=X.shape)
        mds_coords.append(X.astype(np.float64))

    return DistanceGeometryResult(
        L_raw=L_raw,
        U_raw=U_raw,
        L_smooth=L_sm,
        U_smooth=U_sm,
        pair_weights=W_mat,
        contradictions=contradictions,
        num_contradictions=total_contras,
        mds_coords=mds_coords,
    )
