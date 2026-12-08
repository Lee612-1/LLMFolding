"""Matched-Evidence Train-Only Neural Comparator (Codex Review #13 Spec).

Architecture (strictly matching Codex Review #13 §2):
  - Randomly initialized 4-block Pre-LN residue Transformer:
      width=128, 4 heads, FFN=256, AA embedding (21) + position embedding (512).
  - Broadcast learned projection of displayed `log1p(Neff)`.
  - Per-head learned attention bias from symmetric `(listed_edge_indicator, displayed_z, displayed_rank)`
    parsed strictly from the EXACT same serialized text evidence packet given to GPT-6.2.
  - Ordered pair head on `[h_i, h_j, h_i * h_j, (j - i) / L]` -> width-128 GELU ->
      24-bin theta, 24-bin omega (averaged exchanged probabilities for symmetry), 12-bin phi.
  - Fixed minimum-expected-angular-error bin-center decoder with deterministic tie rule
    (smallest bin index within 1e-12 tolerance).

Strict matched-evidence contract:
  - Input at BOTH training and inference is parsed ONLY from the exact serialized text block
    produced by `serialize_evidence_packet(seq, neff, dca_top40)` — byte-for-byte identical
    to `_build_evidence_block(item, "seq_plus_msa")` in `run_dev_p3_representations.py`.
  - Excludes pair-source labels, unrounded scores, full MSA/DCA tensors, pretrained embeddings,
    and GeoOrientNet-Base outputs.
  - Provides `audit_roundtrip_packet` verifying SHA-256 packet identity and exact parsed-feature parity.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AA_ORDER)}
UNK_AA_IDX = 20

# Canonical 24-bin circular centers [-172.5, ..., +172.5] and 12-bin polar centers [7.5, ..., 172.5]
CIRC_24_CENTERS = -180.0 + (np.arange(24, dtype=np.float64) + 0.5) * 15.0
POLAR_12_CENTERS = (np.arange(12, dtype=np.float64) + 0.5) * 15.0


def _build_circ_dist_matrix(centers_deg: np.ndarray) -> np.ndarray:
    diff = np.abs(((centers_deg[:, None] - centers_deg[None, :] + 180.0) % 360.0) - 180.0)
    return diff.astype(np.float64)


def _build_linear_dist_matrix(centers_deg: np.ndarray) -> np.ndarray:
    return np.abs(centers_deg[:, None] - centers_deg[None, :]).astype(np.float64)


CIRC_24_DIST_MAT = _build_circ_dist_matrix(CIRC_24_CENTERS)
POLAR_12_DIST_MAT = _build_linear_dist_matrix(POLAR_12_CENTERS)


def decode_min_expected_angular_error(
    probs: np.ndarray,
    circular: bool = True,
    tie_tol: float = 1e-12,
) -> float:
    """Fixed minimum-expected-angular-error bin-center decoder with deterministic smallest-index tie rule."""
    p = np.asarray(probs, dtype=np.float64)
    if circular:
        assert p.shape == (24,), f"Expected 24 circular bins, got {p.shape}"
        exp_err = CIRC_24_DIST_MAT @ p
        centers = CIRC_24_CENTERS
    else:
        assert p.shape == (12,), f"Expected 12 polar bins, got {p.shape}"
        exp_err = POLAR_12_DIST_MAT @ p
        centers = POLAR_12_CENTERS
    min_err = float(np.min(exp_err))
    # Deterministic tie rule: smallest bin index within tie_tol of min_err
    best_idx = int(np.where(exp_err <= min_err + tie_tol)[0][0])
    return float(centers[best_idx])


def serialize_evidence_packet(seq: str, neff: float, dca_top40: List[dict]) -> str:
    """Serialize sequence + Neff + top-40 DCA into the EXACT byte-for-byte GPT prompt evidence block."""
    L = len(seq)
    idx_seq = " ".join(f"{k+1}{seq[k]}" for k in range(L))
    neff_disp = round(float(neff), 2)
    dca_items = dca_top40[:40]
    dca_lines = ", ".join(
        f"({int(c['i'])},{int(c['j'])}:z={round(float(c['z']), 2)})"
        for c in dca_items
    )
    ev = (
        f"MSA / Coevolution Evidence (anonymous sequence-only search):\n"
        f"- Effective MSA depth Neff = {neff_disp}\n"
        f"- Top-40 long-range DCA couplings (1-indexed i,j and APC Z-score): "
        f"{dca_lines if dca_lines else 'NONE (shallow MSA)'}\n"
    )
    return f"Target protein length L = {L}.\nIndexed sequence (1..{L}):\n{idx_seq}\n{ev}"


@dataclass(frozen=True)
class ParsedEvidencePacket:
    L: int
    seq: str
    neff: float
    edges: Tuple[Tuple[int, int, float, int], ...]  # (i_0idx, j_0idx, displayed_z, rank_1based)
    packet_sha256: str


_RE_LEN = re.compile(r"^Target protein length L = (\d+)\.$")
_RE_NEFF = re.compile(r"^- Effective MSA depth Neff = ([-+]?\d+(?:\.\d+)?)$")
_RE_DCA_LINE = re.compile(
    r"^- Top-40 long-range DCA couplings \(1-indexed i,j and APC Z-score\): (.*)$"
)
_RE_EDGE = re.compile(r"\((\d+),(\d+):z=([-+]?\d+(?:\.\d+)?)\)")


def parse_evidence_packet(packet_text: str) -> ParsedEvidencePacket:
    """Parse ONLY the serialized evidence packet string into exact discrete/displayed fields."""
    packet_sha256 = hashlib.sha256(packet_text.encode("utf-8")).hexdigest()
    lines = packet_text.splitlines()
    if len(lines) < 6:
        raise ValueError(f"Malformed evidence packet (only {len(lines)} lines)")

    m_len = _RE_LEN.match(lines[0].strip())
    if not m_len:
        raise ValueError(f"Cannot parse length line: {lines[0]!r}")
    L = int(m_len.group(1))

    # Indexed sequence line: "1M 2Q 3I ..."
    seq_tokens = lines[2].strip().split()
    if len(seq_tokens) != L:
        raise ValueError(f"Indexed sequence length mismatch: {len(seq_tokens)} vs L={L}")
    seq_chars = []
    for k, tok in enumerate(seq_tokens, start=1):
        if not tok.startswith(str(k)) or len(tok) != len(str(k)) + 1:
            raise ValueError(f"Malformed indexed residue token {tok!r} at pos {k}")
        seq_chars.append(tok[-1])
    seq = "".join(seq_chars)

    # Neff line
    neff_val: Optional[float] = None
    dca_raw: Optional[str] = None
    for ln in lines[3:]:
        s = ln.strip()
        m_n = _RE_NEFF.match(s)
        if m_n:
            neff_val = float(m_n.group(1))
        m_d = _RE_DCA_LINE.match(s)
        if m_d:
            dca_raw = m_d.group(1).strip()

    if neff_val is None or dca_raw is None:
        raise ValueError("Missing Neff or DCA line in serialized evidence packet")

    edges: List[Tuple[int, int, float, int]] = []
    if dca_raw != "NONE (shallow MSA)":
        for rank, m in enumerate(_RE_EDGE.finditer(dca_raw), start=1):
            i1, j1, z_s = int(m.group(1)), int(m.group(2)), float(m.group(3))
            if not (1 <= i1 <= L and 1 <= j1 <= L and i1 != j1):
                raise ValueError(f"Out-of-bounds DCA edge ({i1},{j1}) for L={L}")
            edges.append((i1 - 1, j1 - 1, z_s, rank))

    return ParsedEvidencePacket(
        L=L,
        seq=seq,
        neff=neff_val,
        edges=tuple(edges),
        packet_sha256=packet_sha256,
    )


def parsed_packet_to_tensors(parsed: ParsedEvidencePacket) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert a ParsedEvidencePacket into model input tensors (aa_idx, log_neff, edge_feats).

    Returns:
      - aa_idx: (L,) LongTensor in [0..20]
      - log_neff: (1,) FloatTensor = [log1p(max(0.0, neff))]
      - edge_feats: (L, L, 3) FloatTensor, strictly symmetric on listed endpoints:
          ch 0: listed_edge_indicator (1.0 if listed else 0.0)
          ch 1: displayed_z / 5.0 (0.0 if unlisted)
          ch 2: (41.0 - rank_1based) / 40.0 (in [0.025, 1.0] if listed else 0.0)
    """
    L = parsed.L
    aa_idx = torch.tensor([AA_TO_IDX.get(ch, UNK_AA_IDX) for ch in parsed.seq], dtype=torch.long)
    log_neff = torch.tensor([math.log1p(max(0.0, parsed.neff))], dtype=torch.float32)
    edge_feats = torch.zeros((L, L, 3), dtype=torch.float32)
    for i0, j0, z_val, rank in parsed.edges:
        # Enforce strict symmetry on listed endpoints (if duplicate edge ever occurred, keep higher-rank/first)
        if edge_feats[i0, j0, 0] == 0.0:
            v0 = 1.0
            v1 = float(z_val) / 5.0
            v2 = (41.0 - float(rank)) / 40.0
            edge_feats[i0, j0, 0] = v0
            edge_feats[i0, j0, 1] = v1
            edge_feats[i0, j0, 2] = v2
            edge_feats[j0, i0, 0] = v0
            edge_feats[j0, i0, 1] = v1
            edge_feats[j0, i0, 2] = v2
    return aa_idx, log_neff, edge_feats


def audit_roundtrip_packet(seq: str, neff: float, dca_top40: List[dict], reference_packet_text: Optional[str] = None) -> Dict[str, object]:
    """Audit byte-for-byte packet SHA-256 identity and exact round-trip feature parity."""
    pkt = serialize_evidence_packet(seq, neff, dca_top40)
    parsed = parse_evidence_packet(pkt)
    aa_idx, log_neff, edge_feats = parsed_packet_to_tensors(parsed)

    # Reconstruct exact displayed inputs from tensors
    recon_seq = "".join(AA_ORDER[int(x)] if int(x) < 20 else "X" for x in aa_idx.tolist())
    expected_seq = "".join(ch if ch in AA_TO_IDX else "X" for ch in seq)
    assert recon_seq == expected_seq, "Sequence round-trip mismatch"
    assert abs(float(log_neff.item()) - math.log1p(max(0.0, round(float(neff), 2)))) < 1e-6, "Neff round-trip mismatch"
    assert torch.allclose(edge_feats, edge_feats.transpose(0, 1)), "Edge features not symmetric"

    expected_edges = [
        (int(c["i"]) - 1, int(c["j"]) - 1, round(float(c["z"]), 2), r)
        for r, c in enumerate(dca_top40[:40], start=1)
    ]
    assert list(parsed.edges) == expected_edges, f"Parsed edge list mismatch: {len(parsed.edges)} vs {len(expected_edges)}"
    for i0, j0, z_disp, rank in expected_edges:
        assert abs(float(edge_feats[i0, j0, 0]) - 1.0) < 1e-6
        assert abs(float(edge_feats[i0, j0, 1]) * 5.0 - z_disp) < 1e-4
        assert abs(41.0 - float(edge_feats[i0, j0, 2]) * 40.0 - rank) < 1e-4

    ref_match = None
    if reference_packet_text is not None:
        ref_sha = hashlib.sha256(reference_packet_text.encode("utf-8")).hexdigest()
        ref_match = (ref_sha == parsed.packet_sha256)
        assert ref_match, f"Reference GPT packet SHA-256 mismatch: {ref_sha} != {parsed.packet_sha256}"

    return {
        "packet_sha256": parsed.packet_sha256,
        "L": parsed.L,
        "neff_displayed": parsed.neff,
        "n_edges": len(parsed.edges),
        "reference_packet_exact_match": ref_match,
    }


class BiasedTransformerBlock(nn.Module):
    """Pre-LN Transformer block with per-head additive symmetric pairwise attention bias."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, d_ff: int = 256, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        """x: (L, D), attn_bias: (H, L, L)."""
        L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(L, 3, self.n_heads, self.d_head)
        q = qkv[:, 0].transpose(0, 1)  # (H, L, d_h)
        k = qkv[:, 1].transpose(0, 1)  # (H, L, d_h)
        v = qkv[:, 2].transpose(0, 1)  # (H, L, d_h)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias  # (H, L, L)
        attn = self.attn_drop(F.softmax(logits, dim=-1))
        ctx = torch.matmul(attn, v).transpose(0, 1).contiguous().view(L, D)
        x = x + self.resid_drop(self.out_proj(ctx))
        x = x + self.ffn(self.norm2(x))
        return x


class MatchedEvidenceOrientTransformer(nn.Module):
    """Exact Codex Review #13 4-block residue Transformer comparator (width=128, 4 heads, FFN=256)."""

    def __init__(
        self,
        d_model: int = 128,
        n_blocks: int = 4,
        n_heads: int = 4,
        d_ff: int = 256,
        max_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.config = {
            "d_model": d_model,
            "n_blocks": n_blocks,
            "n_heads": n_heads,
            "d_ff": d_ff,
            "max_len": max_len,
            "dropout": dropout,
        }
        self.aa_emb = nn.Embedding(21, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.neff_proj = nn.Linear(1, d_model)
        self.in_drop = nn.Dropout(dropout)

        # Standard relative-position attention bias clip(j - i, -32, 32) + 32 -> (65, n_heads)
        self.rel_pos_bias = nn.Embedding(65, n_heads)

        # Per-head learned bias from symmetric (listed_edge_indicator, displayed_z, displayed_rank)
        # Masked by listed_edge_indicator so non-listed pairs receive exact 0 bias!
        self.edge_bias_mlp = nn.Sequential(
            nn.Linear(3, 16),
            nn.GELU(),
            nn.Linear(16, n_heads),
        )

        self.blocks = nn.ModuleList([
            BiasedTransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(n_blocks)
        ])
        self.final_norm = nn.LayerNorm(d_model)

        # Ordered pair head: [h_i, h_j, h_i * h_j, (j - i) / L] -> width-128 GELU -> 24 theta + 24 omega + 12 phi
        pair_in_dim = 3 * d_model + 1
        self.pair_head = nn.Sequential(
            nn.Linear(pair_in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 24 + 24 + 12),
        )

    def encode_residues(
        self,
        aa_idx: torch.Tensor,
        log_neff: torch.Tensor,
        edge_feats: torch.Tensor,
    ) -> torch.Tensor:
        L = aa_idx.shape[0]
        pos = torch.arange(L, device=aa_idx.device, dtype=torch.long)
        x = self.aa_emb(aa_idx) + self.pos_emb(pos) + self.neff_proj(log_neff).unsqueeze(0)
        x = self.in_drop(x)

        rel = torch.clamp(pos[None, :] - pos[:, None], -32, 32) + 32  # (L, L)
        rel_bias = self.rel_pos_bias(rel)  # (L, L, H)

        listed_mask = edge_feats[..., 0:1]  # (L, L, 1), 1 on listed endpoints else 0
        raw_bias = self.edge_bias_mlp(edge_feats) * listed_mask  # (L, L, H)
        attn_bias = (rel_bias + raw_bias).permute(2, 0, 1).contiguous()  # (H, L, L)

        for blk in self.blocks:
            x = blk(x, attn_bias)
        return self.final_norm(x)

    def predict_ordered_pairs(
        self,
        h: torch.Tensor,
        pair_i: torch.Tensor,
        pair_j: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Predict 24-bin theta, symmetrized 24-bin omega probs, and 12-bin phi for ordered pairs (i, j)."""
        L = float(h.shape[0])
        hi = h[pair_i]
        hj = h[pair_j]
        rel_ij = ((pair_j - pair_i).float() / L).unsqueeze(-1)
        rel_ji = -rel_ij

        feat_ij = torch.cat([hi, hj, hi * hj, rel_ij], dim=-1)
        feat_ji = torch.cat([hj, hi, hj * hi, rel_ji], dim=-1)

        out_ij = self.pair_head(feat_ij)
        out_ji = self.pair_head(feat_ji)

        logits_theta = out_ij[:, :24]
        logits_om_ij = out_ij[:, 24:48]
        logits_om_ji = out_ji[:, 24:48]
        logits_phi = out_ij[:, 48:60]

        p_theta = F.softmax(logits_theta, dim=-1)
        p_omega = 0.5 * (F.softmax(logits_om_ij, dim=-1) + F.softmax(logits_om_ji, dim=-1))
        p_phi = F.softmax(logits_phi, dim=-1)

        return {
            "logits_theta": logits_theta,
            "logits_phi": logits_phi,
            "p_theta": p_theta,
            "p_omega": p_omega,
            "p_phi": p_phi,
        }

    @torch.no_grad()
    def predict_from_packet(
        self,
        packet_text: str,
        requested_pairs_1idx: List[Tuple[int, int]],
        device: Optional[torch.device] = None,
    ) -> Tuple[Dict[Tuple[int, int], Dict[str, float]], str]:
        """Pure matched-evidence inference from serialized text packet ONLY.

        Returns:
          (predictions keyed by (i_1idx, j_1idx) -> {omega_deg, theta_ij_deg, theta_ji_deg, phi_ij_deg, phi_ji_deg},
           packet_sha256)
        """
        self.eval()
        if device is None:
            device = next(self.parameters()).device
        parsed = parse_evidence_packet(packet_text)
        aa_idx, log_neff, edge_feats = parsed_packet_to_tensors(parsed)
        h = self.encode_residues(aa_idx.to(device), log_neff.to(device), edge_feats.to(device))

        # Build both directions (i, j) and (j, i) in one batch
        ii = [i1 - 1 for i1, j1 in requested_pairs_1idx]
        jj = [j1 - 1 for i1, j1 in requested_pairs_1idx]
        p_i = torch.tensor(ii + jj, dtype=torch.long, device=device)
        p_j = torch.tensor(jj + ii, dtype=torch.long, device=device)
        out = self.predict_ordered_pairs(h, p_i, p_j)

        n = len(requested_pairs_1idx)
        p_th = out["p_theta"].cpu().numpy()
        p_om = out["p_omega"].cpu().numpy()
        p_ph = out["p_phi"].cpu().numpy()

        preds: Dict[Tuple[int, int], Dict[str, float]] = {}
        for k, (i1, j1) in enumerate(requested_pairs_1idx):
            preds[(i1, j1)] = {
                "omega_deg": decode_min_expected_angular_error(p_om[k], circular=True),
                "theta_ij_deg": decode_min_expected_angular_error(p_th[k], circular=True),
                "theta_ji_deg": decode_min_expected_angular_error(p_th[n + k], circular=True),
                "phi_ij_deg": decode_min_expected_angular_error(p_ph[k], circular=False),
                "phi_ji_deg": decode_min_expected_angular_error(p_ph[n + k], circular=False),
            }
        return preds, parsed.packet_sha256
