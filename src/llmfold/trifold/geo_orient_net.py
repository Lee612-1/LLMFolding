"""GeoOrientNet: Lightweight 2D Distogram + Orientation (omega, theta, phi) Decoder + Zero-Init Belief Adapter.

Strictly implements Codex Review #8 specifications:
  1. Universal `GeoOrientNetBase` (~6.5M params): Dilated 2D ResNet + Axial Row/Col Self-Attention
     consuming Channel A (sequence + MSA/PSSM + plmDCA + Potts) and predicting exact canonical
     (37 dist / 25 omega / 25 theta / 13 phi + 3-class SSE) probability distributions.
  2. Compact, regularized `BeliefConditionedGeoOrientNet`: attaches a lightweight (~200K param)
     zero-output-projected Residual Belief Adapter at 4 depths of the FROZEN identical base checkpoint,
     consuming standardized 10-channel Channel B (1D SSE + 2D antiparallel/parallel beta-registers
     + curated contacts + non-contact separation masks).
  3. Includes exact separation-matched belief shuffling (`shuffle_belief_tensor_matched`) so the
     negative control preserves marginal contact density at every |i-j| band!
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llmfold.trifold.dca_physics import AA_ALPHABET, CF_ALPHA, CF_BETA, KD_HYDRO
from llmfold.trifold.frame_gas_dense import DIST_N_BINS, OMEGA_N_BINS, PHI_N_BINS, THETA_N_BINS
from llmfold.trifold.schema import FoldBelief

AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ALPHABET[:20])}


def build_channel_a_features(seq: str, dca: Optional[Dict]) -> np.ndarray:
    """Build strictly identical Channel A input tensor of shape (166, L, L) float32.

    When `dca` is None or `neff < 2.0` (single-sequence/orphan), MSA/DCA slots are cleanly zeroed
    and `has_msa = 0.0`, while sequence features remain intact.
    """
    L = len(seq)
    f1d = np.zeros((48, L), dtype=np.float32)
    for i, aa in enumerate(seq):
        idx = AA_TO_IDX.get(aa, 20)
        f1d[idx, i] = 1.0
        f1d[42, i] = KD_HYDRO.get(aa, 0.0) / 4.5
        f1d[43, i] = CF_ALPHA.get(aa, 1.0) - 1.0
        f1d[44, i] = CF_BETA.get(aa, 1.0) - 1.0

    neff = float(dca.get("neff", 1.0)) if dca is not None else 1.0
    has_msa = 1.0 if (dca is not None and neff >= 2.0) else 0.0
    if dca is not None and has_msa > 0.5:
        pssm = dca.get("pssm")
        if pssm is not None and np.asarray(pssm).shape == (L, 21):
            f1d[21:42, :] = np.asarray(pssm, dtype=np.float32).T
        else:
            f1d[21:42, :] = f1d[0:21, :]
        f1d[45, :] = np.asarray(dca.get("msa_entropy", np.zeros(L)), dtype=np.float32) / 4.32
        f1d[46, :] = np.asarray(dca.get("msa_gap_frac", np.zeros(L)), dtype=np.float32)
        f1d[47, :] = np.clip(np.asarray(dca.get("helix_potts", np.zeros(L)), dtype=np.float32), -3.0, 6.0) / 3.0
    else:
        f1d[21:42, :] = f1d[0:21, :]

    # Outer concat 1D -> (96, L, L)
    f2d = np.zeros((166, L, L), dtype=np.float32)
    f2d[0:48, :, :] = f1d[:, :, None]
    f2d[48:96, :, :] = f1d[:, None, :]

    # Relative separation one-hot clip(j - i, -32, 32) -> 65 channels [96..161)
    idx = np.arange(L)
    rel = np.clip(idx[None, :] - idx[:, None], -32, 32) + 32  # 0..64
    f2d[96 + rel, idx[:, None], idx[None, :]] = 1.0

    # Pairwise DCA & scalar channels [161..166)
    if dca is not None and has_msa > 0.5:
        apc = np.asarray(dca.get("apc_matrix", np.zeros((L, L))), dtype=np.float32)
        z = np.asarray(dca.get("z_matrix", np.zeros((L, L))), dtype=np.float32)
        f2d[161] = np.clip(apc * 5.0, -3.0, 6.0)
        f2d[162] = np.clip(z / 3.0, -2.0, 5.0)
    f2d[163] = math.log1p(max(0.0, neff)) / 10.0
    f2d[164] = has_msa
    f2d[165] = (np.abs(idx[None, :] - idx[:, None]) <= 5).astype(np.float32)
    return f2d


def belief_to_channel_b_tensor(belief: FoldBelief, L: int) -> np.ndarray:
    """Convert any structured `FoldBelief` (Potts OR gpt-6.2-astra) into canonical (10, L, L) float32 Channel B.

    Channels:
      0..2 : 1D SSE belief [P(C), P(H), P(E)] for residue i
      3..5 : 1D SSE belief [P(C), P(H), P(E)] for residue j
      6    : 2D antiparallel beta-strand register mask (symmetric)
      7    : 2D parallel beta-strand register mask (symmetric)
      8    : 2D curated/predicted positive contact weight map (symmetric, [0, 1])
      9    : 2D explicit non-contact separation mask (symmetric, [0, 1])
    """
    sse_1d = np.zeros((3, L), dtype=np.float32)
    sse_1d[0, :] = 1.0  # default C
    for el in belief.sse:
        c_idx = 1 if el.ss_type == "H" else (2 if el.ss_type == "E" else 0)
        conf = float(max(0.2, min(1.0, el.confidence)))
        for k in range(max(0, el.start - 1), min(L, el.end)):
            sse_1d[:, k] = 0.0
            sse_1d[c_idx, k] = conf
            sse_1d[0, k] = 1.0 - conf if c_idx != 0 else 1.0

    ch_b = np.zeros((10, L, L), dtype=np.float32)
    ch_b[0:3, :, :] = sse_1d[:, :, None]
    ch_b[3:6, :, :] = sse_1d[:, None, :]

    for bp in belief.beta_pairings:
        ch_idx = 6 if bp.orientation == "antiparallel" else 7
        conf = float(max(0.2, min(1.0, bp.confidence)))
        for i1, j1 in bp.pairs:
            a, b = i1 - 1, j1 - 1
            if 0 <= a < L and 0 <= b < L and a != b:
                ch_b[ch_idx, a, b] = max(ch_b[ch_idx, a, b], conf)
                ch_b[ch_idx, b, a] = max(ch_b[ch_idx, b, a], conf)

    for c in belief.contacts:
        a, b = c.i - 1, c.j - 1
        if 0 <= a < L and 0 <= b < L and a != b:
            if getattr(c, "kind", "contact") == "non_contact" or c.d_min >= 12.0:
                val = min(1.0, c.d_min / 25.0)
                ch_b[9, a, b] = max(ch_b[9, a, b], val)
                ch_b[9, b, a] = max(ch_b[9, b, a], val)
            else:
                val = min(1.0, max(0.0, float(c.weight) / 2.0))
                ch_b[8, a, b] = max(ch_b[8, a, b], val)
                ch_b[8, b, a] = max(ch_b[8, b, a], val)
    return ch_b


def shuffle_belief_tensor_matched(ch_b: np.ndarray, seed: int = 42) -> np.ndarray:
    """Separation-matched belief shuffle negative control (Codex Review #8 Point 2!).

    Preserves exact marginal density at EVERY sequence separation |i-j| (for 2D channels 6..9)
    and exact SSE composition/run-lengths via random cyclic roll (for 1D channels 0..5),
    destroying ONLY true structural alignment!
    """
    rng = np.random.default_rng(seed)
    L = ch_b.shape[1]
    out = np.zeros_like(ch_b)

    # 1. Cyclic shift of 1D SSE profile by a non-trivial shift in [L//5, 4*L//5]
    shift = int(rng.integers(max(1, L // 5), max(2, (4 * L) // 5)))
    sse_1d = np.roll(ch_b[0:3, :, 0], shift=shift, axis=1)
    out[0:3, :, :] = sse_1d[:, :, None]
    out[3:6, :, :] = sse_1d[:, None, :]

    # 2. Permute 2D channels (6..9) strictly within each diagonal offset d = |i - j|!
    for ch_idx in range(6, 10):
        mat = ch_b[ch_idx]
        shuf = np.zeros((L, L), dtype=np.float32)
        for d in range(1, L):
            vals = np.array([mat[i, i + d] for i in range(L - d)], dtype=np.float32)
            if np.any(vals > 0):
                rng.shuffle(vals)
                for i in range(L - d):
                    shuf[i, i + d] = vals[i]
                    shuf[i + d, i] = vals[i]
        out[ch_idx] = shuf
    return out


class DilatedResBlock2D(nn.Module):
    def __init__(self, dim: int, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.InstanceNorm2d(dim, affine=True),
            nn.ELU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=dilation, dilation=dilation),
            nn.InstanceNorm2d(dim, affine=True),
            nn.ELU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(dim, dim, kernel_size=3, padding=dilation, dilation=dilation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class AxialPairAttention(nn.Module):
    """Row-wise + Column-wise multi-head self-attention over (B, D, L, L) pair maps."""
    def __init__(self, dim: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.row_attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.col_attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D, L, L)
        B, D, L, _ = x.shape
        # Row attention: attend across j for each i
        xr = x.permute(0, 2, 3, 1).reshape(B * L, L, D)
        xr_n = self.norm1(xr)
        xr = xr + self.row_attn(xr_n, xr_n, xr_n, need_weights=False)[0]
        # Col attention: attend across i for each j
        xc = xr.reshape(B, L, L, D).permute(0, 2, 1, 3).reshape(B * L, L, D)
        xc_n = self.norm2(xc)
        xc = xc + self.col_attn(xc_n, xc_n, xc_n, need_weights=False)[0]
        # FFN
        xc = xc + self.ffn(self.norm3(xc))
        return xc.reshape(B, L, L, D).permute(0, 3, 2, 1).contiguous()


class ResidualBeliefBlock(nn.Module):
    """Compact regularized context-gated residual adapter with strictly zero-initialized output projection.

    Preserves exact belief density/confidence magnitudes (no spatial InstanceNorm2d across sparse
    contact maps) and gates belief injection multiplicatively using base context `z` so the adapter
    can trust Channel B strongly on shallow/orphan targets while refining gently on deep MSAs,
    without creating a `z`-only additive shortcut that bypasses Channel B.
    """
    def __init__(self, in_belief_ch: int, hidden_dim: int, out_dim: int, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Conv2d(in_belief_ch, hidden_dim, kernel_size=1),
            nn.ELU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ELU(inplace=True),
            nn.Dropout2d(dropout),
        )
        self.ctx_gate = nn.Conv2d(out_dim, hidden_dim, kernel_size=1)
        self.zero_out = nn.Conv2d(hidden_dim, out_dim, kernel_size=1, bias=False)
        nn.init.zeros_(self.zero_out.weight)

    def forward(self, ch_b: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(ch_b)
        gate = torch.sigmoid(self.ctx_gate(z))
        return self.zero_out(h * gate)


class GeoOrientNet(nn.Module):
    """2D Distogram + Orientation (37/25/25/13 + SSE) Network with optional Zero-Init Belief Adapter."""
    def __init__(
        self,
        in_ch_a: int = 166,
        dim: int = 96,
        n_blocks: int = 16,
        dropout: float = 0.15,
        use_belief_adapter: bool = False,
        in_ch_b: int = 10,
        adapter_dim: int = 32,
        adapter_dropout: float = 0.25,
    ):
        super().__init__()
        self.dim = dim
        self.use_belief_adapter = use_belief_adapter
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch_a, dim, kernel_size=1),
            nn.InstanceNorm2d(dim, affine=True),
            nn.ELU(inplace=True),
        )
        dilations = [1, 2, 4, 8]
        self.blocks = nn.ModuleList()
        self.axials = nn.ModuleDict()
        for k in range(n_blocks):
            self.blocks.append(DilatedResBlock2D(dim, dilation=dilations[k % 4], dropout=dropout))
            if (k + 1) % 4 == 0:
                self.axials[str(k)] = AxialPairAttention(dim, n_heads=4, dropout=dropout)

        self.inject_layers = [0, 4, 8, 12]
        if use_belief_adapter:
            self.belief_adapters = nn.ModuleDict({
                str(k): ResidualBeliefBlock(in_ch_b, adapter_dim, dim, dropout=adapter_dropout)
                for k in self.inject_layers
            })
        else:
            self.belief_adapters = nn.ModuleDict()

        self.head_norm = nn.Sequential(nn.InstanceNorm2d(dim, affine=True), nn.ELU(inplace=True))
        self.head_dist = nn.Conv2d(dim, DIST_N_BINS + 1, kernel_size=1)   # 37
        self.head_omega = nn.Conv2d(dim, OMEGA_N_BINS + 1, kernel_size=1) # 25
        self.head_theta = nn.Conv2d(dim, THETA_N_BINS + 1, kernel_size=1) # 25
        self.head_phi = nn.Conv2d(dim, PHI_N_BINS + 1, kernel_size=1)     # 13
        self.head_sse = nn.Conv1d(dim, 3, kernel_size=1)                  # C, H, E

    def freeze_base_for_adaptation(self) -> None:
        """Freeze every base parameter so ONLY the lightweight belief adapters train on Adapt-200!"""
        for name, p in self.named_parameters():
            if not name.startswith("belief_adapters."):
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)

    def forward(self, ch_a: torch.Tensor, ch_b: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        z = self.stem(ch_a)
        for k, blk in enumerate(self.blocks):
            if self.use_belief_adapter and ch_b is not None and str(k) in self.belief_adapters:
                z = z + self.belief_adapters[str(k)](ch_b, z)
            z = blk(z)
            if str(k) in self.axials:
                z = self.axials[str(k)](z)
        z = self.head_norm(z)
        z_sym = 0.5 * (z + z.transpose(-1, -2))
        logits_dist = self.head_dist(z_sym)    # (B, 37, L, L)
        logits_omega = self.head_omega(z_sym)  # (B, 25, L, L)
        logits_theta = self.head_theta(z)      # (B, 25, L, L)
        logits_phi = self.head_phi(z)          # (B, 13, L, L)
        # 1D SSE pooled from diagonal + row mean
        z_1d = 0.5 * (z.mean(dim=-1) + z.mean(dim=-2))  # (B, D, L)
        logits_sse = self.head_sse(z_1d)       # (B, 3, L)
        return {
            "logits_dist": logits_dist,
            "logits_omega": logits_omega,
            "logits_theta": logits_theta,
            "logits_phi": logits_phi,
            "logits_sse": logits_sse,
        }

    @torch.no_grad()
    def predict_probs(self, ch_a: torch.Tensor, ch_b: Optional[torch.Tensor] = None) -> Dict[str, np.ndarray]:
        out = self.forward(ch_a, ch_b)
        return {
            "p_dist": F.softmax(out["logits_dist"][0], dim=0).permute(1, 2, 0).cpu().numpy(),
            "p_omega": F.softmax(out["logits_omega"][0], dim=0).permute(1, 2, 0).cpu().numpy(),
            "p_theta": F.softmax(out["logits_theta"][0], dim=0).permute(1, 2, 0).cpu().numpy(),
            "p_phi": F.softmax(out["logits_phi"][0], dim=0).permute(1, 2, 0).cpu().numpy(),
            "p_sse": F.softmax(out["logits_sse"][0], dim=0).permute(1, 0).cpu().numpy(),
        }
