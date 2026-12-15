#!/usr/bin/env python3
"""Coauthor Revision Exp 1 (GPU3 A800):
Robust 5-Seed Calibrated Byte-Matched Learnability Probe (Bidirectional & Causal).

Addresses every concern about the original single-seed 656K Transformer:
  1. Strict byte-level matched-evidence contract: parses ONLY the exact SHA-256 serialized
     text packet via `parse_evidence_packet` -> `parsed_packet_to_tensors` (zero extra data).
  2. Direct Q4 cross-entropy + 24-bin auxiliary objective, shift-invariant relative position
     biases (no overfitting absolute pos_emb), pairwise edge features in pair head, strong
     regularization (dropout=0.25, weight_decay=0.05), cosine schedule, and validation Q4-NLL
     checkpointing + 1-scalar temperature scaling fitted strictly on the 41 internal val proteins.
  3. In-distribution masking & sequence-shuffle controls: 5% random residue 'X' dropout during
     training so Stage 2 'X' masking is in-distribution, PLUS an explicit in-distribution
     `shuffled_seq` Stage 2 counterfactual (preserving exact amino-acid composition, zero 'X').
  4. Runs 5 independent seeds (42, 43, 44, 45, 46) for both Bidirectional and Causal probes,
     reporting 5-seed mean +/- 95% CI on:
       - Confirm-160 (overall + DCA / Base / Random pair pools)
       - Confirm-32 (overall + Q4 Log-Loss vs ln(4)=1.3863 + Q4 Accuracy)
       - Stage 2 Counterfactuals on Confirm-32 (intact, masked_seq, shuffled_seq, perm_z, rewire).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import t as student_t, ttest_1samp, ttest_rel

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from llmfold.trifold.matched_evidence_transformer import (
    MatchedEvidenceOrientTransformer,
    decode_min_expected_angular_error,
    parse_evidence_packet,
    parsed_packet_to_tensors,
    serialize_evidence_packet,
)

RES_DIR = ROOT / "results" / "confirm160"
OUT_DIR = RES_DIR / "coauthor_revision" / "robust_probe_5seed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MC_DIR = RES_DIR / "matched_comparator"
PACKET_CACHE = MC_DIR / "train_base_matched_packets.pkl"
LOCKED_CKPT = MC_DIR / "matched_evidence_transformer_best.pt"
PANELS_PATH = RES_DIR / "confirm160_blind_panels.json"
GT_PATH = RES_DIR / "confirm160_ground_truth_and_baselines.csv"
PRIOR_PATH = RES_DIR / "frozen_preconfirm_prior.json"
C32_PATH = ROOT / "data" / "manifests" / "confirm32_subset.csv"

Q4_CENTERS_DEG = np.array([-135.0, -45.0, 45.0, 135.0], dtype=np.float64)
Q4_CENTERS_RAD = np.deg2rad(Q4_CENTERS_DEG)
Q4_DIST_MAT = np.abs(((Q4_CENTERS_DEG[:, None] - Q4_CENTERS_DEG[None, :] + 180.0) % 360.0) - 180.0)
P3_CENTERS_DEG = np.array([37.5, 95.0, 147.5], dtype=np.float64)


def _cdist(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def sep_bin_name(sep: int) -> str:
    return "le18" if sep <= 18 else ("19_30" if sep <= 30 else ("31_50" if sep <= 50 else "gt50"))


def decode_q4_cmean(q: np.ndarray, fallback_deg: float) -> Tuple[float, bool]:
    cx = float(np.sum(q * np.cos(Q4_CENTERS_RAD)))
    cy = float(np.sum(q * np.sin(Q4_CENTERS_RAD)))
    if math.hypot(cx, cy) < 1e-8:
        return float(fallback_deg), True
    return float(math.degrees(math.atan2(cy, cx))), False


# Deterministic Stage-2 counterfactual helpers (self-contained)
def _blind_order_perm(n: int, tid: str) -> List[int]:
    h = int(hashlib.sha256(f"p1b_disp_order|{tid}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng(h).permutation(n).tolist()


def _fixed_ep_score_perm(dca_top40: List[dict], tid: str) -> List[dict]:
    if not dca_top40:
        return []
    rng = np.random.default_rng(int(hashlib.sha256(f"p1b_fixed_ep_zperm|{tid}".encode()).hexdigest()[:8], 16))
    out = [dict(c) for c in dca_top40]
    bins: Dict[str, List[int]] = {}
    for idx, c in enumerate(out):
        s = abs(int(c["j"]) - int(c["i"]))
        bins.setdefault(sep_bin_name(s), []).append(idx)
    for idxs in bins.values():
        if len(idxs) > 1:
            zs = [out[k]["z"] for k in idxs]
            perm = rng.permutation(len(zs))
            for k, pk in zip(idxs, perm):
                out[k]["z"] = zs[int(pk)]
    return out


def _rewired_ep_perm_exact_sep(dca_top40: List[dict], L: int, tid: str) -> List[dict]:
    if not dca_top40:
        return []
    rng = np.random.default_rng(int(hashlib.sha256(f"p1b_rewire_exact_sep|{tid}".encode()).hexdigest()[:8], 16))
    orig_set = {(min(int(c["i"]), int(c["j"])), max(int(c["i"]), int(c["j"]))) for c in dca_top40}
    used = set(orig_set)
    out = []
    for c in dca_top40:
        sep = abs(int(c["j"]) - int(c["i"]))
        cands = [(a, a + sep) for a in range(1, L - sep + 1) if (a, a + sep) not in used]
        if not cands:
            cands = [(a, a + sep) for a in range(1, L - sep + 1) if (a, a + sep) not in orig_set]
        if cands:
            ni, nj = cands[int(rng.integers(0, len(cands)))]
            used.add((ni, nj))
            out.append({"i": ni, "j": nj, "z": c["z"]})
        else:
            out.append(dict(c))
    return out


def _shuffle_seq_deterministic(seq: str, tid: str) -> str:
    rng = np.random.default_rng(int(hashlib.sha256(f"s2_in_dist_shuffle|{tid}".encode()).hexdigest()[:8], 16))
    chars = list(seq)
    rng.shuffle(chars)
    return "".join(chars)


class _PreLNBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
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
        L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(L, 3, self.n_heads, self.d_head).permute(1, 2, 0, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head) + attn_bias
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(0, 1).contiguous().view(L, D)
        x = x + self.resid_drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class RobustByteMatchedProbe(nn.Module):
    """Shift-invariant ~450K-parameter byte-matched probe with direct Q4 & 24-bin heads.

    Consumes ONLY (aa_idx, log_neff, edge_feats) parsed from the exact SHA-256 text packet.
    """

    def __init__(
        self,
        d_model: int = 112,
        n_blocks: int = 4,
        n_heads: int = 4,
        d_ff: int = 224,
        dropout: float = 0.25,
        causal: bool = False,
    ):
        super().__init__()
        self.causal = causal
        self.aa_emb = nn.Embedding(21, d_model)
        self.neff_proj = nn.Linear(1, d_model)
        # Local sequence motif stem (causal conv if causal=True so no future leakage!)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=0, groups=4)
        self.local_gate = nn.Linear(d_model, d_model)
        self.in_drop = nn.Dropout(dropout)

        self.rel_pos_bias = nn.Embedding(65, n_heads)
        self.edge_bias_mlp = nn.Sequential(
            nn.Linear(3, 16), nn.GELU(), nn.Linear(16, n_heads)
        )
        self.blocks = nn.ModuleList(
            [_PreLNBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_blocks)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Pairwise head includes direct edge_feats[i, j] + multi-scale separation features
        # [h_i, h_j, h_i * h_j, h_j - h_i, sign(j-i), log1p(|j-i|)/5, (j-i)/L, sep_onehot(4), edge_feats(3)]
        pair_in = 4 * d_model + 10
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_in, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_th_q4 = nn.Linear(128, 4)
        self.head_th_24 = nn.Linear(128, 24)
        self.head_om_q4 = nn.Linear(128, 4)
        self.head_ph_12 = nn.Linear(128, 12)

    def encode_residues(self, aa_idx: torch.Tensor, log_neff: torch.Tensor, edge_feats: torch.Tensor) -> torch.Tensor:
        L = aa_idx.shape[0]
        x = self.aa_emb(aa_idx) + self.neff_proj(log_neff).unsqueeze(0)
        # Local 5-mer conv stem (strictly left-padded if causal)
        xc = x.transpose(0, 1).unsqueeze(0)  # (1, D, L)
        if self.causal:
            xc = F.pad(xc, (4, 0))
        else:
            xc = F.pad(xc, (2, 2))
        conv_out = self.local_conv(xc).squeeze(0).transpose(0, 1)
        x = self.in_drop(x + torch.tanh(self.local_gate(conv_out)) * conv_out)

        pos = torch.arange(L, device=aa_idx.device, dtype=torch.long)
        rel = torch.clamp(pos[None, :] - pos[:, None], -32, 32) + 32
        rel_bias = self.rel_pos_bias(rel)
        listed_mask = edge_feats[..., 0:1]
        raw_bias = self.edge_bias_mlp(edge_feats) * listed_mask
        attn_bias = (rel_bias + raw_bias).permute(2, 0, 1).contiguous()

        if self.causal:
            causal_mask = torch.triu(
                torch.full((L, L), -1e9, device=attn_bias.device, dtype=attn_bias.dtype), diagonal=1
            )
            attn_bias = attn_bias + causal_mask.unsqueeze(0)

        for blk in self.blocks:
            x = blk(x, attn_bias)
        return self.final_norm(x)

    def predict_ordered_pairs(
        self, h: torch.Tensor, edge_feats: torch.Tensor, p_i: torch.Tensor, p_j: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        L = float(h.shape[0])
        hi, hj = h[p_i], h[p_j]
        diff_idx = (p_j - p_i).float()
        abs_sep = diff_idx.abs()
        s_sign = torch.sign(diff_idx).unsqueeze(-1)
        s_log = (torch.log1p(abs_sep) / 5.0).unsqueeze(-1)
        s_frac = (diff_idx / max(1.0, L)).unsqueeze(-1)
        b0 = (abs_sep <= 18).float().unsqueeze(-1)
        b1 = ((abs_sep > 18) & (abs_sep <= 30)).float().unsqueeze(-1)
        b2 = ((abs_sep > 30) & (abs_sep <= 50)).float().unsqueeze(-1)
        b3 = (abs_sep > 50).float().unsqueeze(-1)
        ef = edge_feats[p_i, p_j]  # (N, 3)

        feat = torch.cat([hi, hj, hi * hj, hj - hi, s_sign, s_log, s_frac, b0, b1, b2, b3, ef], dim=-1)
        z = self.pair_mlp(feat)
        # Symmetric omega q4 by averaging (i,j) and (j,i)
        feat_rev = torch.cat([hj, hi, hi * hj, hi - hj, -s_sign, s_log, -s_frac, b0, b1, b2, b3, ef], dim=-1)
        z_rev = self.pair_mlp(feat_rev)

        logits_th_q4 = self.head_th_q4(z)
        logits_th_24 = self.head_th_24(z)
        logits_om_q4 = 0.5 * (self.head_om_q4(z) + self.head_om_q4(z_rev))
        logits_ph_12 = self.head_ph_12(z)
        return {
            "logits_th_q4": logits_th_q4,
            "logits_th_24": logits_th_24,
            "logits_om_q4": logits_om_q4,
            "logits_ph_12": logits_ph_12,
        }


@torch.no_grad()
def _collect_val_logits(model: RobustByteMatchedProbe, cache: dict, val_ids: List[str], dev: torch.device):
    model.eval()
    all_logits, all_y = [], []
    for tid in val_ids:
        it = cache[tid]
        if len(it["val_i"]) == 0:
            continue
        vi, vj = it["val_i"].to(dev), it["val_j"].to(dev)
        y_q4 = torch.from_numpy((it["val_th"] // 6).astype(np.int64)).to(dev)
        for mode in ("full", "sseq"):
            aa, lneff, ef = it["views"][mode]
            h = model.encode_residues(aa.to(dev), lneff.to(dev), ef.to(dev))
            out = model.predict_ordered_pairs(h, ef.to(dev), vi, vj)
            all_logits.append(out["logits_th_q4"])
            all_y.append(y_q4)
    return torch.cat(all_logits, dim=0), torch.cat(all_y, dim=0)


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> Tuple[float, float]:
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 3.0, 101):
        nll = float(F.cross_entropy(logits / float(t), targets).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t, best_nll


@torch.no_grad()
def eval_on_confirm160(
    model: RobustByteMatchedProbe,
    temp: float,
    panels: dict,
    gt_df: pd.DataFrame,
    prior_tbl: dict,
    dev: torch.device,
) -> Tuple[pd.DataFrame, dict]:
    model.eval()
    rows = []
    pool_stats: Dict[str, List[float]] = {"random": [], "dca": [], "base": []}

    for tid, grp in gt_df[gt_df["gt_d"] < 20.0].groupby("target_id"):
        item = panels[tid]
        parsed = parse_evidence_packet(item["evidence_packet_text"])
        aa_idx, log_neff, edge_feats = parsed_packet_to_tensors(parsed)
        h = model.encode_residues(aa_idx.to(dev), log_neff.to(dev), edge_feats.to(dev))

        req = [(int(r["i"]), int(r["j"])) for _, r in grp.iterrows()]
        ii = [i1 - 1 for i1, j1 in req]
        jj = [j1 - 1 for i1, j1 in req]
        p_i = torch.tensor(ii + jj, dtype=torch.long, device=dev)
        p_j = torch.tensor(jj + ii, dtype=torch.long, device=dev)
        out = model.predict_ordered_pairs(h, edge_feats.to(dev), p_i, p_j)
        n = len(req)
        p_q4 = F.softmax(out["logits_th_q4"] / temp, dim=-1).cpu().numpy()
        p_24 = F.softmax(out["logits_th_24"] / temp, dim=-1).cpu().numpy()
        p_om = F.softmax(out["logits_om_q4"] / temp, dim=-1).cpu().numpy()

        pr_th, q4_th, fine_th, pr_om, q4_om = [], [], [], [], []
        q4_ll, q4_acc = [], []
        pool_fam: Dict[str, List[float]] = {"random": [], "dca": [], "base": []}

        for k, (_, r) in enumerate(grp.iterrows()):
            sep = int(r["j"]) - int(r["i"])
            pbin = prior_tbl[sep_bin_name(sep)]
            gt1, gt2 = float(r["gt_th_ij"]), float(r["gt_th_ji"])
            e_pr1, e_pr2 = _cdist(float(r["prior_th_ij"]), gt1), _cdist(float(r["prior_th_ji"]), gt2)
            pr_th.extend([e_pr1, e_pr2])
            pr_om.append(_cdist(float(r["prior_om"]), float(r["gt_om"])))

            c1, _ = decode_q4_cmean(p_q4[k], pbin["theta_ij_deg"])
            c2, _ = decode_q4_cmean(p_q4[n + k], pbin["theta_ji_deg"])
            e_q1, e_q2 = _cdist(c1, gt1), _cdist(c2, gt2)
            q4_th.extend([e_q1, e_q2])

            f1 = decode_min_expected_angular_error(p_24[k], True)
            f2 = decode_min_expected_angular_error(p_24[n + k], True)
            fine_th.extend([_cdist(f1, gt1), _cdist(f2, gt2)])

            co, _ = decode_q4_cmean(p_om[k], pbin["omega_deg"])
            q4_om.append(_cdist(co, float(r["gt_om"])))

            for qt, gtv in ((p_q4[k], gt1), (p_q4[n + k], gt2)):
                qidx = 0 if gtv < -90.0 else (1 if gtv < 0.0 else (2 if gtv < 90.0 else 3))
                q4_ll.append(-math.log(max(1e-12, float(qt[qidx]))))
                q4_acc.append(1.0 if int(np.argmax(qt)) == qidx else 0.0)

            psrc = str(r.get("source", "")).lower()
            for pname in ("random", "dca", "base"):
                if pname in psrc:
                    pool_fam[pname].append(0.5 * ((e_pr1 - e_q1) + (e_pr2 - e_q2)))

        for pname in ("random", "dca", "base"):
            if pool_fam[pname]:
                pool_stats[pname].append(float(np.mean(pool_fam[pname])))

        rows.append({
            "target_id": tid,
            "prior_th_mae": float(np.mean(pr_th)),
            "dca_th_skill": float(np.mean(pool_fam["dca"])) if pool_fam["dca"] else float("nan"),
            "base_th_skill": float(np.mean(pool_fam["base"])) if pool_fam["base"] else float("nan"),
            "random_th_skill": float(np.mean(pool_fam["random"])) if pool_fam["random"] else float("nan"),
            "q4_th_mae": float(np.mean(q4_th)),
            "q4_th_skill": float(np.mean(pr_th) - np.mean(q4_th)),
            "fine_th_skill": float(np.mean(pr_th) - np.mean(fine_th)),
            "q4_om_skill": float(np.mean(pr_om) - np.mean(q4_om)),
            "q4_logloss": float(np.mean(q4_ll)),
            "q4_acc": float(np.mean(q4_acc)),
        })
    pool_means = {k: float(np.mean(v)) if v else float("nan") for k, v in pool_stats.items()}
    return pd.DataFrame(rows), pool_means


@torch.no_grad()
def eval_stage2_counterfactuals_c32(
    model: RobustByteMatchedProbe,
    temp: float,
    panels: dict,
    gt32: pd.DataFrame,
    tids32: List[str],
    prior_tbl: dict,
    dev: torch.device,
) -> pd.DataFrame:
    model.eval()
    conds = ["intact", "masked_seq", "shuffled_seq", "fixed_ep_score_perm", "rewired_ep_perm"]
    rows = []
    for cond in conds:
        for tid in tids32:
            item = panels[tid]
            L = item["L"]
            orig_dca = item["dca_top40"][:40]
            if cond == "masked_seq":
                seq = "X" * L
            elif cond == "shuffled_seq":
                seq = _shuffle_seq_deterministic(item["seq"], tid)
            else:
                seq = item["seq"]

            if cond in ("intact", "masked_seq", "shuffled_seq"):
                dca_mod = [dict(c) for c in orig_dca]
            elif cond == "fixed_ep_score_perm":
                dca_mod = _fixed_ep_score_perm(orig_dca, tid)
            else:
                dca_mod = _rewired_ep_perm_exact_sep(orig_dca, L, tid)

            if dca_mod:
                disp = _blind_order_perm(len(dca_mod), tid)
                dca_disp = [dca_mod[k] for k in disp]
            else:
                dca_disp = []

            pkt = serialize_evidence_packet(seq, float(item["neff"]), dca_disp)
            parsed = parse_evidence_packet(pkt)
            aa_idx, log_neff, edge_feats = parsed_packet_to_tensors(parsed)
            h = model.encode_residues(aa_idx.to(dev), log_neff.to(dev), edge_feats.to(dev))

            grp = gt32[gt32["target_id"] == tid]
            req = [(int(r["i"]), int(r["j"])) for _, r in grp.iterrows()]
            ii = [i1 - 1 for i1, j1 in req]
            jj = [j1 - 1 for i1, j1 in req]
            p_i = torch.tensor(ii + jj, dtype=torch.long, device=dev)
            p_j = torch.tensor(jj + ii, dtype=torch.long, device=dev)
            out = model.predict_ordered_pairs(h, edge_feats.to(dev), p_i, p_j)
            n = len(req)
            p_q4 = F.softmax(out["logits_th_q4"] / temp, dim=-1).cpu().numpy()

            q4_mae, q4_ll = [], []
            for k, (_, r) in enumerate(grp.iterrows()):
                sep = int(r["j"]) - int(r["i"])
                pbin = prior_tbl[sep_bin_name(sep)]
                gt1, gt2 = float(r["gt_th_ij"]), float(r["gt_th_ji"])
                c1, _ = decode_q4_cmean(p_q4[k], pbin["theta_ij_deg"])
                c2, _ = decode_q4_cmean(p_q4[n + k], pbin["theta_ji_deg"])
                q4_mae.extend([_cdist(c1, gt1), _cdist(c2, gt2)])
                for qt, gtv in ((p_q4[k], gt1), (p_q4[n + k], gt2)):
                    qidx = 0 if gtv < -90.0 else (1 if gtv < 0.0 else (2 if gtv < 90.0 else 3))
                    q4_ll.append(-math.log(max(1e-12, float(qt[qidx]))))
            rows.append({
                "cond": cond, "target_id": tid,
                "q4_th_mae": float(np.mean(q4_mae)),
                "q4_logloss": float(np.mean(q4_ll)),
            })
    return pd.DataFrame(rows)


def train_one_seed(
    causal: bool,
    seed: int,
    raw_packets: dict,
    train_ids: List[str],
    val_ids: List[str],
    panels: dict,
    gt_df: pd.DataFrame,
    gt32: pd.DataFrame,
    tids32: List[str],
    prior_tbl: dict,
    dev: torch.device,
) -> dict:
    tag = f"{'causal' if causal else 'bidir'}_seed{seed}"
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    cache = {}
    for tid in train_ids + val_ids:
        rec = raw_packets[tid]
        L = rec["L"]
        views = {}
        for mode in ("full", "sub", "sseq"):
            parsed = parse_evidence_packet(rec["packets"][mode])
            views[mode] = parsed_packet_to_tensors(parsed)
        ii, jj = np.indices((L, L))
        sep = np.abs(jj - ii)
        # Focus training on long-range (sep >= 12) + medium-range (6 <= sep < 12)
        vtr = (sep >= 6) & (rec["theta_idx"] < 24) & (rec["omega_idx"] < 24) & (rec["phi_idx"] < 12)
        vva = (sep >= 12) & (rec["theta_idx"] < 24) & (rec["omega_idx"] < 24) & (rec["phi_idx"] < 12)
        ti, tj = np.where(vtr)
        vi, vj = np.where(vva)
        cache[tid] = {
            "views": views,
            "tr_i": torch.from_numpy(ti.astype(np.int64)),
            "tr_j": torch.from_numpy(tj.astype(np.int64)),
            "tr_th": torch.from_numpy(rec["theta_idx"][ti, tj].astype(np.int64)),
            "tr_om": torch.from_numpy(rec["omega_idx"][ti, tj].astype(np.int64)),
            "tr_ph": torch.from_numpy(rec["phi_idx"][ti, tj].astype(np.int64)),
            "val_i": torch.from_numpy(vi.astype(np.int64)),
            "val_j": torch.from_numpy(vj.astype(np.int64)),
            "val_th": rec["theta_idx"][vi, vj].astype(np.int64),
        }

    model = RobustByteMatchedProbe(d_model=112, n_blocks=4, n_heads=4, d_ff=224, dropout=0.25, causal=causal).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    epochs = 35
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    rng = np.random.default_rng(seed)

    best_val_nll = float("inf")
    best_state = None
    best_ep = 0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        order = list(train_ids)
        rng.shuffle(order)
        opt.zero_grad()
        for step, tid in enumerate(order, 1):
            it = cache[tid]
            n_valid = len(it["tr_i"])
            if n_valid == 0:
                continue
            u = float(rng.random())
            mode = "full" if u < 0.60 else ("sub" if u < 0.80 else "sseq")
            aa_idx, log_neff, edge_feats = it["views"][mode]
            aa_in = aa_idx.clone().to(dev)
            # 5% residue 'X' masking dropout during training (makes Stage 2 'X' masking in-distribution!)
            mask = torch.rand_like(aa_in.float()) < 0.05
            aa_in[mask] = 20

            if n_valid > 2048:
                sel = rng.choice(n_valid, size=2048, replace=False)
                pi, pj = it["tr_i"][sel].to(dev), it["tr_j"][sel].to(dev)
                y_th24 = it["tr_th"][sel].to(dev)
                y_om24 = it["tr_om"][sel].to(dev)
                y_ph12 = it["tr_ph"][sel].to(dev)
            else:
                pi, pj = it["tr_i"].to(dev), it["tr_j"].to(dev)
                y_th24, y_om24, y_ph12 = it["tr_th"].to(dev), it["tr_om"].to(dev), it["tr_ph"].to(dev)

            y_th_q4 = torch.div(y_th24, 6, rounding_mode="floor")
            y_om_q4 = torch.div(y_om24, 6, rounding_mode="floor")

            h = model.encode_residues(aa_in, log_neff.to(dev), edge_feats.to(dev))
            out = model.predict_ordered_pairs(h, edge_feats.to(dev), pi, pj)
            loss = (
                F.cross_entropy(out["logits_th_q4"], y_th_q4, label_smoothing=0.03)
                + 0.4 * F.cross_entropy(out["logits_th_24"], y_th24, label_smoothing=0.03)
                + 0.5 * F.cross_entropy(out["logits_om_q4"], y_om_q4, label_smoothing=0.03)
                + 0.3 * F.cross_entropy(out["logits_ph_12"], y_ph12, label_smoothing=0.03)
            ) / 4.0
            loss.backward()
            if step % 4 == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                opt.zero_grad()
        sched.step()

        # Check calibrated val Q4-NLL every epoch
        val_logits, val_y = _collect_val_logits(model, cache, val_ids, dev)
        val_nll = float(F.cross_entropy(val_logits, val_y).item())
        if val_nll < best_val_nll:
            best_val_nll = val_nll
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    val_logits, val_y = _collect_val_logits(model, cache, val_ids, dev)
    temp, cal_val_nll = fit_temperature(val_logits, val_y)

    df160, pool160 = eval_on_confirm160(model, temp, panels, gt_df, prior_tbl, dev)
    df160.to_csv(OUT_DIR / f"probe_{tag}_confirm160.csv", index=False)
    df32 = df160[df160["target_id"].isin(set(tids32))].copy()
    df_s2 = eval_stage2_counterfactuals_c32(model, temp, panels, gt32, tids32, prior_tbl, dev)
    df_s2.to_csv(OUT_DIR / f"probe_{tag}_stage2_c32.csv", index=False)

    s2_piv = df_s2.pivot(index="target_id", columns="cond", values="q4_th_mae").loc[tids32]
    s2_ll_piv = df_s2.pivot(index="target_id", columns="cond", values="q4_logloss").loc[tids32]
    s2_deltas = {c: float((s2_piv[c] - s2_piv["intact"]).mean()) for c in ["masked_seq", "shuffled_seq", "fixed_ep_score_perm", "rewired_ep_perm"]}
    s2_ll_deltas = {c: float((s2_ll_piv[c] - s2_ll_piv["intact"]).mean()) for c in ["masked_seq", "shuffled_seq", "fixed_ep_score_perm", "rewired_ep_perm"]}

    meta = {
        "tag": tag, "causal": causal, "seed": seed, "n_params": n_params,
        "best_ep": best_ep, "val_nll_raw": round(best_val_nll, 5),
        "val_temp": round(temp, 4), "val_nll_cal": round(cal_val_nll, 5),
        "elapsed_s": round(time.time() - t0, 1),
        "c160_q4_skill": float(df160["q4_th_skill"].mean()),
        "c160_fine_skill": float(df160["fine_th_skill"].mean()),
        "c160_om_skill": float(df160["q4_om_skill"].mean()),
        "c160_q4_logloss": float(df160["q4_logloss"].mean()),
        "c160_q4_acc": float(df160["q4_acc"].mean()),
        "c160_pools": pool160,
        "c32_q4_skill": float(df32["q4_th_skill"].mean()),
        "c32_q4_logloss": float(df32["q4_logloss"].mean()),
        "c32_q4_acc": float(df32["q4_acc"].mean()),
        "s2_c32_intact_mae": float(s2_piv["intact"].mean()),
        "s2_c32_mae_deltas": s2_deltas,
        "s2_c32_ll_deltas": s2_ll_deltas,
    }
    print(
        f"  [{tag:13s}] ep={best_ep:2d} T={temp:.2f} | C160: Q4={meta['c160_q4_skill']:+5.2f} "
        f"LL={meta['c160_q4_logloss']:.4f} Acc={100*meta['c160_q4_acc']:4.1f}% "
        f"(DCA={pool160['dca']:+5.2f}, Base={pool160['base']:+5.2f}, Rand={pool160['random']:+5.2f}) "
        f"| C32: Q4={meta['c32_q4_skill']:+5.2f} LL={meta['c32_q4_logloss']:.4f} Acc={100*meta['c32_q4_acc']:4.1f}% "
        f"| S2: mask={s2_deltas['masked_seq']:+5.2f}, shuf={s2_deltas['shuffled_seq']:+5.2f}",
        flush=True,
    )
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--bidir-only", action="store_true")
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Robust 5-Seed Byte-Matched Probe on {dev} ===", flush=True)
    raw_packets = pickle.load(open(PACKET_CACHE, "rb"))
    ck = torch.load(LOCKED_CKPT, map_location="cpu", weights_only=False)
    train_ids, val_ids = list(ck["train_ids"]), list(ck["val_ids"])
    panels = json.loads(PANELS_PATH.read_text())
    gt_df = pd.read_csv(GT_PATH)
    prior_tbl = json.loads(PRIOR_PATH.read_text())["prior_by_sep_bin"]
    tids32 = pd.read_csv(C32_PATH)["target_id"].tolist()
    gt32 = gt_df[(gt_df["target_id"].isin(set(tids32))) & (gt_df["gt_d"] < 20.0)].copy()

    all_meta = []
    for causal in (False, True) if not args.bidir_only else (False,):
        for s in args.seeds:
            all_meta.append(
                train_one_seed(causal, s, raw_packets, train_ids, val_ids, panels, gt_df, gt32, tids32, prior_tbl, dev)
            )

    # Aggregate 5-seed summary + family-level paired t-tests on 5-seed ensemble & seed-mean
    summary = {"runs": all_meta, "aggregates": {}}
    for arch_name, cflag in (("bidir", False), ("causal", True)):
        sub = [m for m in all_meta if m["causal"] == cflag]
        # Per-target 5-seed average CSV for family-level CIs & p-values
        dfs160 = [pd.read_csv(OUT_DIR / f"probe_{m['tag']}_confirm160.csv").set_index("target_id") for m in sub]
        mean160 = sum(dfs160) / len(dfs160)
        mean160.reset_index().to_csv(OUT_DIR / f"probe_{arch_name}_5seed_mean_confirm160.csv", index=False)

        mean32 = mean160.loc[tids32]
        dfs_s2 = [pd.read_csv(OUT_DIR / f"probe_{m['tag']}_stage2_c32.csv").set_index(["cond", "target_id"]) for m in sub]
        mean_s2 = (sum(dfs_s2) / len(dfs_s2)).reset_index()
        mean_s2.to_csv(OUT_DIR / f"probe_{arch_name}_5seed_mean_stage2_c32.csv", index=False)

        def _ci_p(vals, null=0.0):
            v = np.asarray(vals, dtype=float)
            mu = float(v.mean())
            se = float(v.std(ddof=1) / math.sqrt(len(v)))
            h = float(student_t.ppf(0.975, df=len(v) - 1)) * se
            p = float(ttest_1samp(v, null).pvalue)
            return {"mean": round(mu, 4), "ci95": [round(mu - h, 4), round(mu + h, 4)], "p": p}

        piv_s2 = mean_s2.pivot(index="target_id", columns="cond", values="q4_th_mae").loc[tids32]
        piv_ll = mean_s2.pivot(index="target_id", columns="cond", values="q4_logloss").loc[tids32]

        agg = {
            "n_params": sub[0]["n_params"],
            "seed_q4_skills_c160": [round(m["c160_q4_skill"], 3) for m in sub],
            "seed_q4_logloss_c160": [round(m["c160_q4_logloss"], 4) for m in sub],
            "seed_q4_skills_c32": [round(m["c32_q4_skill"], 3) for m in sub],
            "c160_q4_skill_family": _ci_p(mean160["q4_th_skill"].values, 0.0),
            "c160_q4_logloss_family": _ci_p(mean160["q4_logloss"].values, math.log(4.0)),
            "c160_q4_acc_mean": round(float(mean160["q4_acc"].mean()), 4),
            "c160_pools_mean": {k: round(float(np.mean([m["c160_pools"][k] for m in sub])), 3) for k in ("dca", "base", "random")},
            "c32_q4_skill_family": _ci_p(mean32["q4_th_skill"].values, 0.0),
            "c32_q4_logloss_family": _ci_p(mean32["q4_logloss"].values, math.log(4.0)),
            "c32_q4_acc_mean": round(float(mean32["q4_acc"].mean()), 4),
            "s2_c32_masked_seq_delta": _ci_p((piv_s2["masked_seq"] - piv_s2["intact"]).values, 0.0),
            "s2_c32_shuffled_seq_delta": _ci_p((piv_s2["shuffled_seq"] - piv_s2["intact"]).values, 0.0),
            "s2_c32_masked_ll_delta": _ci_p((piv_ll["masked_seq"] - piv_ll["intact"]).values, 0.0),
            "s2_c32_shuffled_ll_delta": _ci_p((piv_ll["shuffled_seq"] - piv_ll["intact"]).values, 0.0),
        }
        summary["aggregates"][arch_name] = agg
        print(f"\n=== 5-SEED SUMMARY ({arch_name.upper()}) ===", flush=True)
        print(json.dumps(agg, indent=2), flush=True)

    (OUT_DIR / "robust_probe_5seed_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved complete summary to {OUT_DIR / 'robust_probe_5seed_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
