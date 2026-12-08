#!/usr/bin/env python3
"""U1 (A800 GPU):
  1. Strict Q4 decoder alignment of the locked 656K Matched-Evidence Transformer on Confirm-160
     (both Q4 circular-mean and Q4 min-expected-MAE, matching the exact LLM Quadrant-Probabilities decoder).
  2. Identical 4-arm blinded-order orientation counterfactuals on Confirm-32 (matching U2 LLMs byte-for-byte).
  3. Controlled 656K architecture & input ablations trained identically on train_base (seed=42, 60 epochs):
       - causal_full: exact same 656K architecture + top-40 DCA, with strict causal (autoregressive) attention mask!
       - bidir_seq_only: bidirectional, amino-acid sequence only (zero DCA / Neff).
       - bidir_sep_only: bidirectional, separation only (all residues masked to UNK, zero DCA / Neff).
Zero locked v6 files are modified; all outputs go to results/confirm160/attribution_suite/.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from llmfold.trifold.matched_evidence_transformer import (
    MatchedEvidenceOrientTransformer,
    decode_min_expected_angular_error,
    parse_evidence_packet,
    parsed_packet_to_tensors,
    serialize_evidence_packet,
)

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
RES_DIR = ROOT / "results" / "confirm160"
OUT_DIR = RES_DIR / "attribution_suite"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = ROOT / "data" / "stage2_b1"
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
P3_DIST_MAT = np.abs(P3_CENTERS_DEG[:, None] - P3_CENTERS_DEG[None, :])


def _cdist(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def sep_bin_name(sep: int) -> str:
    return "le18" if sep <= 18 else ("19_30" if sep <= 30 else ("31_50" if sep <= 50 else "gt50"))


def agg_24_to_q4(p24: np.ndarray) -> np.ndarray:
    """Exact aggregation of 24 15-deg bins [-180..180] into the 4 LLM quadrants [-180,-90], [-90,0], [0,90], [90,180]."""
    q = np.array([p24[0:6].sum(), p24[6:12].sum(), p24[12:18].sum(), p24[18:24].sum()], dtype=np.float64)
    return q / max(1e-12, float(q.sum()))


def agg_12_to_p3(p12: np.ndarray) -> np.ndarray:
    """Exact mass projection of 12 15-deg polar bins [0..180] into [0,75], [75,115], [115,180]."""
    b0 = float(p12[0:5].sum())
    b1 = float(p12[5:7].sum()) + (2.0 / 3.0) * float(p12[7])
    b2 = (1.0 / 3.0) * float(p12[7]) + float(p12[8:12].sum())
    b = np.array([b0, b1, b2], dtype=np.float64)
    return b / max(1e-12, float(b.sum()))


def decode_q4_cmean(q: np.ndarray, fallback_deg: float) -> Tuple[float, bool]:
    cx = float(np.sum(q * np.cos(Q4_CENTERS_RAD)))
    cy = float(np.sum(q * np.sin(Q4_CENTERS_RAD)))
    if math.hypot(cx, cy) < 1e-8:
        return float(fallback_deg), True
    return float(math.degrees(math.atan2(cy, cx))), False


def decode_q4_mae(q: np.ndarray, fallback_deg: float) -> Tuple[float, bool]:
    cx = float(np.sum(q * np.cos(Q4_CENTERS_RAD)))
    cy = float(np.sum(q * np.sin(Q4_CENTERS_RAD)))
    if math.hypot(cx, cy) < 1e-8:
        return float(fallback_deg), True
    exp_err = Q4_DIST_MAT @ q
    best_idx = int(np.where(exp_err <= float(np.min(exp_err)) + 1e-12)[0][0])
    return float(Q4_CENTERS_DEG[best_idx]), False


def decode_p3_mean(b: np.ndarray) -> float:
    return float(np.sum(b * P3_CENTERS_DEG))


def decode_p3_mae(b: np.ndarray) -> float:
    exp_err = P3_DIST_MAT @ b
    best_idx = int(np.where(exp_err <= float(np.min(exp_err)) + 1e-12)[0][0])
    return float(P3_CENTERS_DEG[best_idx])


class CausalMatchedEvidenceTransformer(MatchedEvidenceOrientTransformer):
    """Exact same 656,452-parameter Matched-Evidence Transformer with a strict causal (autoregressive) attention mask."""

    def encode_residues(self, aa_idx: torch.Tensor, log_neff: torch.Tensor, edge_feats: torch.Tensor) -> torch.Tensor:
        L = aa_idx.shape[0]
        pos = torch.arange(L, device=aa_idx.device, dtype=torch.long)
        x = self.aa_emb(aa_idx) + self.pos_emb(pos) + self.neff_proj(log_neff).unsqueeze(0)
        x = self.in_drop(x)

        rel = torch.clamp(pos[None, :] - pos[:, None], -32, 32) + 32
        rel_bias = self.rel_pos_bias(rel)
        listed_mask = edge_feats[..., 0:1]
        raw_bias = self.edge_bias_mlp(edge_feats) * listed_mask
        attn_bias = (rel_bias + raw_bias).permute(2, 0, 1).contiguous()  # (H, L, L)

        # Strict autoregressive causal mask: position i can only attend to keys j <= i
        causal_mask = torch.triu(torch.full((L, L), -1e9, device=attn_bias.device, dtype=attn_bias.dtype), diagonal=1)
        attn_bias = attn_bias + causal_mask.unsqueeze(0)

        for blk in self.blocks:
            x = blk(x, attn_bias)
        return self.final_norm(x)


def _blind_order_perm(n: int, tid: str) -> List[int]:
    rng = np.random.default_rng(int(hashlib.sha256(f"p1b_disp_order|{tid}".encode()).hexdigest()[:8], 16))
    return [int(k) for k in rng.permutation(n)]


def _sep_bin_strict(sep: int, L: int) -> Tuple[int, int]:
    if sep <= 23:
        return 6, min(23, L - 1)
    if sep <= 47:
        return 24, min(47, L - 1)
    return 48, max(48, L - 1)


def _fixed_ep_score_perm(dca40: List[dict], tid: str) -> List[dict]:
    if not dca40:
        return []
    rng = np.random.default_rng(int(hashlib.sha256(f"c32_fixep|{tid}".encode()).hexdigest()[:8], 16))
    out = [dict(c) for c in dca40]
    bins: Dict[int, List[int]] = {0: [], 1: [], 2: []}
    for idx, c in enumerate(out):
        s = int(c["j"]) - int(c["i"])
        b = 0 if s <= 23 else (1 if s <= 47 else 2)
        bins[b].append(idx)
    for idxs in bins.values():
        if len(idxs) > 1:
            zs = [out[k]["z"] for k in idxs]
            pzs = [zs[int(p)] for p in rng.permutation(len(zs))]
            for k, nz in zip(idxs, pzs):
                out[k]["z"] = nz
    return out


def _rewired_ep_perm_exact_sep(dca40: List[dict], L: int, tid: str) -> List[dict]:
    if not dca40:
        return []
    rng = np.random.default_rng(int(hashlib.sha256(f"c32_rewire|{tid}".encode()).hexdigest()[:8], 16))
    orig_eps = {(int(c["i"]), int(c["j"])) for c in dca40}
    used = set()
    out = []
    for c in dca40:
        sep = int(c["j"]) - int(c["i"])
        exact_cands = [(i, i + sep) for i in range(1, L - sep + 1) if (i, i + sep) not in orig_eps and (i, i + sep) not in used]
        if exact_cands:
            pick = exact_cands[int(rng.integers(0, len(exact_cands)))]
        else:
            lo, hi = _sep_bin_strict(sep, L)
            bin_cands = [(i, i + s) for s in range(lo, hi + 1) for i in range(1, L - s + 1) if (i, i + s) not in orig_eps and (i, i + s) not in used]
            pick = bin_cands[int(rng.integers(0, len(bin_cands)))] if bin_cands else (int(c["i"]), int(c["j"]))
        used.add(pick)
        out.append({"i": pick[0], "j": pick[1], "z": c["z"]})
    return out


def build_counterfactual_packet(item: dict, cond: str) -> str:
    """Build exact byte-identical counterfactual evidence packet with shared blinded display order."""
    tid = item["target_id"]
    L = item["L"]
    orig_dca40 = item["dca_top40"][:40]
    seq = ("X" * L) if cond == "masked_seq" else item["seq"]
    if cond in ("intact", "masked_seq"):
        dca_mod = [dict(c) for c in orig_dca40]
    elif cond == "fixed_ep_score_perm":
        dca_mod = _fixed_ep_score_perm(orig_dca40, tid)
    elif cond == "rewired_ep_perm":
        dca_mod = _rewired_ep_perm_exact_sep(orig_dca40, L, tid)
    else:
        raise ValueError(cond)
    if dca_mod:
        disp = _blind_order_perm(len(dca_mod), tid)
        dca_disp = [dca_mod[k] for k in disp]
    else:
        dca_disp = []
    return serialize_evidence_packet(seq, float(item["neff"]), dca_disp)


@torch.no_grad()
def eval_model_on_confirm160(
    model: MatchedEvidenceOrientTransformer,
    panels: dict,
    gt_df: pd.DataFrame,
    prior_tbl: dict,
    dev: torch.device,
    input_mode: str = "full",
) -> pd.DataFrame:
    """Evaluate a Matched-Evidence Transformer on all 160 Confirm-160 targets across fine-bin, Q4-cmean, and Q4-MAE decoders."""
    model.eval()
    rows = []
    for tid, grp in gt_df[gt_df["gt_d"] < 20.0].groupby("target_id"):
        item = panels[tid]
        parsed = parse_evidence_packet(item["evidence_packet_text"])
        aa_idx, log_neff, edge_feats = parsed_packet_to_tensors(parsed)
        if input_mode == "seq_only":
            log_neff = torch.zeros_like(log_neff)
            edge_feats = torch.zeros_like(edge_feats)
        elif input_mode == "sep_only":
            aa_idx = torch.full_like(aa_idx, 20)
            log_neff = torch.zeros_like(log_neff)
            edge_feats = torch.zeros_like(edge_feats)

        h = model.encode_residues(aa_idx.to(dev), log_neff.to(dev), edge_feats.to(dev))
        req = [(int(r["i"]), int(r["j"])) for _, r in grp.iterrows()]
        ii = [i1 - 1 for i1, j1 in req]
        jj = [j1 - 1 for i1, j1 in req]
        p_i = torch.tensor(ii + jj, dtype=torch.long, device=dev)
        p_j = torch.tensor(jj + ii, dtype=torch.long, device=dev)
        out = model.predict_ordered_pairs(h, p_i, p_j)
        n = len(req)
        p_th = out["p_theta"].cpu().numpy()
        p_om = out["p_omega"].cpu().numpy()
        p_ph = out["p_phi"].cpu().numpy()

        pr_th, fine_th, q4c_th, q4m_th = [], [], [], []
        pr_om, fine_om, q4c_om, q4m_om = [], [], [], []
        pr_ph, fine_ph, p3c_ph, p3m_ph = [], [], [], []
        q4_ll, q4_acc = [], []
        for k, (_, r) in enumerate(grp.iterrows()):
            sep = int(r["j"]) - int(r["i"])
            pbin = prior_tbl[sep_bin_name(sep)]
            gt_t1, gt_t2 = float(r["gt_th_ij"]), float(r["gt_th_ji"])
            gt_om = float(r["gt_om"])
            gt_p1, gt_p2 = float(r["gt_ph_ij"]), float(r["gt_ph_ji"])

            pr_th.extend([_cdist(float(r["prior_th_ij"]), gt_t1), _cdist(float(r["prior_th_ji"]), gt_t2)])
            pr_om.append(_cdist(float(r["prior_om"]), gt_om))
            pr_ph.extend([abs(float(r["prior_ph_ij"]) - gt_p1), abs(float(r["prior_ph_ji"]) - gt_p2)])

            # Fine-bin (24/12) MAE
            fine_th.extend([
                _cdist(decode_min_expected_angular_error(p_th[k], True), gt_t1),
                _cdist(decode_min_expected_angular_error(p_th[n + k], True), gt_t2),
            ])
            fine_om.append(_cdist(decode_min_expected_angular_error(p_om[k], True), gt_om))
            fine_ph.extend([
                abs(decode_min_expected_angular_error(p_ph[k], False) - gt_p1),
                abs(decode_min_expected_angular_error(p_ph[n + k], False) - gt_p2),
            ])

            # Aggregated Q4 (4 quadrants) & P3 (3 polar bins)
            qt1 = agg_24_to_q4(p_th[k])
            qt2 = agg_24_to_q4(p_th[n + k])
            qom = agg_24_to_q4(p_om[k])
            bp1 = agg_12_to_p3(p_ph[k])
            bp2 = agg_12_to_p3(p_ph[n + k])

            c1, _ = decode_q4_cmean(qt1, pbin["theta_ij_deg"])
            c2, _ = decode_q4_cmean(qt2, pbin["theta_ji_deg"])
            co, _ = decode_q4_cmean(qom, pbin["omega_deg"])
            q4c_th.extend([_cdist(c1, gt_t1), _cdist(c2, gt_t2)])
            q4c_om.append(_cdist(co, gt_om))
            p3c_ph.extend([abs(decode_p3_mean(bp1) - gt_p1), abs(decode_p3_mean(bp2) - gt_p2)])

            m1, _ = decode_q4_mae(qt1, pbin["theta_ij_deg"])
            m2, _ = decode_q4_mae(qt2, pbin["theta_ji_deg"])
            mo, _ = decode_q4_mae(qom, pbin["omega_deg"])
            q4m_th.extend([_cdist(m1, gt_t1), _cdist(m2, gt_t2)])
            q4m_om.append(_cdist(mo, gt_om))
            p3m_ph.extend([abs(decode_p3_mae(bp1) - gt_p1), abs(decode_p3_mae(bp2) - gt_p2)])

            for qt, gtv in ((qt1, gt_t1), (qt2, gt_t2)):
                qidx = 0 if gtv < -90.0 else (1 if gtv < 0.0 else (2 if gtv < 90.0 else 3))
                q4_ll.append(-math.log(max(1e-12, float(qt[qidx]))))
                q4_acc.append(1.0 if int(np.argmax(qt)) == qidx else 0.0)

        rows.append({
            "target_id": tid,
            "prior_th_mae": float(np.mean(pr_th)),
            "fine_th_skill": float(np.mean(pr_th) - np.mean(fine_th)),
            "q4_cmean_th_skill": float(np.mean(pr_th) - np.mean(q4c_th)),
            "q4_mae_th_skill": float(np.mean(pr_th) - np.mean(q4m_th)),
            "fine_om_skill": float(np.mean(pr_om) - np.mean(fine_om)),
            "q4_cmean_om_skill": float(np.mean(pr_om) - np.mean(q4c_om)),
            "fine_ph_skill": float(np.mean(pr_ph) - np.mean(fine_ph)),
            "p3_mean_ph_skill": float(np.mean(pr_ph) - np.mean(p3c_ph)),
            "q4_logloss": float(np.mean(q4_ll)),
            "q4_acc": float(np.mean(q4_acc)),
        })
    return pd.DataFrame(rows)


def train_ablation(
    variant: str,
    raw_packets: dict,
    train_ids: List[str],
    val_ids: List[str],
    dev: torch.device,
    epochs: int = 60,
    seed: int = 42,
) -> MatchedEvidenceOrientTransformer:
    """Train a controlled 656K ablation identically to a800_train_matched_evidence.py (seed=42, 60 epochs)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Prepare cached tensors
    cache = {}
    for tid in train_ids + val_ids:
        rec = raw_packets[tid]
        L = rec["L"]
        views = {}
        for mode in ("full", "sub", "sseq"):
            parsed = parse_evidence_packet(rec["packets"][mode])
            aa_idx, log_neff, edge_feats = parsed_packet_to_tensors(parsed)
            if variant == "bidir_seq_only":
                log_neff = torch.zeros_like(log_neff)
                edge_feats = torch.zeros_like(edge_feats)
            elif variant == "bidir_sep_only":
                aa_idx = torch.full_like(aa_idx, 20)
                log_neff = torch.zeros_like(log_neff)
                edge_feats = torch.zeros_like(edge_feats)
            views[mode] = (aa_idx, log_neff, edge_feats)
        ii, jj = np.indices((L, L))
        sep = np.abs(jj - ii)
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

    cls = CausalMatchedEvidenceTransformer if variant == "causal_full" else MatchedEvidenceOrientTransformer
    model = cls(d_model=128, n_blocks=4, n_heads=4, d_ff=256, max_len=512, dropout=0.1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-3 * 0.05)

    best_val = 1e9
    best_state = None
    rng = np.random.default_rng(seed)
    bin_centers = -180.0 + (np.arange(24, dtype=np.float64) + 0.5) * 15.0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        order = list(train_ids)
        rng.shuffle(order)
        opt.zero_grad()
        acc_cnt = 0
        for tid in order:
            it = cache[tid]
            n_tr = len(it["tr_i"])
            if n_tr == 0:
                continue
            r_u = float(rng.random())
            mode = "full" if r_u < 0.5 else ("sub" if r_u < 0.75 else "sseq")
            aa_idx, log_neff, edge_feats = it["views"][mode]
            h = model.encode_residues(aa_idx.to(dev), log_neff.to(dev), edge_feats.to(dev))
            if n_tr > 2048:
                sel = torch.from_numpy(rng.choice(n_tr, size=2048, replace=False)).long()
            else:
                sel = slice(None)
            pi = it["tr_i"][sel].to(dev)
            pj = it["tr_j"][sel].to(dev)
            out = model.predict_ordered_pairs(h, pi, pj)
            l_th = F.cross_entropy(out["logits_theta"], it["tr_th"][sel].to(dev))
            l_om = F.nll_loss(torch.log(out["p_omega"].clamp_min(1e-8)), it["tr_om"][sel].to(dev))
            l_ph = F.cross_entropy(out["logits_phi"], it["tr_ph"][sel].to(dev))
            loss = (l_th + 0.5 * l_om + 0.5 * l_ph) / 8.0
            loss.backward()
            acc_cnt += 1
            if acc_cnt % 8 == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
        if acc_cnt % 8 != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
        sched.step()

        if ep % 10 == 0 or ep == epochs:
            model.eval()
            maes = []
            with torch.no_grad():
                for tid in val_ids:
                    it = cache[tid]
                    if len(it["val_i"]) == 0:
                        continue
                    aa_idx, log_neff, edge_feats = it["views"]["full"]
                    h = model.encode_residues(aa_idx.to(dev), log_neff.to(dev), edge_feats.to(dev))
                    out = model.predict_ordered_pairs(h, it["val_i"].to(dev), it["val_j"].to(dev))
                    p_th = out["p_theta"].cpu().numpy()
                    preds = np.array([decode_min_expected_angular_error(p_th[k], True) for k in range(len(p_th))])
                    gt_deg = bin_centers[it["val_th"]]
                    maes.append(float(np.mean(np.abs(((preds - gt_deg + 180.0) % 360.0) - 180.0))))
            vmae = float(np.mean(maes))
            if vmae < best_val:
                best_val = vmae
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [{variant}] ep={ep:2d}/{epochs} val_mae={vmae:.3f} (best={best_val:.3f}) elapsed={time.time()-t0:.1f}s", flush=True)

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "variant": variant, "best_val_mae": best_val}, OUT_DIR / f"ablation_{variant}.pt")
    return model


@torch.no_grad()
def eval_counterfactuals_confirm32(
    model: MatchedEvidenceOrientTransformer,
    panels: dict,
    gt_df: pd.DataFrame,
    prior_tbl: dict,
    c32_tids: List[str],
    dev: torch.device,
) -> pd.DataFrame:
    """Evaluate locked 656K Transformer on exact 4-arm blinded-order Confirm-32 counterfactuals (fine + Q4)."""
    model.eval()
    conds = ["intact", "masked_seq", "fixed_ep_score_perm", "rewired_ep_perm"]
    gt32 = gt_df[(gt_df["target_id"].isin(set(c32_tids))) & (gt_df["gt_d"] < 20.0)].copy()
    rows = []
    for cond in conds:
        for tid in c32_tids:
            item = panels[tid]
            pkt = build_counterfactual_packet(item, cond)
            parsed = parse_evidence_packet(pkt)
            aa_idx, log_neff, edge_feats = parsed_packet_to_tensors(parsed)
            h = model.encode_residues(aa_idx.to(dev), log_neff.to(dev), edge_feats.to(dev))
            grp = gt32[gt32["target_id"] == tid]
            req = [(int(r["i"]), int(r["j"])) for _, r in grp.iterrows()]
            ii = [i1 - 1 for i1, j1 in req]
            jj = [j1 - 1 for i1, j1 in req]
            p_i = torch.tensor(ii + jj, dtype=torch.long, device=dev)
            p_j = torch.tensor(jj + ii, dtype=torch.long, device=dev)
            out = model.predict_ordered_pairs(h, p_i, p_j)
            n = len(req)
            p_th = out["p_theta"].cpu().numpy()
            p_om = out["p_omega"].cpu().numpy()
            p_ph = out["p_phi"].cpu().numpy()

            pr_th, fine_th, q4c_th, q4m_th = [], [], [], []
            fine_om, q4c_om, fine_ph, p3c_ph = [], [], [], []
            for k, (_, r) in enumerate(grp.iterrows()):
                sep = int(r["j"]) - int(r["i"])
                pbin = prior_tbl[sep_bin_name(sep)]
                gt_t1, gt_t2 = float(r["gt_th_ij"]), float(r["gt_th_ji"])
                gt_om = float(r["gt_om"])
                gt_p1, gt_p2 = float(r["gt_ph_ij"]), float(r["gt_ph_ji"])
                pr_th.extend([_cdist(float(r["prior_th_ij"]), gt_t1), _cdist(float(r["prior_th_ji"]), gt_t2)])
                fine_th.extend([
                    _cdist(decode_min_expected_angular_error(p_th[k], True), gt_t1),
                    _cdist(decode_min_expected_angular_error(p_th[n + k], True), gt_t2),
                ])
                fine_om.append(_cdist(decode_min_expected_angular_error(p_om[k], True), gt_om))
                fine_ph.extend([
                    abs(decode_min_expected_angular_error(p_ph[k], False) - gt_p1),
                    abs(decode_min_expected_angular_error(p_ph[n + k], False) - gt_p2),
                ])
                qt1, qt2, qom = agg_24_to_q4(p_th[k]), agg_24_to_q4(p_th[n + k]), agg_24_to_q4(p_om[k])
                bp1, bp2 = agg_12_to_p3(p_ph[k]), agg_12_to_p3(p_ph[n + k])
                c1, _ = decode_q4_cmean(qt1, pbin["theta_ij_deg"])
                c2, _ = decode_q4_cmean(qt2, pbin["theta_ji_deg"])
                co, _ = decode_q4_cmean(qom, pbin["omega_deg"])
                m1, _ = decode_q4_mae(qt1, pbin["theta_ij_deg"])
                m2, _ = decode_q4_mae(qt2, pbin["theta_ji_deg"])
                q4c_th.extend([_cdist(c1, gt_t1), _cdist(c2, gt_t2)])
                q4m_th.extend([_cdist(m1, gt_t1), _cdist(m2, gt_t2)])
                q4c_om.append(_cdist(co, gt_om))
                p3c_ph.extend([abs(decode_p3_mean(bp1) - gt_p1), abs(decode_p3_mean(bp2) - gt_p2)])
            rows.append({
                "cond": cond, "target_id": tid, "packet_sha256": parsed.packet_sha256,
                "prior_th_mae": float(np.mean(pr_th)),
                "fine_th_mae": float(np.mean(fine_th)),
                "q4_cmean_th_mae": float(np.mean(q4c_th)),
                "q4_mae_th_mae": float(np.mean(q4m_th)),
                "fine_th_skill": float(np.mean(pr_th) - np.mean(fine_th)),
                "q4_cmean_th_skill": float(np.mean(pr_th) - np.mean(q4c_th)),
                "q4_mae_th_skill": float(np.mean(pr_th) - np.mean(q4m_th)),
                "fine_om_mae": float(np.mean(fine_om)),
                "q4_cmean_om_mae": float(np.mean(q4c_om)),
                "fine_ph_mae": float(np.mean(fine_ph)),
                "p3_mean_ph_mae": float(np.mean(p3c_ph)),
            })
    return pd.DataFrame(rows)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panels = json.loads(PANELS_PATH.read_text())
    gt_df = pd.read_csv(GT_PATH)
    prior_tbl = json.loads(PRIOR_PATH.read_text())["prior_by_sep_bin"]
    c32_tids = pd.read_csv(C32_PATH)["target_id"].tolist()

    # 1. Load untouched locked 656K Matched-Evidence Transformer
    ckpt = torch.load(LOCKED_CKPT, map_location=dev, weights_only=False)
    locked_model = MatchedEvidenceOrientTransformer(d_model=128, n_blocks=4, n_heads=4, d_ff=256, max_len=512, dropout=0.1).to(dev)
    locked_model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt["model_state_dict"])
    print(f"=== U1a: Locked 656K Matched-Evidence Q4 Decoder Alignment on Confirm-160 ({dev}) ===", flush=True)
    df_locked = eval_model_on_confirm160(locked_model, panels, gt_df, prior_tbl, dev, input_mode="full")
    df_locked.to_csv(OUT_DIR / "u1a_locked_comparator_q4_confirm160.csv", index=False)
    print(f"  Locked Bidir Full: fine={df_locked['fine_th_skill'].mean():+.3f} | Q4-cmean={df_locked['q4_cmean_th_skill'].mean():+.3f} | Q4-MAE={df_locked['q4_mae_th_skill'].mean():+.3f} | Q4-LL={df_locked['q4_logloss'].mean():.4f} | Q4-acc={100*df_locked['q4_acc'].mean():.2f}%", flush=True)

    # 2. U1b: Locked 656K Transformer on Confirm-32 4-arm orientation counterfactuals
    print("\n=== U1b: Locked 656K Transformer on Confirm-32 4-Arm Counterfactuals ===", flush=True)
    df_cf = eval_counterfactuals_confirm32(locked_model, panels, gt_df, prior_tbl, c32_tids, dev)
    df_cf.to_csv(OUT_DIR / "u1b_comparator_counterfactuals_confirm32.csv", index=False)
    for cond, grp in df_cf.groupby("cond"):
        print(f"  {cond:22s} | fine_MAE={grp['fine_th_mae'].mean():.3f} (skill={grp['fine_th_skill'].mean():+.3f}) | Q4c_MAE={grp['q4_cmean_th_mae'].mean():.3f} (skill={grp['q4_cmean_th_skill'].mean():+.3f})", flush=True)

    # 3. U1c: Controlled Architecture (Causal vs Bidirectional) & Input Ablations on exact same train_base split!
    print("\n=== U1c: Controlled 656K Architecture (Causal vs Bidirectional) & Input Ablations ===", flush=True)
    with open(PACKET_CACHE, "rb") as f:
        raw_packets = pickle.load(f)
    mdf = pd.read_csv(DATA_DIR / "prepared_features_manifest.csv")
    tr_df = mdf[(mdf["split"] == "train_base") & (mdf["target_id"].isin(raw_packets.keys()))].copy().reset_index(drop=True)
    fams = sorted(tr_df["fam_group"].unique().tolist())
    rng = np.random.default_rng(42)
    rng.shuffle(fams)
    val_fams = set(fams[: max(20, int(0.08 * len(fams)))])
    val_ids = sorted(tr_df[tr_df["fam_group"].isin(val_fams)]["target_id"].tolist())
    train_ids = sorted(tr_df[~tr_df["fam_group"].isin(val_fams)]["target_id"].tolist())
    print(f"  Split verified: {len(train_ids)} train / {len(val_ids)} val", flush=True)

    summary = {"locked_bidir_full": {
        "fine_th_skill": float(df_locked["fine_th_skill"].mean()),
        "q4_cmean_th_skill": float(df_locked["q4_cmean_th_skill"].mean()),
        "q4_mae_th_skill": float(df_locked["q4_mae_th_skill"].mean()),
        "fine_om_skill": float(df_locked["fine_om_skill"].mean()),
        "fine_ph_skill": float(df_locked["fine_ph_skill"].mean()),
        "q4_logloss": float(df_locked["q4_logloss"].mean()),
        "q4_acc": float(df_locked["q4_acc"].mean()),
    }}
    for variant, imode in (("causal_full", "full"), ("bidir_seq_only", "seq_only"), ("bidir_sep_only", "sep_only")):
        m = train_ablation(variant, raw_packets, train_ids, val_ids, dev, epochs=60, seed=42)
        df_v = eval_model_on_confirm160(m, panels, gt_df, prior_tbl, dev, input_mode=imode)
        df_v.to_csv(OUT_DIR / f"u1c_ablation_{variant}_confirm160.csv", index=False)
        summary[variant] = {
            "fine_th_skill": float(df_v["fine_th_skill"].mean()),
            "q4_cmean_th_skill": float(df_v["q4_cmean_th_skill"].mean()),
            "q4_mae_th_skill": float(df_v["q4_mae_th_skill"].mean()),
            "fine_om_skill": float(df_v["fine_om_skill"].mean()),
            "fine_ph_skill": float(df_v["fine_ph_skill"].mean()),
            "q4_logloss": float(df_v["q4_logloss"].mean()),
            "q4_acc": float(df_v["q4_acc"].mean()),
        }
        print(f"  >>> {variant:16s} Confirm-160: fine={df_v['fine_th_skill'].mean():+.3f} | Q4c={df_v['q4_cmean_th_skill'].mean():+.3f} | Q4m={df_v['q4_mae_th_skill'].mean():+.3f} | om={df_v['fine_om_skill'].mean():+.3f} | ph={df_v['fine_ph_skill'].mean():+.3f}", flush=True)

    (OUT_DIR / "u1_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n[U1 DONE] Saved all U1 CSVs and u1_summary.json!", flush=True)


if __name__ == "__main__":
    main()
