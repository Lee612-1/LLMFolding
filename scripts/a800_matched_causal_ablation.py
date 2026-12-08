#!/usr/bin/env python3
"""U1c-Matched (A800 GPU):
Strictly matched-recipe controlled architecture & input ablation of the 656,452-parameter
Matched-Evidence Transformer.

Every variant (bidir_full, causal_full, bidir_seq_only, bidir_sep_only) and every seed
uses the EXACT SAME locked training recipe from a800_train_matched_evidence.py:
  - Identical 474-train / 41-val family-disjoint split from the locked checkpoint
  - Identical architecture (d_model=128, n_blocks=4, n_heads=4, d_ff=256, dropout=0.1; 656,452 params)
  - Identical optimizer: AdamW(lr=0.002, weight_decay=0.001) + CosineAnnealingLR(T_max=60, eta_min=1e-4)
  - Identical gradient accumulation (4), gradient clipping (2.0), max_pairs_per_step (2048), epochs (60)
  - Identical multi-task loss: CE(theta_24) + NLL(sym_prob_omega_24) + 0.75 * CE(phi_12)
  - Identical view sampling: 50% full / 25% sub / 25% sseq
  - Identical checkpoint selection: evaluated at ep=1, 5, 10, ..., 60 on 0.5 * (val_full + val_sseq)

The ONLY difference between bidir_full and causal_full at a matched seed is the strict
upper-triangular causal attention mask (-1e9 for key j > query i).

Zero locked v6 files are modified; all outputs are written to
results/confirm160/attribution_suite/matched_ablation/.
"""
from __future__ import annotations

import argparse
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
import torch.nn.functional as F

from llmfold.trifold.matched_evidence_transformer import (
    MatchedEvidenceOrientTransformer,
    decode_min_expected_angular_error,
    parse_evidence_packet,
    parsed_packet_to_tensors,
)

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
RES_DIR = ROOT / "results" / "confirm160"
OUT_DIR = RES_DIR / "attribution_suite" / "matched_ablation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MC_DIR = RES_DIR / "matched_comparator"
PACKET_CACHE = MC_DIR / "train_base_matched_packets.pkl"
LOCKED_CKPT = MC_DIR / "matched_evidence_transformer_best.pt"
PANELS_PATH = RES_DIR / "confirm160_blind_panels.json"
GT_PATH = RES_DIR / "confirm160_ground_truth_and_baselines.csv"
PRIOR_PATH = RES_DIR / "frozen_preconfirm_prior.json"

Q4_CENTERS_DEG = np.array([-135.0, -45.0, 45.0, 135.0], dtype=np.float64)
Q4_CENTERS_RAD = np.deg2rad(Q4_CENTERS_DEG)
Q4_DIST_MAT = np.abs(((Q4_CENTERS_DEG[:, None] - Q4_CENTERS_DEG[None, :] + 180.0) % 360.0) - 180.0)
P3_CENTERS_DEG = np.array([37.5, 95.0, 147.5], dtype=np.float64)
P3_DIST_MAT = np.abs(P3_CENTERS_DEG[:, None] - P3_CENTERS_DEG[None, :])


def _cdist(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _cdist_arr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(((a - b + 180.0) % 360.0) - 180.0)


def sep_bin_name(sep: int) -> str:
    return "le18" if sep <= 18 else ("19_30" if sep <= 30 else ("31_50" if sep <= 50 else "gt50"))


def agg_24_to_q4(p24: np.ndarray) -> np.ndarray:
    q = np.array([p24[0:6].sum(), p24[6:12].sum(), p24[12:18].sum(), p24[18:24].sum()], dtype=np.float64)
    return q / max(1e-12, float(q.sum()))


def agg_12_to_p3(p12: np.ndarray) -> np.ndarray:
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


class CausalMatchedEvidenceTransformer(MatchedEvidenceOrientTransformer):
    """Identical 656,452-parameter Matched-Evidence Transformer with a strict causal mask."""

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

        # Strict causal mask: residue i attends only to keys j <= i
        causal_mask = torch.triu(
            torch.full((L, L), -1e9, device=attn_bias.device, dtype=attn_bias.dtype), diagonal=1
        )
        attn_bias = attn_bias + causal_mask.unsqueeze(0)

        for blk in self.blocks:
            x = blk(x, attn_bias)
        return self.final_norm(x)


@torch.no_grad()
def _eval_internal_val(
    model: MatchedEvidenceOrientTransformer,
    cache: Dict[str, dict],
    val_ids: List[str],
    dev: torch.device,
) -> Tuple[float, float, float]:
    model.eval()
    bin_centers = -180.0 + (np.arange(24, dtype=np.float64) + 0.5) * 15.0
    maes_full, maes_sseq, losses = [], [], []
    for tid in val_ids:
        it = cache[tid]
        if len(it["val_i"]) == 0:
            continue
        vi = it["val_i"].to(dev)
        vj = it["val_j"].to(dev)
        gt_th_deg = bin_centers[it["val_th"]]
        for mode, acc in (("full", maes_full), ("sseq", maes_sseq)):
            aa_idx, log_neff, edge_feats = it["views"][mode]
            h = model.encode_residues(aa_idx.to(dev), log_neff.to(dev), edge_feats.to(dev))
            out = model.predict_ordered_pairs(h, vi, vj)
            l_th = F.cross_entropy(out["logits_theta"], torch.from_numpy(it["val_th"]).to(dev))
            losses.append(float(l_th.item()))
            p_th = out["p_theta"].cpu().numpy()
            pred_deg = np.array(
                [decode_min_expected_angular_error(p_th[k], circular=True) for k in range(len(p_th))]
            )
            acc.append(float(np.mean(_cdist_arr(pred_deg, gt_th_deg))))
    return float(np.mean(maes_full)), float(np.mean(maes_sseq)), float(np.mean(losses))


@torch.no_grad()
def eval_model_on_confirm160(
    model: MatchedEvidenceOrientTransformer,
    panels: dict,
    gt_df: pd.DataFrame,
    prior_tbl: dict,
    dev: torch.device,
    input_mode: str = "full",
) -> pd.DataFrame:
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
        pr_om, fine_om, q4c_om = [], [], []
        pr_ph, fine_ph, p3c_ph = [], [], []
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

            fine_th.extend([
                _cdist(decode_min_expected_angular_error(p_th[k], True), gt_t1),
                _cdist(decode_min_expected_angular_error(p_th[n + k], True), gt_t2),
            ])
            fine_om.append(_cdist(decode_min_expected_angular_error(p_om[k], True), gt_om))
            fine_ph.extend([
                abs(decode_min_expected_angular_error(p_ph[k], False) - gt_p1),
                abs(decode_min_expected_angular_error(p_ph[n + k], False) - gt_p2),
            ])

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
            q4m_th.extend([_cdist(m1, gt_t1), _cdist(m2, gt_t2)])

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


def train_and_eval_one(
    variant: str,
    seed: int,
    raw_packets: dict,
    train_ids: List[str],
    val_ids: List[str],
    panels: dict,
    gt_df: pd.DataFrame,
    prior_tbl: dict,
    dev: torch.device,
) -> dict:
    """Exact matched-recipe training (lr=0.002, wd=0.001, grad_accum=4, clip=2.0, loss=1:1:0.75, val every 5 ep)."""
    run_id = f"{variant}_seed{seed}"
    csv_path = OUT_DIR / f"matched_{run_id}_confirm160.csv"
    meta_path = OUT_DIR / f"matched_{run_id}_meta.json"
    ckpt_path = OUT_DIR / f"matched_{run_id}_best.pt"

    if csv_path.exists() and meta_path.exists():
        print(f"[SKIP] {run_id} already complete: {meta_path}", flush=True)
        return json.loads(meta_path.read_text())

    # Exact locked hyperparameters
    epochs = 60
    lr = 2e-3
    weight_decay = 1e-3
    grad_accum = 4
    clip_grad = 2.0
    max_pairs_per_step = 2048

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
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 656452, f"Unexpected param count: {n_params}"

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    rng = np.random.default_rng(seed)
    best_val = 1e9
    best_state = None
    best_ep = 0
    best_vfull = 0.0
    best_vsseq = 0.0
    t0 = time.time()

    print(f"=== [{run_id}] Starting matched-recipe training (n_params={n_params:,}) ===", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        order = list(train_ids)
        rng.shuffle(order)
        opt.zero_grad()
        tr_losses = []

        for step, tid in enumerate(order, 1):
            it = cache[tid]
            n_valid = len(it["tr_i"])
            if n_valid == 0:
                continue
            u = float(rng.random())
            mode = "full" if u < 0.50 else ("sub" if u < 0.75 else "sseq")
            aa_idx, log_neff, edge_feats = it["views"][mode]

            if n_valid > max_pairs_per_step:
                sel = rng.choice(n_valid, size=max_pairs_per_step, replace=False)
                pi = it["tr_i"][sel].to(dev)
                pj = it["tr_j"][sel].to(dev)
                y_th = it["tr_th"][sel].to(dev)
                y_om = it["tr_om"][sel].to(dev)
                y_ph = it["tr_ph"][sel].to(dev)
            else:
                pi = it["tr_i"].to(dev)
                pj = it["tr_j"].to(dev)
                y_th = it["tr_th"].to(dev)
                y_om = it["tr_om"].to(dev)
                y_ph = it["tr_ph"].to(dev)

            h = model.encode_residues(aa_idx.to(dev), log_neff.to(dev), edge_feats.to(dev))
            out = model.predict_ordered_pairs(h, pi, pj)
            l_th = F.cross_entropy(out["logits_theta"], y_th)
            l_om = F.nll_loss(torch.log(out["p_omega"].clamp_min(1e-8)), y_om)
            l_ph = F.cross_entropy(out["logits_phi"], y_ph)
            loss = l_th + l_om + 0.75 * l_ph
            (loss / grad_accum).backward()
            tr_losses.append(float(loss.item()))

            if step % grad_accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                opt.step()
                opt.zero_grad()

        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            v_full, v_sseq, v_ce = _eval_internal_val(model, cache, val_ids, dev)
            v_comb = 0.5 * (v_full + v_sseq)
            tag = ""
            if v_comb < best_val:
                best_val = v_comb
                best_ep = ep
                best_vfull = v_full
                best_vsseq = v_sseq
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                tag = " *BEST*"
            if ep in (1, 15, 30, 45, 60) or tag:
                print(
                    f"  [{run_id}] ep={ep:02d}/{epochs} tr={np.mean(tr_losses):.3f} "
                    f"val(full={v_full:.2f}, sseq={v_sseq:.2f}, comb={v_comb:.2f}) "
                    f"t={time.time()-t0:.1f}s{tag}",
                    flush=True,
                )

    model.load_state_dict(best_state)
    torch.save(
        {
            "state_dict": best_state,
            "variant": variant,
            "seed": seed,
            "best_epoch": best_ep,
            "val_theta_mae_full_deg": best_vfull,
            "val_theta_mae_sseq_deg": best_vsseq,
            "val_theta_mae_comb_deg": best_val,
            "recipe": "exact_locked_a800_train_matched_evidence",
        },
        ckpt_path,
    )

    eval_mode = "seq_only" if variant == "bidir_seq_only" else ("sep_only" if variant == "bidir_sep_only" else "full")
    df = eval_model_on_confirm160(model, panels, gt_df, prior_tbl, dev, input_mode=eval_mode)
    df.to_csv(csv_path, index=False)

    meta = {
        "run_id": run_id,
        "variant": variant,
        "seed": seed,
        "n_params": n_params,
        "recipe": {
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs": epochs,
            "grad_accum": grad_accum,
            "clip_grad": clip_grad,
            "loss_weights": {"theta": 1.0, "omega": 1.0, "phi": 0.75},
            "val_rule": "ep==1 or ep%5==0 or ep==60; 0.5*(val_full+val_sseq)",
            "train_ids_sha256": hashlib.sha256(",".join(train_ids).encode()).hexdigest(),
            "val_ids_sha256": hashlib.sha256(",".join(val_ids).encode()).hexdigest(),
        },
        "best_epoch": best_ep,
        "val_theta_mae_full_deg": round(best_vfull, 4),
        "val_theta_mae_sseq_deg": round(best_vsseq, 4),
        "val_theta_mae_comb_deg": round(best_val, 4),
        "elapsed_sec": round(time.time() - t0, 1),
        "confirm160": {
            "q4_cmean_th_skill": round(float(df["q4_cmean_th_skill"].mean()), 4),
            "q4_mae_th_skill": round(float(df["q4_mae_th_skill"].mean()), 4),
            "fine_th_skill": round(float(df["fine_th_skill"].mean()), 4),
            "q4_cmean_om_skill": round(float(df["q4_cmean_om_skill"].mean()), 4),
            "fine_om_skill": round(float(df["fine_om_skill"].mean()), 4),
            "p3_mean_ph_skill": round(float(df["p3_mean_ph_skill"].mean()), 4),
            "fine_ph_skill": round(float(df["fine_ph_skill"].mean()), 4),
            "q4_acc": round(float(df["q4_acc"].mean()), 4),
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[DONE {run_id}] {json.dumps(meta['confirm160'])}", flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--jobs",
        type=str,
        required=True,
        help="Comma-separated list of variant:seed jobs, e.g. bidir_full:42,causal_full:42",
    )
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(LOCKED_CKPT, map_location="cpu", weights_only=False)
    train_ids = list(ckpt["train_ids"])
    val_ids = list(ckpt["val_ids"])
    assert len(train_ids) == 474 and len(val_ids) == 41

    with open(PACKET_CACHE, "rb") as f:
        raw_packets = pickle.load(f)
    panels = json.loads(PANELS_PATH.read_text())
    gt_df = pd.read_csv(GT_PATH)
    prior_tbl = json.loads(PRIOR_PATH.read_text())["prior_by_sep_bin"]

    for item in args.jobs.split(","):
        variant, seed_str = item.strip().split(":")
        train_and_eval_one(
            variant=variant,
            seed=int(seed_str),
            raw_packets=raw_packets,
            train_ids=train_ids,
            val_ids=val_ids,
            panels=panels,
            gt_df=gt_df,
            prior_tbl=prior_tbl,
            dev=dev,
        )


if __name__ == "__main__":
    main()
