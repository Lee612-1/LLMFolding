#!/usr/bin/env python3
"""Stage 2.1: Pretrain Universal `GeoOrientNet-Base` (~6.5M params) on A800-80GB with bf16 AMP.

Uses Channel A ONLY + clean MSA subsampling augmentation (50% full, 25% subsampled-32, 25% single-seq)
strictly recomputed from retained rows. Produces ONE frozen identical base checkpoint shared by
Decoder-NoLLM, Decoder-GPT-6.2, and Decoder-Shuffled-GPT (Codex Review #8 Point 2!).
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from llmfold.trifold.frame_gas_dense import DIST_N_BINS, OMEGA_N_BINS, PHI_N_BINS, THETA_N_BINS
from llmfold.trifold.geo_orient_net import GeoOrientNet

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
DATA_DIR = ROOT / "data" / "stage2_b1"
FEAT_DIR = DATA_DIR / "features"
CKPT_DIR = ROOT / "results" / "stage2_b1" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def compute_multitask_loss(out: Dict[str, torch.Tensor], lbl: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact trRosetta/AF2 multi-task geometry cross-entropy loss (ignoring diagonal i==j)."""
    L = out["logits_dist"].shape[-1]
    eye = torch.eye(L, dtype=torch.bool, device=out["logits_dist"].device).unsqueeze(0)

    def _masked_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        t = target.clone()
        t[eye] = -100
        return F.cross_entropy(logits, t, ignore_index=-100)

    l_d = _masked_ce(out["logits_dist"], lbl["dist_idx"])
    l_o = _masked_ce(out["logits_omega"], lbl["omega_idx"])
    l_t = _masked_ce(out["logits_theta"], lbl["theta_idx"])
    l_p = _masked_ce(out["logits_phi"], lbl["phi_idx"])
    l_s = F.cross_entropy(out["logits_sse"], lbl["sse_idx"])
    total = 1.5 * l_d + 0.8 * l_o + 0.8 * l_t + 0.6 * l_p + 0.5 * l_s
    return total, {
        "total": float(total.item()),
        "dist": float(l_d.item()),
        "omega": float(l_o.item()),
        "theta": float(l_t.item()),
        "phi": float(l_p.item()),
        "sse": float(l_s.item()),
    }


def _preload_samples(tids: List[str]) -> Dict[str, dict]:
    cache: Dict[str, dict] = {}
    for tid in tids:
        with np.load(FEAT_DIR / f"{tid}.npz") as d:
            item = {
                "full": d["ch_a_full"],
                "dist_idx": d["dist_idx"].astype(np.int64),
                "omega_idx": d["omega_idx"].astype(np.int64),
                "theta_idx": d["theta_idx"].astype(np.int64),
                "phi_idx": d["phi_idx"].astype(np.int64),
                "sse_idx": d["sse_idx"].astype(np.int64),
            }
            if "ch_a_sub" in d:
                item["sub"] = d["ch_a_sub"]
            if "ch_a_sseq" in d:
                item["sseq"] = d["ch_a_sseq"]
            cache[tid] = item
    return cache


def _get_sample(cache: Dict[str, dict], tid: str, aug_mode: str = "full") -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    item = cache[tid]
    ch_a = item.get(aug_mode, item["full"]).astype(np.float32)
    lbl = {
        "dist_idx": torch.from_numpy(item["dist_idx"]).unsqueeze(0),
        "omega_idx": torch.from_numpy(item["omega_idx"]).unsqueeze(0),
        "theta_idx": torch.from_numpy(item["theta_idx"]).unsqueeze(0),
        "phi_idx": torch.from_numpy(item["phi_idx"]).unsqueeze(0),
        "sse_idx": torch.from_numpy(item["sse_idx"]).unsqueeze(0),
    }
    return torch.from_numpy(ch_a).unsqueeze(0), lbl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--dim", type=int, default=96)
    parser.add_argument("--n-blocks", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mdf = pd.read_csv(DATA_DIR / "prepared_features_manifest.csv")
    tr_df = mdf[mdf["split"] == "train_base"].copy().reset_index(drop=True)
    # Family-grouped internal 92/8 split inside train_base ONLY for early-stopping base checkpoint!
    fams = sorted(tr_df["fam_group"].unique().tolist())
    rng = np.random.default_rng(args.seed)
    rng.shuffle(fams)
    val_fams = set(fams[: max(20, int(0.08 * len(fams)))])
    val_ids = tr_df[tr_df["fam_group"].isin(val_fams)]["target_id"].tolist()
    train_ids = tr_df[~tr_df["fam_group"].isin(val_fams)]["target_id"].tolist()

    model = GeoOrientNet(dim=args.dim, n_blocks=args.n_blocks, dropout=0.15, use_belief_adapter=False).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== Stage 2.1 GeoOrientNet-Base Pretraining on {dev} ===", flush=True)
    print(f"  Params: {n_params/1e6:.2f}M | Train: {len(train_ids)} | Internal Val (family-disjoint): {len(val_ids)} | Epochs: {args.epochs}", flush=True)
    t_load = time.time()
    cache = _preload_samples(train_ids + val_ids)
    print(f"  Preloaded {len(cache)} targets into host RAM in {time.time()-t_load:.1f}s", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    use_amp = (dev.type == "cuda")

    best_val = 1e9
    best_path = CKPT_DIR / "geo_orient_base_best.pt"

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        order = list(train_ids)
        rng.shuffle(order)
        opt.zero_grad()
        tr_losses = []

        for step, tid in enumerate(order, 1):
            # Clean MSA subsampling augmentation: 50% full, 25% sub-32, 25% single-seq!
            u = float(rng.random())
            mode = "full" if u < 0.50 else ("sub" if u < 0.75 else "sseq")
            ch_a, lbl = _get_sample(cache, tid, aug_mode=mode)
            ch_a = ch_a.to(dev, non_blocking=True)
            lbl = {k: v.to(dev, non_blocking=True) for k, v in lbl.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(ch_a)
                loss, ld = compute_multitask_loss(out, lbl)
                loss_scaled = loss / args.grad_accum
            loss_scaled.backward()
            tr_losses.append(ld["total"])

            if step % args.grad_accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad()

        sched.step()

        # Evaluate internal val on BOTH full MSA and single-seq so checkpoint excels in BOTH regimes!
        model.eval()
        v_full, v_ss = [], []
        with torch.no_grad():
            for tid in val_ids:
                for mode, acc in (("full", v_full), ("sseq", v_ss)):
                    ch_a, lbl = _get_sample(cache, tid, aug_mode=mode)
                    ch_a = ch_a.to(dev, non_blocking=True)
                    lbl = {k: v.to(dev, non_blocking=True) for k, v in lbl.items()}
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        out = model(ch_a)
                        _, ld = compute_multitask_loss(out, lbl)
                    acc.append(ld["total"])
        vf = float(np.mean(v_full))
        vs = float(np.mean(v_ss))
        v_comb = 0.5 * (vf + vs)
        tag = ""
        if v_comb < best_val:
            best_val = v_comb
            torch.save({
                "state_dict": model.state_dict(),
                "config": {"dim": args.dim, "n_blocks": args.n_blocks},
                "epoch": ep,
                "val_full": vf,
                "val_sseq": vs,
                "val_comb": v_comb,
            }, best_path)
            tag = " *BEST*"
        print(
            f"Ep {ep:02d}/{args.epochs} | tr={np.mean(tr_losses):.3f} | val_full={vf:.3f} val_sseq={vs:.3f} comb={v_comb:.3f} "
            f"| lr={sched.get_last_lr()[0]:.5f} t={time.time()-t0:.1f}s{tag}",
            flush=True,
        )

    print(f"\nSaved FROZEN base checkpoint -> {best_path} (best comb val loss = {best_val:.4f})", flush=True)


if __name__ == "__main__":
    main()
