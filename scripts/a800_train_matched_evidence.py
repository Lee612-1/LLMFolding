#!/usr/bin/env python3
"""Stage S2a: Build train_base matched-evidence text packets and train the Codex #13 Comparator on A800.

Strict Codex Review #13 compliance:
  - Uses ONLY `train_base` targets (family-disjoint 92/8 internal val split, seed=42).
  - Recomputes exact unclipped top-40 DCA & Neff from `msas/{tid}_full.a3m` (full, sub-32, sseq)
    using zero (<2), mfDCA (2<=Neff<20), plmDCA (Neff>=20), then serializes EVERY sample into
    the EXACT GPT evidence-packet text string (`serialize_evidence_packet`) and parses ONLY
    from that serialized text string (`parse_evidence_packet`).
  - Trains the exact 4-block residue Transformer (width=128, 4 heads, FFN=256) with symmetric
    per-head attention bias on `(listed_edge_indicator, displayed_z, displayed_rank)` and
    symmetrized omega probabilities + fixed min-expected-angular-error bin-center decoder.
  - Audits byte-for-byte packet SHA-256 & round-trip parity on ALL 24 Dev families and saves
    frozen checkpoint + full SHA-256 metadata!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from llmfold.trifold.dca_physics import (
    AA_TO_IDX as DCA_AA_TO_IDX,
    compute_mfdca,
    compute_plmdca,
    compute_sequence_weights,
)
from llmfold.trifold.matched_evidence_transformer import (
    MatchedEvidenceOrientTransformer,
    audit_roundtrip_packet,
    decode_min_expected_angular_error,
    parse_evidence_packet,
    parsed_packet_to_tensors,
    serialize_evidence_packet,
)

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
DATA_DIR = ROOT / "data" / "stage2_b1"
FEAT_DIR = DATA_DIR / "features"
MSA_DIR = DATA_DIR / "msas"
OUT_DIR = ROOT / "results" / "confirm160" / "matched_comparator"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PACKET_CACHE = OUT_DIR / "train_base_matched_packets.pkl"


def _load_a3m(msa_path: Path, max_seqs: int = 4096) -> Tuple[Optional[np.ndarray], str]:
    seqs: List[str] = []
    cur: List[str] = []
    with open(msa_path, errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                    cur = []
            else:
                cur.append(line)
    if cur:
        seqs.append("".join(cur))
    if not seqs:
        return None, ""
    q_clean = "".join(ch for ch in seqs[0] if not ch.islower() and ch != "-").upper()
    L = len(q_clean)
    rows = []
    seen = set()
    for s in seqs:
        aligned = "".join(ch for ch in s if not ch.islower()).upper()
        if len(aligned) != L or aligned in seen:
            continue
        seen.add(aligned)
        arr = np.fromiter((DCA_AA_TO_IDX.get(ch, 20) for ch in aligned), dtype=np.int16, count=L)
        rows.append(arr)
        if len(rows) >= max_seqs:
            break
    if not rows:
        return None, ""
    return np.stack(rows, axis=0), q_clean


def _map_seq_to_qseq_cols(seq: str, qseq: str) -> Optional[np.ndarray]:
    pos = qseq.find(seq)
    if pos != -1:
        return np.arange(pos, pos + len(seq), dtype=np.int64)
    from Bio.Align import PairwiseAligner
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 3.0
    aligner.mismatch_score = -4.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5
    aln = aligner.align(qseq, seq)[0]
    q_blocks, b_blocks = aln.aligned
    keep_cols = []
    keep_b = []
    for (qs, qe), (bs, be) in zip(q_blocks, b_blocks):
        for k in range(qe - qs):
            if qseq[qs + k] == seq[bs + k]:
                keep_cols.append(qs + k)
                keep_b.append(bs + k)
    if len(keep_cols) != len(seq):
        return None
    return np.array(keep_cols, dtype=np.int64)


def _compute_top40_packet(msa: np.ndarray, seq: str) -> Tuple[str, float, str]:
    L = len(seq)
    weights, neff = compute_sequence_weights(msa)
    neff = float(neff)
    if neff < 2.0:
        dca_top40: List[dict] = []
        method = "zero"
    else:
        if neff < 20.0:
            apc = compute_mfdca(msa, weights=weights)
            method = "mfDCA"
        else:
            apc = compute_plmdca(msa, weights=weights)
            method = "plmDCA"
        iu, ju = np.triu_indices(L, k=6)
        vals = apc[iu, ju]
        mu, sd = float(np.mean(vals)), float(np.std(vals))
        z_mat = (apc - mu) / sd if sd > 1e-10 else np.zeros((L, L), dtype=np.float64)
        order = np.argsort(-vals)
        dca_top40 = []
        for k in order[:40]:
            i, j = int(iu[k]), int(ju[k])
            dca_top40.append({"i": i + 1, "j": j + 1, "z": round(float(z_mat[i, j]), 2)})
    pkt = serialize_evidence_packet(seq, neff, dca_top40)
    audit_roundtrip_packet(seq, neff, dca_top40)
    return pkt, round(neff, 2), method


def _worker_build_train_packet(tid: str) -> Tuple[str, Optional[dict]]:
    npz_path = FEAT_DIR / f"{tid}.npz"
    msa_path = MSA_DIR / f"{tid}_full.a3m"
    if not npz_path.exists() or not msa_path.exists():
        return tid, None
    with np.load(npz_path) as d:
        seq = str(d["seq"])
        L = int(d["L"])
        omega_idx = d["omega_idx"].astype(np.int16)
        theta_idx = d["theta_idx"].astype(np.int16)
        phi_idx = d["phi_idx"].astype(np.int16)
        dist_idx = d["dist_idx"].astype(np.int16)

    msa_raw, qseq = _load_a3m(msa_path, max_seqs=4096)
    if msa_raw is None:
        return tid, None
    cols = _map_seq_to_qseq_cols(seq, qseq)
    if cols is None:
        return tid, None
    msa_full = msa_raw[:, cols].copy()

    pkt_full, neff_full, meth_full = _compute_top40_packet(msa_full, seq)
    pkt_sseq = serialize_evidence_packet(seq, 1.0, [])
    audit_roundtrip_packet(seq, 1.0, [])

    if msa_full.shape[0] > 40:
        seed = int(hashlib.sha256(f"matched_sub32|{tid}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        sub_rows = np.concatenate([[0], rng.choice(np.arange(1, msa_full.shape[0]), size=31, replace=False)])
        pkt_sub, neff_sub, meth_sub = _compute_top40_packet(msa_full[sub_rows], seq)
    else:
        pkt_sub, neff_sub, meth_sub = pkt_full, neff_full, meth_full

    return tid, {
        "target_id": tid,
        "L": L,
        "seq": seq,
        "packets": {"full": pkt_full, "sub": pkt_sub, "sseq": pkt_sseq},
        "neff_full": neff_full,
        "neff_sub": neff_sub,
        "method_full": meth_full,
        "method_sub": meth_sub,
        "dist_idx": dist_idx,
        "omega_idx": omega_idx,
        "theta_idx": theta_idx,
        "phi_idx": phi_idx,
    }


def _build_or_load_train_packets(train_base_ids: List[str], max_workers: int = 1) -> Dict[str, dict]:
    if PACKET_CACHE.exists():
        with open(PACKET_CACHE, "rb") as f:
            data = pickle.load(f)
        if set(train_base_ids).issubset(set(data.keys())):
            print(f"[S2a] Loaded cached train_base serialized packets ({len(data)} targets)", flush=True)
            return data

    use_cuda_dca = (os.environ.get("LLMFOLD_DCA_CUDA") == "1" and torch.cuda.is_available())
    print(f"[S2a] Building exact train_base serialized evidence packets for {len(train_base_ids)} targets (cuda_dca={use_cuda_dca}, workers={max_workers})...", flush=True)
    t0 = time.time()
    out: Dict[str, dict] = {}
    if use_cuda_dca or max_workers <= 1:
        for done, tid in enumerate(train_base_ids, 1):
            _, rec = _worker_build_train_packet(tid)
            if rec is not None:
                out[tid] = rec
            if done % 25 == 0 or done == len(train_base_ids):
                print(f"  built {done}/{len(train_base_ids)} (ok={len(out)}) in {time.time()-t0:.1f}s", flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
            futs = {ex.submit(_worker_build_train_packet, tid): tid for tid in train_base_ids}
            done = 0
            for fut in as_completed(futs):
                tid, rec = fut.result()
                if rec is not None:
                    out[tid] = rec
                done += 1
                if done % 50 == 0 or done == len(train_base_ids):
                    print(f"  built {done}/{len(train_base_ids)} (ok={len(out)}) in {time.time()-t0:.1f}s", flush=True)
    with open(PACKET_CACHE, "wb") as f:
        pickle.dump(out, f)
    print(f"[S2a] Saved {len(out)} train_base packets -> {PACKET_CACHE}", flush=True)
    return out


def _prepare_parsed_cache(raw_packets: Dict[str, dict], tids: List[str]) -> Dict[str, dict]:
    """Parse ONLY from serialized text packets and precompute native <20A pair indices."""
    cache = {}
    for tid in tids:
        rec = raw_packets[tid]
        L = rec["L"]
        views = {}
        for mode in ("full", "sub", "sseq"):
            parsed = parse_evidence_packet(rec["packets"][mode])
            aa_idx, log_neff, edge_feats = parsed_packet_to_tensors(parsed)
            views[mode] = (aa_idx, log_neff, edge_feats, parsed.packet_sha256)

        # Native <20 A valid pairs: omega_idx < 24 and theta_idx < 24 and phi_idx < 12
        ii, jj = np.indices((L, L))
        sep = np.abs(jj - ii)
        valid_tr = (sep >= 6) & (rec["theta_idx"] < 24) & (rec["omega_idx"] < 24) & (rec["phi_idx"] < 12)
        valid_val = (sep >= 12) & (rec["theta_idx"] < 24) & (rec["omega_idx"] < 24) & (rec["phi_idx"] < 12)

        ti, tj = np.where(valid_tr)
        vi, vj = np.where(valid_val)
        cache[tid] = {
            "L": L,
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
    return cache


def _circ_err_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(((a - b + 180.0) % 360.0) - 180.0)


@torch.no_grad()
def _eval_internal_val(model: MatchedEvidenceOrientTransformer, cache: Dict[str, dict], val_ids: List[str], dev: torch.device) -> Tuple[float, float, float]:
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
            aa_idx, log_neff, edge_feats, _ = it["views"][mode]
            h = model.encode_residues(aa_idx.to(dev), log_neff.to(dev), edge_feats.to(dev))
            out = model.predict_ordered_pairs(h, vi, vj)
            l_th = F.cross_entropy(out["logits_theta"], torch.from_numpy(it["val_th"]).to(dev))
            losses.append(float(l_th.item()))
            p_th = out["p_theta"].cpu().numpy()
            pred_deg = np.array([decode_min_expected_angular_error(p_th[k], circular=True) for k in range(len(p_th))])
            acc.append(float(np.mean(_circ_err_deg(pred_deg, gt_th_deg))))
    return float(np.mean(maes_full)), float(np.mean(maes_sseq)), float(np.mean(losses))


def _audit_dev24(model: MatchedEvidenceOrientTransformer, dev: torch.device) -> Optional[dict]:
    panels_path = ROOT / "results" / "pathc_t1" / "t11_blind_panels_24.json"
    joined_path = ROOT / "results" / "dev_pilot" / "p1_full_dca_joined_1152.csv"
    if not panels_path.exists() or not joined_path.exists():
        print("[S2a] Dev-24 audit files not found on A800; skipping local Dev-24 summary.", flush=True)
        return None
    panels = json.loads(panels_path.read_text())
    jdf = pd.read_csv(joined_path)
    jmap = {(r["target_id"], int(r["i"]), int(r["j"])): r for _, r in jdf.iterrows()}

    # Build exact same 12-pair Dev-24 blind subset as run_dev_p3_representations.py
    fam_th_mae, fam_om_mae, fam_ph_mae = [], [], []
    fam_base_th_mae = []
    packet_digests = {}
    for tid, item in sorted(panels.items()):
        panel_48 = item["panel_48"]
        chosen = []
        for src in ("base", "dca", "random"):
            sub = [p for p in panel_48 if p["source"] == src]
            sub.sort(key=lambda p: hashlib.sha256(f"p3_12_{tid}_{p['i']}_{p['j']}".encode()).hexdigest())
            chosen.extend(sub[:4])
        chosen.sort(key=lambda p: hashlib.sha256(f"p3_ord_{tid}_{p['i']}_{p['j']}".encode()).hexdigest())
        req_pairs = [(int(p["i"]), int(p["j"])) for p in chosen]

        # Build reference GPT evidence block identically to run_dev_p3_representations.py:_build_evidence_block
        L = item["L"]
        seq = item["seq"]
        idx_seq = " ".join(f"{k+1}{seq[k]}" for k in range(L))
        dca_lines = ", ".join(f"({c['i']},{c['j']}:z={c['z']})" for c in item["dca_top60"][:40])
        ref_gpt_block = (
            f"Target protein length L = {L}.\nIndexed sequence (1..{L}):\n{idx_seq}\n"
            f"MSA / Coevolution Evidence (anonymous sequence-only search):\n"
            f"- Effective MSA depth Neff = {item['neff']}\n"
            f"- Top-40 long-range DCA couplings (1-indexed i,j and APC Z-score): "
            f"{dca_lines if dca_lines else 'NONE (shallow MSA)'}\n"
        )
        audit = audit_roundtrip_packet(seq, item["neff"], item["dca_top60"][:40], reference_packet_text=ref_gpt_block)
        packet_digests[tid] = audit["packet_sha256"]

        preds, psha = model.predict_from_packet(ref_gpt_block, req_pairs, device=dev)
        assert psha == audit["packet_sha256"]

        e_th, e_om, e_ph, e_bth = [], [], [], []
        for i1, j1 in req_pairs:
            r = jmap[(tid, i1, j1)]
            if float(r["gt_d"]) >= 20.0:
                continue
            pr = preds[(i1, j1)]
            e_th.append(float(_circ_err_deg(pr["theta_ij_deg"], float(r["gt_th_ij"]))))
            e_th.append(float(_circ_err_deg(pr["theta_ji_deg"], float(r["gt_th_ji"]))))
            e_om.append(float(_circ_err_deg(pr["omega_deg"], float(r["gt_om"]))))
            e_ph.append(abs(pr["phi_ij_deg"] - float(r["gt_ph_ij"])))
            e_ph.append(abs(pr["phi_ji_deg"] - float(r["gt_ph_ji"])))
            e_bth.append(float(_circ_err_deg(float(r["base_th_ij"]), float(r["gt_th_ij"]))))
            e_bth.append(float(_circ_err_deg(float(r["base_th_ji"]), float(r["gt_th_ji"]))))
        if e_th:
            fam_th_mae.append(float(np.mean(e_th)))
            fam_om_mae.append(float(np.mean(e_om)))
            fam_ph_mae.append(float(np.mean(e_ph)))
            fam_base_th_mae.append(float(np.mean(e_bth)))

    res = {
        "n_families": len(fam_th_mae),
        "packet_exact_match_count": len(packet_digests),
        "dev24_eqfam_theta_mae_deg": round(float(np.mean(fam_th_mae)), 3),
        "dev24_eqfam_omega_mae_deg": round(float(np.mean(fam_om_mae)), 3),
        "dev24_eqfam_phi_mae_deg": round(float(np.mean(fam_ph_mae)), 3),
        "dev24_eqfam_base_theta_mae_deg": round(float(np.mean(fam_base_th_mae)), 3),
        "sample_packet_digests": dict(list(packet_digests.items())[:5]),
    }
    print(f"[S2a Dev-24 Audit] {json.dumps(res, indent=2)}", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-pairs-per-step", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    # Deterministic seeding
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    mdf = pd.read_csv(DATA_DIR / "prepared_features_manifest.csv")
    tr_df = mdf[mdf["split"] == "train_base"].copy().reset_index(drop=True)
    all_train_base_ids = sorted(tr_df["target_id"].tolist())

    # Step 1: Build exact serialized evidence packets on CPU BEFORE initializing CUDA!
    raw_packets = _build_or_load_train_packets(all_train_base_ids, max_workers=args.workers)
    tr_df = tr_df[tr_df["target_id"].isin(raw_packets.keys())].copy().reset_index(drop=True)

    # Family-disjoint 92/8 internal split inside train_base ONLY (matching a800_train_geo_orient.py)
    fams = sorted(tr_df["fam_group"].unique().tolist())
    rng = np.random.default_rng(args.seed)
    rng.shuffle(fams)
    val_fams = set(fams[: max(20, int(0.08 * len(fams)))])
    val_ids = sorted(tr_df[tr_df["fam_group"].isin(val_fams)]["target_id"].tolist())
    train_ids = sorted(tr_df[~tr_df["fam_group"].isin(val_fams)]["target_id"].tolist())
    assert set(train_ids).isdisjoint(set(val_ids))

    # Step 2: Now initialize CUDA and train!
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = _prepare_parsed_cache(raw_packets, train_ids + val_ids)

    model = MatchedEvidenceOrientTransformer(
        d_model=128, n_blocks=4, n_heads=4, d_ff=256, max_len=512, dropout=0.1
    ).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== Stage S2a Matched-Evidence 4-Block Transformer on {dev} ===", flush=True)
    print(f"  Params: {n_params:,} | Train: {len(train_ids)} ({len(fams)-len(val_fams)} fams) | Internal Val: {len(val_ids)} ({len(val_fams)} fams) | Epochs: {args.epochs}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_val_mae = 1e9
    best_path = OUT_DIR / "matched_evidence_transformer_best.pt"
    best_meta = {}

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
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
            aa_idx, log_neff, edge_feats, _ = it["views"][mode]

            if n_valid > args.max_pairs_per_step:
                sel = rng.choice(n_valid, size=args.max_pairs_per_step, replace=False)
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
            (loss / args.grad_accum).backward()
            tr_losses.append(float(loss.item()))

            if step % args.grad_accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad()

        sched.step()

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            v_full, v_sseq, v_ce = _eval_internal_val(model, cache, val_ids, dev)
            v_comb = 0.5 * (v_full + v_sseq)
            tag = ""
            if v_comb < best_val_mae:
                best_val_mae = v_comb
                ckpt = {
                    "state_dict": model.state_dict(),
                    "config": model.config,
                    "epoch": ep,
                    "val_theta_mae_full_deg": v_full,
                    "val_theta_mae_sseq_deg": v_sseq,
                    "val_theta_mae_comb_deg": v_comb,
                    "val_theta_ce": v_ce,
                    "seed": args.seed,
                    "optimizer": f"AdamW(lr={args.lr}, wd={args.weight_decay}, CosineAnnealingLR, epochs={args.epochs}, grad_accum={args.grad_accum})",
                    "loss": "CE(theta_24) + NLL(sym_prob_omega_24) + 0.75*CE(phi_12) on native <20A |i-j|>=6",
                    "decoder": "min_expected_angular_error_bin_center(tie_tol=1e-12, smallest_index)",
                    "train_ids": train_ids,
                    "val_ids": val_ids,
                    "train_fams": sorted(int(f) for f in set(fams) - val_fams),
                    "val_fams": sorted(int(f) for f in val_fams),
                }
                torch.save(ckpt, best_path)
                best_meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
                tag = " *BEST*"
            print(
                f"Ep {ep:02d}/{args.epochs} | tr_loss={np.mean(tr_losses):.3f} | "
                f"val_th_MAE full={v_full:.2f} sseq={v_sseq:.2f} comb={v_comb:.2f} (ce={v_ce:.3f}) "
                f"| lr={sched.get_last_lr()[0]:.5f} t={time.time()-t0:.1f}s{tag}",
                flush=True,
            )

    # Reload best checkpoint, compute SHA-256, and audit on Dev-24!
    ckpt_sha256 = hashlib.sha256(best_path.read_bytes()).hexdigest()
    best_ckpt = torch.load(best_path, map_location=dev, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    dev24_res = _audit_dev24(model, dev)

    summary = {
        "checkpoint_path": str(best_path),
        "checkpoint_sha256": ckpt_sha256,
        "n_params": n_params,
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "best_epoch": best_meta["epoch"],
        "val_theta_mae_full_deg": round(best_meta["val_theta_mae_full_deg"], 3),
        "val_theta_mae_sseq_deg": round(best_meta["val_theta_mae_sseq_deg"], 3),
        "val_theta_mae_comb_deg": round(best_meta["val_theta_mae_comb_deg"], 3),
        "config": best_meta["config"],
        "seed": best_meta["seed"],
        "optimizer": best_meta["optimizer"],
        "loss": best_meta["loss"],
        "decoder": best_meta["decoder"],
        "train_ids_sha256": hashlib.sha256(",".join(train_ids).encode()).hexdigest(),
        "val_ids_sha256": hashlib.sha256(",".join(val_ids).encode()).hexdigest(),
        "dev24_audit": dev24_res,
    }
    (OUT_DIR / "matched_comparator_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[S2a DONE] Checkpoint SHA-256 = {ckpt_sha256}", flush=True)
    print(f"Summary saved -> {OUT_DIR / 'matched_comparator_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
