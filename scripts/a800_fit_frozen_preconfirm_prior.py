#!/usr/bin/env python3
"""Fit and freeze the Pre-Confirm Separation-Conditioned Geometry Prior strictly on `adapt_200` (109 pre-Confirm families).

Why `adapt_200` panel pairs (strictly pre-Confirm, zero Dev-24 and zero Confirm-160 contact!):
  - Uses the EXACT same blind pair-selection distribution (`16 Base + 16 DCA + 16 Random`, d < 20 A)
    as Confirm-160, without overfitting to `train_base` (which trained GeoOrientNet-Base) and without
    the 14-20 A all-pairs distance-distribution shift.
  - Fits equal-family weighted circular L1-optimal angles (`omega, theta_ij, theta_ji`), linear L1
    medians (`phi_ij, phi_ji, d_cb`), calibrated `q4`/`b3` probabilities, and local-frame mean unit
    vectors in exact separation bins `(0, 18], (18, 30], (30, 50], (50, 500]`.
  - Saves `results/confirm160/frozen_preconfirm_prior.json` + SHA-256!
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from llmfold.trifold.frame_gas_dense import compute_gt_geometry_tensors
from llmfold.trifold.geo_orient_net import GeoOrientNet

ROOT = Path(os.environ.get("LLMFOLD_ROOT", "."))
DATA_DIR = ROOT / "data" / "stage2_b1"
FEAT_DIR = DATA_DIR / "features"
OUT_DIR = ROOT / "results" / "confirm160"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEP_BINS = [("le18", 0, 18), ("19_30", 18, 30), ("31_50", 30, 50), ("gt50", 50, 10000)]
GRID_CIRC = np.arange(-180.0, 180.0, 0.5, dtype=np.float64)
GRID_PHI = np.arange(0.5, 180.0, 0.5, dtype=np.float64)


def sep_bin_name(sep: int) -> str:
    for name, lo, hi in SEP_BINS:
        if lo < sep <= hi:
            return name
    return "gt50"


def _circ_err(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(((a - b + 180.0) % 360.0) - 180.0)


def _circ_l1_opt(vals: np.ndarray, weights: np.ndarray) -> float:
    w = weights / max(1e-12, float(np.sum(weights)))
    errs = np.array([float(np.sum(w * _circ_err(vals, c))) for c in GRID_CIRC])
    m = float(np.min(errs))
    idx = int(np.where(errs <= m + 1e-12)[0][0])
    return round(float(GRID_CIRC[idx]), 2)


def _lin_l1_opt(vals: np.ndarray, weights: np.ndarray, grid: np.ndarray) -> float:
    w = weights / max(1e-12, float(np.sum(weights)))
    errs = np.array([float(np.sum(w * np.abs(vals - c))) for c in grid])
    m = float(np.min(errs))
    idx = int(np.where(errs <= m + 1e-12)[0][0])
    return round(float(grid[idx]), 2)


def _q4_probs(angles_deg: np.ndarray, weights: np.ndarray) -> List[float]:
    a = ((angles_deg + 180.0) % 360.0) - 180.0
    b = np.clip(np.floor((a + 180.0) / 90.0).astype(np.int64), 0, 3)
    p = np.bincount(b, weights=weights, minlength=4).astype(np.float64) + 1e-6
    p /= p.sum()
    return [round(float(x), 6) for x in p]


def _phi_b3_probs(phi_deg: np.ndarray, weights: np.ndarray) -> List[float]:
    b = np.where(phi_deg < 75.0, 0, np.where(phi_deg < 115.0, 1, 2))
    p = np.bincount(b, weights=weights, minlength=3).astype(np.float64) + 1e-6
    p /= p.sum()
    return [round(float(x), 6) for x in p]


def _angles_to_local_vec(theta_deg: np.ndarray, phi_deg: np.ndarray) -> np.ndarray:
    th = np.deg2rad(theta_deg)
    ph = np.deg2rad(phi_deg)
    return np.stack([-np.cos(ph), np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th)], axis=-1)


def main():
    mdf = pd.read_csv(DATA_DIR / "prepared_features_manifest.csv")
    dev24 = pd.read_csv(ROOT / "data" / "manifests" / "pathc_t1_dev24.csv")
    dev_tids = set(dev24["target_id"].astype(str).tolist())
    dev_fams = set(dev24["fam_group"].astype(int).tolist())
    ad_all = mdf[mdf["split"] == "adapt_200"].copy()
    ad = ad_all[~ad_all["target_id"].isin(dev_tids) & ~ad_all["fam_group"].isin(dev_fams)].copy().sort_values("target_id").reset_index(drop=True)
    assert set(ad["target_id"]).isdisjoint(dev_tids), "Dev-24 leakage in prior!"
    assert set(ad["fam_group"].astype(int)).isdisjoint(dev_fams), "Dev-24 fam_group leakage in prior!"
    print(f"[Prior Fit] adapt_200 total={len(ad_all)}, excluded Dev-24={len(ad_all)-len(ad)}, clean Dev-disjoint pre-Confirm families={len(ad)}", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = ROOT / "results/stage2_b1/checkpoints/geo_orient_base_best.pt"
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg = ckpt["config"]
    model = GeoOrientNet(dim=cfg["dim"], n_blocks=cfg["n_blocks"], dropout=0.0, use_belief_adapter=False).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    rows = []
    for _, r in ad.iterrows():
        tid = str(r["target_id"])
        with np.load(FEAT_DIR / f"{tid}.npz") as d:
            L = int(d["L"]); seq = str(d["seq"]); bb = d["bb"].astype(np.float32); ch_a = d["ch_a_full"].astype(np.float32)
        gt = compute_gt_geometry_tensors(bb, seq)
        with torch.no_grad():
            out = model(torch.from_numpy(ch_a).unsqueeze(0).to(dev))
            p_dist = torch.softmax(out["logits_dist"][0], dim=0).permute(1, 2, 0).cpu().numpy()
        p_c8 = p_dist[:, :, :12].sum(axis=-1)
        dca = pickle.load(open(FEAT_DIR / f"{tid}_dca.pkl", "rb"))
        apc = np.asarray(dca["apc_matrix"], dtype=np.float64)

        iu, ju = np.triu_indices(L, k=12)
        seps = ju - iu
        rng = np.random.default_rng(int(hashlib.sha256(f"t11-panel|{tid}".encode()).hexdigest()[:8], 16))
        selected, used = [], set()
        for lo, hi in [(12, 24), (24, 48), (48, 80), (80, 1000)]:
            idxs = np.where((seps >= lo) & (seps < hi))[0]
            if len(idxs) > 0:
                for k in rng.choice(idxs, size=min(4, len(idxs)), replace=False):
                    pair = (int(iu[k]), int(ju[k]))
                    if pair not in used:
                        used.add(pair); selected.append((pair[0], pair[1], "random"))
        all_idx = np.arange(len(iu)); rng.shuffle(all_idx)
        for k in all_idx:
            if len(selected) >= 16:
                break
            pair = (int(iu[k]), int(ju[k]))
            if pair not in used:
                used.add(pair); selected.append((pair[0], pair[1], "random"))
        for src, arr in (("dca", apc[iu, ju]), ("base", p_c8[iu, ju])):
            n_c = 0
            for k in np.argsort(-arr):
                if n_c >= 16:
                    break
                pair = (int(iu[k]), int(ju[k]))
                if pair not in used:
                    used.add(pair); selected.append((pair[0], pair[1], src)); n_c += 1

        in_rows = []
        for i, j, src in selected:
            if gt["dist"][i, j] < 20.0:
                in_rows.append({
                    "tid": tid, "sep": j - i, "sbin": sep_bin_name(j - i),
                    "d_cb": float(gt["dist"][i, j]),
                    "om": float(np.degrees(gt["omega"][i, j])),
                    "th_ij": float(np.degrees(gt["theta"][i, j])),
                    "th_ji": float(np.degrees(gt["theta"][j, i])),
                    "ph_ij": float(np.degrees(gt["phi"][i, j])),
                    "ph_ji": float(np.degrees(gt["phi"][j, i])),
                })
        # Equal-family weight within each (tid, sbin)
        by_bin: Dict[str, List[dict]] = {}
        for x in in_rows:
            by_bin.setdefault(x["sbin"], []).append(x)
        for bname, grp in by_bin.items():
            w = 1.0 / float(len(grp))
            for x in grp:
                x["w"] = w
                rows.append(x)

    df = pd.DataFrame(rows)
    prior_table = {}
    d_grid = np.arange(2.0, 20.0, 0.1)
    for name, lo, hi in SEP_BINS:
        sub = df[df["sbin"] == name]
        w = sub["w"].values
        u1 = _angles_to_local_vec(sub["th_ij"].values, sub["ph_ij"].values)
        u2 = _angles_to_local_vec(sub["th_ji"].values, sub["ph_ji"].values)
        mu1 = np.sum(u1 * w[:, None], axis=0); mu1 /= max(1e-12, np.linalg.norm(mu1))
        mu2 = np.sum(u2 * w[:, None], axis=0); mu2 /= max(1e-12, np.linalg.norm(mu2))
        prior_table[name] = {
            "sep_lo_excl": lo,
            "sep_hi_incl": hi,
            "n_families": int(sub["tid"].nunique()),
            "n_pairs": int(len(sub)),
            "omega_deg": _circ_l1_opt(sub["om"].values, w),
            "theta_ij_deg": _circ_l1_opt(sub["th_ij"].values, w),
            "theta_ji_deg": _circ_l1_opt(sub["th_ji"].values, w),
            "phi_ij_deg": _lin_l1_opt(sub["ph_ij"].values, w, GRID_PHI),
            "phi_ji_deg": _lin_l1_opt(sub["ph_ji"].values, w, GRID_PHI),
            "d_cb_median": _lin_l1_opt(sub["d_cb"].values, w, d_grid),
            "omega_q4": _q4_probs(sub["om"].values, w),
            "theta_ij_q4": _q4_probs(sub["th_ij"].values, w),
            "theta_ji_q4": _q4_probs(sub["th_ji"].values, w),
            "phi_ij_b3": _phi_b3_probs(sub["ph_ij"].values, w),
            "phi_ji_b3": _phi_b3_probs(sub["ph_ji"].values, w),
            "u_ij_prior": [round(float(x), 6) for x in mu1],
            "u_ji_prior": [round(float(x), 6) for x in mu2],
        }

    # Audit on Dev-24
    panels = json.loads((ROOT / "results/pathc_t1/t11_blind_panels_24.json").read_text())
    jdf = pd.read_csv(ROOT / "results/dev_pilot/p1_full_dca_joined_1152.csv")
    jmap = {(r["target_id"], int(r["i"]), int(r["j"])): r for _, r in jdf.iterrows()}
    ft, fo, fp = [], [], []
    for tid, item in sorted(panels.items()):
        chosen = []
        for src in ("base", "dca", "random"):
            sub = [p for p in item["panel_48"] if p["source"] == src]
            sub.sort(key=lambda p: hashlib.sha256(f"p3_12_{tid}_{p['i']}_{p['j']}".encode()).hexdigest())
            chosen.extend(sub[:4])
        et, eo, ep = [], [], []
        for p in chosen:
            i1, j1 = int(p["i"]), int(p["j"])
            r = jmap[(tid, i1, j1)]
            if float(r["gt_d"]) >= 20.0:
                continue
            pr = prior_table[sep_bin_name(j1 - i1)]
            et.extend([float(_circ_err(pr["theta_ij_deg"], float(r["gt_th_ij"]))), float(_circ_err(pr["theta_ji_deg"], float(r["gt_th_ji"])))])
            eo.append(float(_circ_err(pr["omega_deg"], float(r["gt_om"]))))
            ep.extend([abs(pr["phi_ij_deg"] - float(r["gt_ph_ij"])), abs(pr["phi_ji_deg"] - float(r["gt_ph_ji"]))])
        ft.append(float(np.mean(et))); fo.append(float(np.mean(eo))); fp.append(float(np.mean(ep)))

    dev_audit = {
        "n_families": len(ft),
        "dev24_eqfam_theta_mae_deg": round(float(np.mean(ft)), 3),
        "dev24_eqfam_omega_mae_deg": round(float(np.mean(fo)), 3),
        "dev24_eqfam_phi_mae_deg": round(float(np.mean(fp)), 3),
    }

    ad_ids = sorted(ad["target_id"].tolist())
    obj = {
        "source_split": "adapt_200_minus_dev24_strictly_pre_confirm_and_dev_disjoint",
        "n_source_families": len(ad_ids),
        "n_excluded_dev24_overlap": int(len(ad_all) - len(ad)),
        "source_ids_sha256": hashlib.sha256(",".join(ad_ids).encode()).hexdigest(),
        "prior_by_sep_bin": prior_table,
        "dev24_audit": dev_audit,
    }
    out_path = OUT_DIR / "frozen_preconfirm_prior.json"
    txt = json.dumps(obj, indent=2)
    out_path.write_text(txt)
    sha = hashlib.sha256(txt.encode()).hexdigest()
    print(f"[Frozen Pre-Confirm Prior (adapt_200 panel)] SHA-256 = {sha}")
    print(f"  Dev-24 audit: {dev_audit}")
    for k, v in prior_table.items():
        print(f"  {k:6s}: n_fams={v['n_families']} n_pairs={v['n_pairs']} om={v['omega_deg']} th_ij={v['theta_ij_deg']} th_ji={v['theta_ji_deg']} ph_ij={v['phi_ij_deg']} ph_ji={v['phi_ji_deg']}")


if __name__ == "__main__":
    main()
