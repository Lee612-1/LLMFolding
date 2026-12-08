"""Control A (Non-LLM Classical Numerical Reconstruction Baseline on Study 2 C4 & C5),
Control B1 (Sequence-Independent Decoy Artifact Baselines on Study 3B),
and Control C (Target-Level Non-Pseudoreplicated Statistics & tmtools Agreement).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.sparse.csgraph import shortest_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.metrics import evaluate_prediction, kabsch_align, parse_backbone_pdb, tm_score_fixed_order

V3_ROOT = Path(__file__).resolve().parents[1]


def classical_mds_lbfgs(L: int, pairs: list[tuple[int, int, float]], is_binary: bool) -> np.ndarray:
    """Deterministic textbook non-LLM solver: shortest-path -> classical MDS -> L-BFGS-B."""
    D = np.full((L, L), np.inf, dtype=np.float64)
    np.fill_diagonal(D, 0.0)
    for i in range(L - 1):
        D[i, i + 1] = D[i + 1, i] = 3.8
    for i in range(L - 2):
        D[i, i + 2] = D[i + 2, i] = 5.4
    for i, j, d in pairs:
        if d < D[i, j]:
            D[i, j] = D[j, i] = d
    D_full = shortest_path(D, directed=False)
    # Classical MDS
    D2 = D_full ** 2
    J = np.eye(L) - np.ones((L, L)) / L
    B = -0.5 * (J @ D2 @ J)
    vals, vecs = np.linalg.eigh(B)
    idx = np.argsort(vals)[::-1][:3]
    lam = np.maximum(vals[idx], 1e-6)
    X0 = vecs[:, idx] * np.sqrt(lam)[None, :]

    # Precompute pair arrays
    pi = np.array([p[0] for p in pairs], dtype=np.int64)
    pj = np.array([p[1] for p in pairs], dtype=np.int64)
    pd_tgt = np.array([p[2] for p in pairs], dtype=np.float64)
    b_i = np.arange(L - 1)
    b_j = np.arange(1, L)
    # Non-adjacent mask for steric repulsion
    tri_i, tri_j = np.triu_indices(L, k=2)

    def loss_and_grad(flat):
        X = flat.reshape(L, 3)
        grad = np.zeros_like(X)
        loss = 0.0

        # 1. Adjacent CA-CA = 3.80 A
        dv = X[b_j] - X[b_i]
        dist = np.sqrt(np.sum(dv * dv, axis=1) + 1e-12)
        diff = dist - 3.8
        loss += 20.0 * float(np.sum(diff * diff))
        coeff = 40.0 * (diff / dist)[:, None] * dv
        np.add.at(grad, b_j, coeff)
        np.add.at(grad, b_i, -coeff)

        # 2. Contact constraints
        if len(pi) > 0:
            cv = X[pj] - X[pi]
            cd = np.sqrt(np.sum(cv * cv, axis=1) + 1e-12)
            if is_binary:
                # Flat-bottom well [4.2, 8.0] A
                over = np.maximum(0.0, cd - 8.0)
                under = np.maximum(0.0, 4.2 - cd)
                loss += 5.0 * float(np.sum(over * over + under * under))
                c_eff = 10.0 * ((over - under) / cd)[:, None] * cv
            else:
                cdiff = cd - pd_tgt
                loss += 10.0 * float(np.sum(cdiff * cdiff))
                c_eff = 20.0 * (cdiff / cd)[:, None] * cv
            np.add.at(grad, pj, c_eff)
            np.add.at(grad, pi, -c_eff)

        # 3. Steric clash repulsion (< 3.6 A)
        sv = X[tri_j] - X[tri_i]
        sd = np.sqrt(np.sum(sv * sv, axis=1) + 1e-12)
        viol = np.maximum(0.0, 3.6 - sd)
        if np.any(viol > 0):
            loss += 8.0 * float(np.sum(viol * viol))
            s_eff = -16.0 * (viol / sd)[:, None] * sv
            np.add.at(grad, tri_j, s_eff)
            np.add.at(grad, tri_i, -s_eff)

        return loss, grad.ravel()

    res = minimize(loss_and_grad, X0.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": 350})
    X = res.x.reshape(L, 3)

    # Standard right-handed local chirality heuristic: positive mean signed triple product of helical i..i+3
    # (exact classical geometry rule without any LLM!)
    def chirality_score(coords):
        v1 = coords[1:-2] - coords[:-3]
        v2 = coords[2:-1] - coords[1:-2]
        v3 = coords[3:] - coords[2:-1]
        d13 = np.linalg.norm(coords[3:] - coords[:-3], axis=1)
        # Helical i..i+3 distance is ~5.0-6.2 A; right-handed alpha-helices have positive triple product
        mask = (d13 >= 4.6) & (d13 <= 6.5)
        if not np.any(mask):
            return 0.0
        tp = np.einsum("ij,ij->i", np.cross(v1[mask], v2[mask]), v3[mask])
        return float(np.median(tp))

    if chirality_score(X) < 0:
        X[:, 2] *= -1.0
    return X


def run_control_a():
    man = pd.read_csv("/Users/user/Desktop/llmfold/data/manifests/confirm160_manifest.csv").set_index("target_id")
    s2 = pd.read_csv(V3_ROOT / "results/study2_anchoring/study2_anchoring_summary.csv")
    tids = sorted(s2["target_id"].unique())
    rows = []
    for tid in tids:
        pdb_p = Path(man.loc[tid, "pdb_path"])
        seq, ca, _ = parse_backbone_pdb(pdb_p)
        L = len(ca)
        dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
        bin_pairs, dist_pairs = [], []
        for i in range(L):
            for j in range(i + 6, L):
                if dmat[i, j] < 8.0:
                    bin_pairs.append((i, j, 6.5))
                    dist_pairs.append((i, j, round(float(dmat[i, j]), 2)))
        for cond, pairs, is_bin in [
            ("C4_oracle_binary_contact", bin_pairs, True),
            ("C5_oracle_dist_contact", dist_pairs, False),
        ]:
            pred = classical_mds_lbfgs(L, pairs, is_bin)
            ev = evaluate_prediction(pred, ca)
            rows.append({
                "target_id": tid, "L": L, "cond": cond,
                "tm": ev["tm"], "tm_best_hand": ev["tm_best_hand"],
                "rmsd": ev["rmsd"], "lddt": ev["lddt"],
                "mirror_flipped": ev["mirror_flipped"],
            })
    df = pd.DataFrame(rows)
    out = V3_ROOT / "results/study2_anchoring/control_nonllm_baseline.csv"
    df.to_csv(out, index=False)
    print("=== CONTROL A: Non-LLM Classical MDS + L-BFGS-B Baseline (N=12) ===")
    print(df.groupby("cond")[["tm", "tm_best_hand", "rmsd", "lddt", "mirror_flipped"]].mean().round(4).to_string())
    print("Mirror flip counts:", df.groupby("cond")["mirror_flipped"].sum().to_dict())
    return df


def run_control_b1():
    """Check sequence-independent structural features on Study 3B decoys vs natives!"""
    coh = json.loads((V3_ROOT / "results/study3b_natural_funnel/study3b_cohort.json").read_text())
    items = coh["specs"]
    print("\n=== CONTROL B1: Sequence-Independent Structural Feature Baselines (Study 3B) ===")
    for sig in ("sigma0", "sigma2"):
        feats_acc = {k: 0 for k in ["min_rg", "max_contact_density", "min_end_to_end", "max_buried_frac", "min_term_exposure"]}
        n = 0
        for tid, tdata in items.items():
            si = tdata["sigmas"][sig]
            nat_l = si["native_letter"]
            scores = {}
            for l, info in si["key_map"].items():
                _, ca, _ = parse_backbone_pdb(Path(info["pdb_local"]))
                L = len(ca)
                dmat = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
                rg = float(np.sqrt(np.mean(np.sum((ca - ca.mean(0)) ** 2, axis=-1))))
                # Long-range contact density (|i-j|>=6, d<8A) / L
                lr_mask = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]) >= 6
                cdens = float(np.sum((dmat < 8.0) & lr_mask) / (2 * L))
                e2e = float(np.linalg.norm(ca[-1] - ca[0]))
                # Neighbor count within 10A (core burial fraction >= 14 neighbors)
                nc10 = np.sum(dmat < 10.0, axis=1) - 1
                bfrac = float(np.mean(nc10 >= 14))
                # Terminal neighbor count (first 5 + last 5 residues)
                term_nc = float(np.mean(np.concatenate([nc10[:5], nc10[-5:]])))
                scores[l] = {
                    "min_rg": -rg,
                    "max_contact_density": cdens,
                    "min_end_to_end": -e2e,
                    "max_buried_frac": bfrac,
                    "min_term_exposure": term_nc,
                }
            for fn in feats_acc:
                best_l = max(scores.keys(), key=lambda x: scores[x][fn])
                if best_l == nat_l:
                    feats_acc[fn] += 1
            n += 1
        print(f"  {sig} (chance=2/8=25%): " + ", ".join(f"{k}={v}/{n} ({100*v/n:.1f}%)" for k, v in feats_acc.items()))


def run_control_c():
    """Target-level non-pseudoreplicated statistics + tmtools absolute error check."""
    print("\n=== CONTROL C: Non-Pseudoreplicated Stats & tmtools Exact Error ===")
    # 1. Exact McNemar for Study 1A Gemini sigma0 vs sigma2 and sigma1 vs sigma2
    s1a = pd.read_csv(V3_ROOT / "results/study1_funnel/study1a_fragility_summary.csv")
    for m in ("claude-opus-5-5", "gemini-4-neon"):
        sub = s1a[s1a["model"] == m].pivot(index="case_id", columns="sigma", values="llm_correct")
        for s_lo in ("sigma0", "sigma1"):
            b = int(((sub[s_lo] == True) & (sub["sigma2"] == False)).sum())
            c = int(((sub[s_lo] == False) & (sub["sigma2"] == True)).sum())
            p_mcn = float(stats.binomtest(b, b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
            print(f"  Study 1A McNemar {m:16s} {s_lo} vs sigma2: disc=({b},{c}), exact two-sided p={p_mcn:.4f}")

    # 2. tmtools absolute error & RMSE
    t_in = json.loads((V3_ROOT / "results/study2_anchoring/tmtools_check_in.json").read_text())
    t_out_p = V3_ROOT / "results/study2_anchoring/tmtools_check_out.json"
    if t_out_p.exists():
        t_out = json.loads(t_out_p.read_text())
        ours = np.array([x["our_tm"] for x in t_out])
        offs = np.array([x["tmtools_tm"] for x in t_out])
        diff = ours - offs
        print(f"  tmtools check (n={len(ours)}): Pearson r={np.corrcoef(ours, offs)[0,1]:.4f}, MAE={np.mean(np.abs(diff)):.4f}, RMSE={np.sqrt(np.mean(diff**2)):.4f}, bias={np.mean(diff):+.4f}")


if __name__ == "__main__":
    run_control_a()
    run_control_b1()
    run_control_c()
