"""Reviewer-response controls (zero API calls, 100% reproducible):
1. Strong Multi-Start + Explicit Non-Contact Repulsion Classical Distance-Geometry Solver (Exp. 1 C4 & C5).
2. Fixed Non-LLM Sequence-Conditioned Biophysical Baseline (Kyte-Doolittle burial + hydrophobic contacts)
   on Exp. 2a (Natural 4-way) AND Exp. 3 (same 222 archived candidates).
3. Formal Total Error = Proposal Gap + Verifier Regret decomposition, paired bootstrap 95% CIs,
   Gen-Verify vs. Blind paired tests, and pair-clustered (n=6) / spec-clustered statistics.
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

V3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V3))
from lib.metrics import ca_lddt, kabsch_align, parse_backbone_pdb, tm_score_fixed_order


def strong_classical_solve(L: int, pairs: list, dists: list | None, n_starts: int = 5):
    D = np.full((L, L), np.inf)
    np.fill_diagonal(D, 0.0)
    for i in range(L - 1):
        D[i, i + 1] = D[i + 1, i] = 3.80
    for i in range(L - 2):
        D[i, i + 2] = D[i + 2, i] = 5.40
    contact_mask = np.zeros((L, L), dtype=bool)
    ci_list, cj_list, cd_list = [], [], []
    for k, (i, j) in enumerate(pairs):
        d = float(dists[k]) if dists is not None else 6.50
        D[i, j] = D[j, i] = min(D[i, j], d)
        contact_mask[i, j] = contact_mask[j, i] = True
        ci_list.append(i); cj_list.append(j); cd_list.append(d)
    ci = np.array(ci_list, dtype=int)
    cj = np.array(cj_list, dtype=int)
    cd = np.array(cd_list, dtype=float)

    D_sp = shortest_path(D, directed=False)
    finite_max = np.nanmax(D_sp[np.isfinite(D_sp)]) if np.any(np.isfinite(D_sp)) else 20.0
    D_sp = np.where(np.isfinite(D_sp), D_sp, finite_max * 1.2)
    D2 = D_sp ** 2
    H = np.eye(L) - np.ones((L, L)) / L
    B = -0.5 * H @ D2 @ H
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1][:3]
    vals = np.maximum(eigvals[idx], 1e-6)
    X_mds = eigvecs[:, idx] * np.sqrt(vals)

    tri_i, tri_j = np.triu_indices(L, k=2)
    nl_mask = (tri_j - tri_i) >= 6
    nc_mask = nl_mask & (~contact_mask[tri_i, tri_j])
    nc_i, nc_j = tri_i[nc_mask], tri_j[nc_mask]
    st_i, st_j = tri_i, tri_j

    def make_obj(w_contact: float, w_nc: float, w_bond: float):
        def obj(x_flat):
            X = x_flat.reshape(L, 3)
            loss = 0.0
            grad = np.zeros_like(X)
            # 1. Adjacent CA bond 3.80 A
            v1 = X[1:] - X[:-1]
            d1 = np.linalg.norm(v1, axis=1) + 1e-8
            e1 = d1 - 3.80
            loss += w_bond * float(np.sum(e1 ** 2))
            g1 = (2.0 * w_bond * e1 / d1)[:, None] * v1
            grad[1:] += g1; grad[:-1] -= g1
            # 2. Local i..i+2 bounds [4.8, 6.8] A
            v2 = X[2:] - X[:-2]
            d2 = np.linalg.norm(v2, axis=1) + 1e-8
            lo2 = np.maximum(0.0, 4.8 - d2)
            hi2 = np.maximum(0.0, d2 - 6.8)
            loss += 2.0 * float(np.sum(lo2 ** 2 + hi2 ** 2))
            g2 = (4.0 * (hi2 - lo2) / d2)[:, None] * v2
            grad[2:] += g2; grad[:-2] -= g2
            # 3. Contacts
            if len(ci) > 0:
                vc = X[cj] - X[ci]
                dc = np.linalg.norm(vc, axis=1) + 1e-8
                if dists is not None:
                    ec = dc - cd
                    loss += w_contact * float(np.sum(ec ** 2))
                    gc = (2.0 * w_contact * ec / dc)[:, None] * vc
                else:
                    ec_hi = np.maximum(0.0, dc - 7.8)
                    ec_lo = np.maximum(0.0, 4.2 - dc)
                    loss += w_contact * float(np.sum(ec_hi ** 2 + ec_lo ** 2))
                    gc = (2.0 * w_contact * (ec_hi - ec_lo) / dc)[:, None] * vc
                np.add.at(grad, cj, gc); np.add.at(grad, ci, -gc)
            # 4. Explicit non-contact lower bound (> 8.2 A)
            if w_nc > 0 and len(nc_i) > 0:
                vnc = X[nc_j] - X[nc_i]
                dnc = np.linalg.norm(vnc, axis=1) + 1e-8
                viol = np.maximum(0.0, 8.2 - dnc)
                if np.any(viol > 0):
                    loss += w_nc * float(np.sum(viol ** 2))
                    gnc = (-2.0 * w_nc * viol / dnc)[:, None] * vnc
                    np.add.at(grad, nc_j, gnc); np.add.at(grad, nc_i, -gnc)
            # 5. Steric clash (< 3.7 A)
            vs = X[st_j] - X[st_i]
            ds = np.linalg.norm(vs, axis=1) + 1e-8
            v_s = np.maximum(0.0, 3.7 - ds)
            if np.any(v_s > 0):
                loss += 15.0 * float(np.sum(v_s ** 2))
                gs = (-30.0 * v_s / ds)[:, None] * vs
                np.add.at(grad, st_j, gs); np.add.at(grad, st_i, -gs)
            return loss, grad.ravel()
        return obj

    best_X, best_loss = None, np.inf
    rng = np.random.default_rng(2026)
    for s in range(n_starts):
        X0 = X_mds.copy() if s == 0 else (X_mds + rng.normal(0.0, 1.8, size=X_mds.shape))
        r1 = minimize(make_obj(4.0, 0.6, 8.0), X0.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": 400})
        r2 = minimize(make_obj(12.0, 1.5, 25.0), r1.x, method="L-BFGS-B", jac=True, options={"maxiter": 600})
        if r2.fun < best_loss:
            best_loss = r2.fun
            best_X = r2.x.reshape(L, 3)

    v1 = best_X[1:-2] - best_X[:-3]
    v2 = best_X[2:-1] - best_X[1:-2]
    v3 = best_X[3:] - best_X[2:-1]
    d13 = np.linalg.norm(best_X[3:] - best_X[:-3], axis=1)
    mask_h = (d13 >= 4.6) & (d13 <= 6.5)
    if np.any(mask_h):
        tp = np.einsum("ij,ij->i", np.cross(v1[mask_h], v2[mask_h]), v3[mask_h])
        if float(np.mean(tp)) < 0:
            best_X[:, 2] *= -1.0
    return best_X


KD = {
    'I': 4.5, 'V': 4.2, 'L': 3.8, 'F': 2.8, 'C': 2.5, 'M': 1.9, 'A': 1.8, 'G': -0.4, 'T': -0.7, 'S': -0.8,
    'W': -0.9, 'Y': -1.3, 'P': -1.6, 'H': -3.2, 'E': -3.5, 'Q': -3.5, 'D': -3.5, 'N': -3.5, 'K': -3.9, 'R': -4.5,
}


def simple_biophys_score(seq: str, ca: np.ndarray) -> float:
    L = len(ca)
    kd = np.array([KD.get(c, 0.0) for c in seq[:L]], dtype=float)
    D = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    nbr = ((D < 10.0) & (np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]) >= 3)).sum(axis=1).astype(float)
    corr_burial = 0.0 if (np.std(kd) < 1e-6 or np.std(nbr) < 1e-6) else float(np.corrcoef(kd, nbr)[0, 1])
    iu, ju = np.triu_indices(L, k=6)
    cmask = D[iu, ju] < 8.0
    e_cont = float(np.mean(kd[iu[cmask]] * kd[ju[cmask]])) / 10.0 if np.any(cmask) else 0.0
    return corr_burial + 0.5 * e_cont


def main():
    # 1. Strong multi-start + non-contact classical solver already saved to control_strong_classical_baseline.csv
    df_strong = pd.read_csv(V3 / "results/study2_anchoring/control_strong_classical_baseline.csv")
    s2 = pd.read_csv(V3 / "results/study2_anchoring/study2_anchoring_summary.csv")
    print("=== 1. LOADED STRONG CLASSICAL SOLVER (W2) ===")
    for cond in ["C4_oracle_binary_contact", "C5_oracle_dist_contact"]:
        sub = df_strong[df_strong["cond"] == cond]
        print(f"  {cond}: std={sub['tm'].mean():.4f}, BH={sub['tm_best_hand'].mean():.4f}, flips={int(sub['mirror_flipped'].sum())}/12")

    # 2. Fixed Non-LLM KD Biophysical Baseline on Exp 2a & Exp 3 (W3 & W4)
    coh3b = json.loads((V3 / "results/study3b_natural_funnel/study3b_cohort.json").read_text())
    print("\n=== 2. FIXED NON-LLM SEQUENCE-CONDITIONED SCORER (KD Burial + Contacts) ===")
    for sig in ["sigma0", "sigma2"]:
        hits = 0
        for tid, sp in coh3b["specs"].items():
            seq = sp.get("sequence") or sp.get("seq")
            nat_l = sp["sigmas"][sig]["native_letter"]
            sc = {}
            for Ltr, info in sp["sigmas"][sig]["key_map"].items():
                _, ca, _ = parse_backbone_pdb(Path(info["pdb_local"]))
                sc[Ltr] = simple_biophys_score(seq, ca)
            hits += int(max(sc, key=sc.get) == nat_l)
        print(f"  Exp 2a {sig}: Non-LLM KD-Biophys = {hits}/8 ({100*hits/8:.1f}%)")

    mpnn_scores = json.loads((V3 / "results/study1_funnel/exp3_ca_mpnn_scores.json").read_text())
    base_sel = pd.read_csv(V3 / "results/study1_funnel/exp3_pool_selectors_comparison.csv")
    bp_rows = []
    for entry in mpnn_scores:
        p = V3 / "results/study1_funnel/exp3_mpnn_eval_pdbs" / entry["pdb_name"]
        _, ca, _ = parse_backbone_pdb(p)
        r = dict(entry)
        r["bp_score"] = simple_biophys_score(entry["sequence"], ca)
        bp_rows.append(r)
    df_bp = pd.DataFrame(bp_rows)
    bp_pick = df_bp.sort_values("bp_score", ascending=False).groupby(["model", "case_id"], as_index=False).first()
    m2 = base_sel.merge(bp_pick[["model", "case_id", "tm", "hand_ok"]], on=["model", "case_id"], suffixes=("", "_bp"))
    for m in ["claude-opus-5-5", "gemini-4-neon"]:
        sub = m2[m2["model"] == m]
        print(f"  Exp 3 {m:16s}: Random={sub['rand_tm'].mean():.4f} | Fixed-KD={sub['tm'].mean():.4f} (hand {int(sub['hand_ok'].sum())}/{len(sub)}) | LLM-Self={sub['sel_tm'].mean():.4f} | CA-MPNN={sub['mpnn_tm'].mean():.4f} | Oracle={sub['oracle_tm'].mean():.4f}")

    # 3. Formal Error Decomposition + Paired Bootstrap CIs + Pair-Clustered Tests (W5, W6, W8)
    print("\n=== 3. EXP 3 ERROR DECOMPOSITION & CLUSTERED STATS ===")
    rng = np.random.default_rng(42)
    s1b = pd.read_csv(V3 / "results/study1_funnel/study1b_gen_verify_summary.csv")
    for m in ["claude-opus-5-5", "gemini-4-neon"]:
        sub = base_sel[base_sel["model"] == m].copy()
        sub["pair"] = sub["case_id"].str.split("__").str[0]
        sub["total_err"] = 1.0 - sub["sel_tm"]
        sub["prop_gap"] = 1.0 - sub["oracle_tm"]
        sub["ver_regret"] = sub["oracle_tm"] - sub["sel_tm"]
        sub["mpnn_regret"] = sub["oracle_tm"] - sub["mpnn_tm"]
        bl = s1b[(s1b["model"] == m) & (s1b["arm"] == "baseline_blind")].set_index("case_id")["tm"]
        sub["bl_tm"] = sub["case_id"].map(bl)
        d_gv_bl = (sub["sel_tm"] - sub["bl_tm"]).values
        d_sel_rnd = (sub["sel_tm"] - sub["rand_tm"]).values
        d_mp_sel = (sub["mpnn_tm"] - sub["sel_tm"]).values

        def pboot(arr):
            bs = rng.choice(arr, size=(5000, len(arr)), replace=True).mean(axis=1)
            return round(float(arr.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)

        pair_agg = sub.groupby("pair")[["rand_tm", "sel_tm", "mpnn_tm", "oracle_tm"]].mean()
        w_pair_mp = stats.wilcoxon(pair_agg["mpnn_tm"] - pair_agg["sel_tm"], alternative="greater").pvalue
        w_pair_rnd = stats.wilcoxon(pair_agg["sel_tm"] - pair_agg["rand_tm"], alternative="two-sided").pvalue
        print(f"\n[{m}] Total Err = {sub['total_err'].mean():.3f} = Proposal Gap ({sub['prop_gap'].mean():.3f}) + LLM Regret ({sub['ver_regret'].mean():.3f}); CA-MPNN Regret = {sub['mpnn_regret'].mean():.3f}")
        print(f"  Gen-Verify vs Blind : mean & 95% CI {pboot(d_gv_bl)}, W 2-sided p={stats.wilcoxon(d_gv_bl).pvalue:.4f}")
        print(f"  LLM-Self vs Random  : mean & 95% CI {pboot(d_sel_rnd)}, W 2-sided p={stats.wilcoxon(d_sel_rnd).pvalue:.4f} | Pair-cluster (n=6) p={w_pair_rnd:.4f}")
        print(f"  CA-MPNN vs LLM-Self : mean & 95% CI {pboot(d_mp_sel)}, W 1-sided p={stats.wilcoxon(d_mp_sel, alternative='greater').pvalue:.4f} | Pair-cluster (n=6) 1-sided p={w_pair_mp:.4f}")


if __name__ == "__main__":
    main()
