"""CoEvo-TriFold Toolkit: Classical Statistical-Physics Potts DCA + Robust-Cauchy Torsion Folding
+ Differentiable All-Atom FastRelax.

100% Classical Physics + Unsupervised Spin-Glass Statistics:
  - ZERO pretrained protein neural networks (no AlphaFold, ESMFold, ESM2, ProteinMPNN, Rosetta NN),
  - ZERO PDB templates or structure search,
  - ZERO internet access inside the folding sandbox!

Core Primitives:
  1. `analyze_coevolution(seq, msa_path='msa.a3m')`: Textbook GREMLIN L-BFGS Potts plmDCA
     (with mfDCA fallback on shallow MSAs) + APC Z-scores + anti-diagonal/diagonal beta-sheet
     coupling band detection + short-range helix/strand Potts ridges + MSA conservation/biophysics.
  2. `select_dca_contacts(dca, sse=None, z_min=2.6, max_n=None, exclude_pairs=None, extra_contacts=None)`:
     Calibrated Z-weighted CB-CB contact builder with pure-geometry intra-SSE filtering and
     LLM biophysical denoising hooks (`exclude_pairs` & `extra_contacts`).
  3. `fold_coevo(seq, sse, beta_pairings=None, contacts=None, ...)`: Multi-start (B=16) Robust-Cauchy
     3-Stage Differentiable Torsion Folding + Differentiable All-Atom FastRelax (with hard-enforced
     ablation flags via `COEVO_*` environment variables).
  4. `refine_coevo(seq, prev_res, sse, beta_pairings=None, contacts=None, ...)`: AlphaFold-style
     recycling round warm-starting 4/16 trajectories from `prev_res['best_bb']` alongside 12 fresh starts.
  5. Re-exports `analyze_sequence`, `search_fold_space`, `fold_dense`, `relax_allatom`, `diagnose`,
     `save_pdb` from `pro_kit` for seamless fallback on shallow/orphan (`Neff < 30`) targets!
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from llmfold.eval.metrics import compute_geometry_quality, compute_tm_score
from llmfold.trifold.allatom_pack import fast_relax_allatom, pack_sidechains_allatom
from llmfold.trifold.dca_physics import analyze_msa_coevolution, format_dca_report
from llmfold.trifold.pro_kit import (
    analyze_sequence,
    assemble_chain_ca,
    build_beta_barrel,
    build_c2_symmetric,
    build_helix_bundle,
    build_twisted_sheet,
    diagnose,
    fold_dense,
    make_helix_ca,
    make_strand_ca,
    place_helix_on_sheet,
    refine_candidate,
    relax_allatom,
    save_pdb,
    score_allatom,
    search_fold_space,
)
from llmfold.trifold.robust_torsion import solve_robust_torsion
from llmfold.trifold.schema import FoldBelief
from llmfold.trifold.se3_solver import solve_se3_residue_gas
from llmfold.trifold.triangle_dg import run_triangle_dg


def analyze_coevolution(
    seq: str,
    msa_path: str = "msa.a3m",
    method: str = "plmdca",
    print_report: bool = True,
) -> Dict[str, Any]:
    """Run classical Potts-model DCA + MSA conservation/biophysics analysis on header-stripped `msa.a3m`."""
    p = Path(msa_path)
    if not p.exists():
        raise FileNotFoundError(f"MSA file not found in sandbox: {msa_path}")
    dca = analyze_msa_coevolution(p, seq=seq, method=method)
    report = format_dca_report(seq, dca)
    dca["report"] = report
    if print_report:
        print(report)
    return dca


def select_dca_contacts(
    dca: Dict[str, Any],
    sse: Optional[List[Dict[str, Any]]] = None,
    z_min: float = 2.4,
    max_n: Optional[int] = None,
    min_sep: int = 6,
    exclude_pairs: Optional[Iterable[Tuple[int, int]]] = None,
    extra_contacts: Optional[List[Dict[str, Any]]] = None,
    filter_intra_sse: bool = True,
) -> List[Dict[str, Any]]:
    """Build Z-calibrated CB-CB contacts from classical Potts DCA with geometry & LLM denoising.

    Args:
        dca: Dict returned by `analyze_coevolution(seq, 'msa.a3m')`.
        sse: Optional LLM SSE list `[{'id':'E1','type':'E','start':2,'end':8}, ...]` used purely
             for exact geometric filtering of impossible intra-SSE long-range contacts
             (inside one straight strand |i-j|>=4 is >=13 A; inside one helix |i-j|>=7 is >=10.5 A).
        z_min: Minimum APC Z-score threshold (default 2.6; raise to 3.5+ on moderate MSAs).
        max_n: Maximum number of DCA contacts (defaults to int(0.85 * L) on DEEP, int(0.45 * L) on MODERATE).
        min_sep: Minimum sequence separation |i-j| (default 6).
        exclude_pairs: Optional list of 1-indexed `(i, j)` pairs to prune (e.g. false positives,
                       oligomeric/surface artifacts, or violated outliers from Round 1).
        extra_contacts: Optional list of explicit LLM biophysical contacts (`disulfides`, `salt bridges`,
                        `hydrophobic core` pairs) to merge into the contact list.
        filter_intra_sse: Drop physically impossible intra-SSE contacts if `sse` is supplied.
    """
    L = int(dca["z_matrix"].shape[0])
    regime = dca.get("regime", "DEEP" if dca["neff"] >= 100 else ("MODERATE" if dca["neff"] >= 30 else "SHALLOW_ORPHAN"))
    if max_n is None:
        if regime == "DEEP":
            max_n = max(30, int(round(0.95 * L)))
        elif regime == "MODERATE":
            max_n = max(12, int(round(0.40 * L)))
        else:
            max_n = 0

    excl = set()
    if exclude_pairs:
        for pair in exclude_pairs:
            if len(pair) >= 2:
                a, b = int(pair[0]), int(pair[1])
                excl.add((min(a, b), max(a, b)))

    # Map each 1-indexed residue to its SSE segment (id, type) for exact geometric feasibility check
    res_sse: Dict[int, Tuple[str, str]] = {}
    if filter_intra_sse and sse:
        for idx, e in enumerate(sse):
            st = str(e.get("type", e.get("ss_type", ""))).upper()[:1]
            eid = str(e.get("id", f"{st}{idx+1}"))
            s, en = int(e["start"]), int(e["end"])
            for r in range(s, en + 1):
                res_sse[r] = (eid, st)

    contacts: List[Dict[str, Any]] = []
    seen_pairs: Dict[Tuple[int, int, str], int] = {}
    n_filtered_intra = 0
    n_excluded = 0

    for c in dca["top_couplings"]:
        if len(contacts) >= max_n:
            break
        i, j, z = int(c["i"]), int(c["j"]), float(c["z_score"])
        if abs(j - i) < min_sep:
            continue
        if z < z_min:
            break
        key = (min(i, j), max(i, j))
        if key in excl:
            n_excluded += 1
            continue
        if filter_intra_sse and z < 3.2 and i in res_sse and j in res_sse and res_sse[i][0] == res_sse[j][0]:
            ss_t = res_sse[i][1]
            if (ss_t == "E" and abs(j - i) >= 4) or (ss_t == "H" and abs(j - i) >= 7):
                n_filtered_intra += 1
                continue

        # Calibrated CB-CB flat-bottom bounds & weights by Potts Z-score
        if z >= 4.5:
            d_max, w = 7.4, 1.60
        elif z >= 3.5:
            d_max, w = 8.0, 1.25
        elif z >= 2.8:
            d_max, w = 8.4, 0.90
        else:
            d_max, w = 8.8, 0.55

        contacts.append(
            {
                "i": i,
                "j": j,
                "d_min": 3.5,
                "d_max": d_max,
                "atom": "CB",
                "weight": w,
                "kind": f"dca_z{z:.1f}",
            }
        )
        seen_pairs[(key[0], key[1], "CB")] = len(contacts) - 1

    n_extra = 0
    if extra_contacts:
        for ec in extra_contacts:
            if not isinstance(ec, dict):
                continue
            try:
                i, j = int(ec["i"]), int(ec["j"])
            except Exception:
                continue
            if i == j:
                continue
            atom = str(ec.get("atom", "CB")).strip().upper()
            if atom not in ("CA", "CB", "NO"):
                atom = "CB"
            d_min_e = float(ec.get("d_min", 3.5))
            d_max_e = float(ec.get("d_max", 8.0))
            if not (0.5 <= d_min_e < d_max_e <= 60.0):
                continue
            key_pair = (min(i, j), max(i, j))
            if key_pair in excl:
                continue
            key_atom = (key_pair[0], key_pair[1], atom)
            if key_atom in seen_pairs:
                # Merge only matching atom semantics, preserving valid d_min < d_max interval!
                ct = contacts[seen_pairs[key_atom]]
                ct["weight"] = min(2.2, float(ct["weight"]) + 0.35)
                new_lo = max(float(ct["d_min"]), d_min_e)
                new_hi = min(float(ct["d_max"]), d_max_e)
                if new_lo + 0.4 <= new_hi:
                    ct["d_min"], ct["d_max"] = new_lo, new_hi
            else:
                new_ec = dict(ec)
                new_ec["atom"] = atom
                new_ec["d_min"] = d_min_e
                new_ec["d_max"] = d_max_e
                contacts.append(new_ec)
                seen_pairs[key_atom] = len(contacts) - 1
                n_extra += 1

    print(
        f"[select_dca_contacts] Selected {len(contacts)} contacts "
        f"(regime={regime}, z_min={z_min:.2f}, intra_sse_filtered={n_filtered_intra}, "
        f"llm_excluded={n_excluded}, llm_extra={n_extra})"
    )
    return contacts


def fold_coevo(
    seq: str,
    sse: Optional[List[Dict[str, Any]]] = None,
    beta_pairings: Optional[List[Dict[str, Any]]] = None,
    contacts: Optional[List[Dict[str, Any]]] = None,
    sse_contacts: Optional[List[Dict[str, Any]]] = None,
    dca: Optional[Dict[str, Any]] = None,
    rg_scale: float = 1.0,
    init_bb: Optional[np.ndarray] = None,
    n_starts: int = 16,
    use_triangle_smoothing: bool = True,
    use_cauchy: bool = True,
    use_mj96: bool = True,
    use_allatom_rank: bool = True,
    polish_top_k: int = 2,
    seed: int = 42,
    hypothesis_id: str = "H1",
    fold_summary: str = "",
) -> Dict[str, Any]:
    """Fold via GNC Robust-Cauchy 3-Stage Differentiable Torsion + Chothia Twist + Dual-Enantiomer + All-Atom FastRelax."""
    solver_mode = os.environ.get("COEVO_SOLVER_MODE", "torsion").strip().lower()
    if "COEVO_USE_CAUCHY" in os.environ:
        use_cauchy = os.environ["COEVO_USE_CAUCHY"] != "0"
    if "COEVO_USE_ALLATOM" in os.environ:
        use_allatom_rank = os.environ["COEVO_USE_ALLATOM"] != "0"
    if "COEVO_USE_MJ96" in os.environ:
        use_mj96 = os.environ["COEVO_USE_MJ96"] != "0"
    if "COEVO_USE_TRI" in os.environ:
        use_triangle_smoothing = os.environ["COEVO_USE_TRI"] != "0"
    if os.environ.get("COEVO_ENABLE_RECYCLING", "1") == "0":
        init_bb = None

    L = len(seq)
    belief_dict = {
        "hypothesis_id": hypothesis_id,
        "fold_summary": fold_summary,
        "sse": sse or [],
        "beta_pairings": beta_pairings or [],
        "sse_contacts": sse_contacts or [],
        "contacts": list(contacts or []),
        "rg_scale": rg_scale,
    }
    belief = FoldBelief.from_dict(belief_dict, seq_len=L, default_id=hypothesis_id)

    # Safe High-Confidence Triangle Bound Smoothing: run FW ONLY on high-confidence contacts
    # (weight >= 1.2, i.e., Z >= 3.5 or LLM-boosted core contacts) so lower-Z noise never poisons FW!
    dg_clean = None
    if use_triangle_smoothing:
        hi_contacts = [c for c in belief.contacts if float(c.weight) >= 1.2]
        if len(hi_contacts) >= 4 or belief.beta_pairings:
            clean_belief = FoldBelief(
                hypothesis_id=f"{hypothesis_id}_clean",
                fold_summary="high-confidence backbone for safe triangle smoothing",
                sse=belief.sse,
                beta_pairings=belief.beta_pairings,
                sse_contacts=belief.sse_contacts,
                contacts=hi_contacts,
                rg_scale=belief.rg_scale,
            )
            dg_clean = run_triangle_dg(
                belief=clean_belief, seq=seq, num_samples=4, seed=seed,
                use_triangle_smoothing=True, use_sse_layout_seeds=False,
            )
        else:
            dg_clean = run_triangle_dg(
                belief=belief, seq=seq, num_samples=4, seed=seed,
                use_triangle_smoothing=False, use_sse_layout_seeds=True,
            )

    if solver_mode == "se3":
        # Ablation: SE(3) residue-gas instead of Robust-Cauchy Torsion!
        dg = dg_clean or run_triangle_dg(
            belief=belief, seq=seq, num_samples=max(6, n_starts // 2),
            seed=seed, use_triangle_smoothing=use_triangle_smoothing, use_sse_layout_seeds=True,
        )
        traj = solve_se3_residue_gas(
            belief=belief, dg=dg, seq=seq,
            use_hydrophobic_physics=True, use_mj96=use_mj96, use_hbond_orient=True, use_macro_fape=False,
        )
        all_bb = traj.all_bb
        B_s = len(all_bb)
        tm_m = np.eye(B_s)
        for a in range(B_s):
            for b in range(a + 1, B_s):
                tm_m[a, b] = tm_m[b, a] = compute_tm_score(all_bb[a, :, 1, :], all_bb[b, :, 1, :])
        best_bb, best_sc, best_cons, best_aa = all_bb[0], -1e9, 0.0, {}
        sse_dicts = [{"id": e.id, "type": e.ss_type, "start": e.start, "end": e.end} for e in belief.sse]
        for b in range(B_s):
            cons = float(np.mean([tm_m[b, j] for j in range(B_s) if j != b])) if B_s > 1 else 1.0
            aa = pack_sidechains_allatom(all_bb[b], seq, n_passes=2) if use_allatom_rank else {}
            g = compute_geometry_quality(all_bb[b], seq)
            sc = (-0.9 * aa.get("allatom_per_res", 0.0) if use_allatom_rank else 0.0) + 2.2 * cons + 1.5 * g["rama_allowed_frac"] - 1.5 * g["clash_per_res"]
            if sc > best_sc:
                best_sc, best_bb, best_cons, best_aa = sc, all_bb[b], cons, aa
        diag = diagnose(best_bb, seq, sse=sse_dicts)
        diag.update(best_aa)
        diag["ensemble_consensus_TM"] = round(best_cons, 3)
        diag["violated_llm_contacts"] = []
        res = {"best_bb": best_bb, "all_bb": all_bb, "score": round(best_sc, 3), "consensus_tm": round(best_cons, 3), "diagnostics": diag}
    else:
        dca_z = dca["z_matrix"] if (dca is not None and dca.get("regime") == "DEEP" and "z_matrix" in dca) else None
        res = solve_robust_torsion(
            belief=belief,
            seq=seq,
            dg=dg_clean,
            init_bb=init_bb,
            dca_z_matrix=dca_z,
            n_starts=n_starts,
            use_triangle_smoothing=use_triangle_smoothing,
            use_cauchy=use_cauchy,
            use_mj96=use_mj96,
            use_allatom_rank=use_allatom_rank,
            check_mirror=True,
            polish_top_k=polish_top_k,
            seed=seed,
        )

    d = res["diagnostics"]
    e_aa = d.get("allatom_per_res", float("nan"))
    viols = d.get("violated_llm_contacts", [])
    print(
        f"[fold_coevo:{hypothesis_id}] mode={solver_mode} cauchy={use_cauchy} allatom={use_allatom_rank} | "
        f"score={res['score']:.3f} E_aa/res={e_aa:.2f} consTM={res['consensus_tm']:.3f} "
        f"sat={d.get('contact_sat','0/0')} Rama={d.get('rama_allowed_frac',0):.3f} "
        f"clash={d.get('clash_per_res',0):.3f} Rg={d.get('rg',0):.1f}A"
    )
    if viols:
        print(f"  Top violated contacts ({len(viols)}): " + " | ".join(viols[:8]))
    exp_h = d.get("exposed_hydrophobics", [])
    if exp_h:
        print(f"  Exposed hydrophobics: {', '.join(exp_h[:10])}")
    return res


def refine_coevo(
    seq: str,
    prev_res: Dict[str, Any],
    sse: Optional[List[Dict[str, Any]]] = None,
    beta_pairings: Optional[List[Dict[str, Any]]] = None,
    contacts: Optional[List[Dict[str, Any]]] = None,
    sse_contacts: Optional[List[Dict[str, Any]]] = None,
    dca: Optional[Dict[str, Any]] = None,
    rg_scale: float = 1.0,
    n_starts: int = 16,
    seed: int = 137,
    hypothesis_id: str = "H1_recycled",
) -> Dict[str, Any]:
    """AlphaFold-style Recycling Round: warm-starts 4/16 starts from prev_res['best_bb'] + 12 fresh starts."""
    if os.environ.get("COEVO_ENABLE_RECYCLING", "1") == "0":
        print("[refine_coevo] Recycling disabled by COEVO_ENABLE_RECYCLING=0; returning prev_res unchanged.")
        return prev_res
    new_res = fold_coevo(
        seq=seq,
        sse=sse,
        beta_pairings=beta_pairings,
        contacts=contacts,
        sse_contacts=sse_contacts,
        dca=dca,
        rg_scale=rg_scale,
        init_bb=prev_res["best_bb"],
        n_starts=n_starts,
        seed=seed,
        hypothesis_id=hypothesis_id,
    )
    tm_diff = compute_tm_score(prev_res["best_bb"][:, 1, :], new_res["best_bb"][:, 1, :])
    print(f"[refine_coevo] TM(prev, recycled)={tm_diff:.3f} | prev_cons={prev_res['consensus_tm']:.3f} -> new_cons={new_res['consensus_tm']:.3f}")
    return new_res


__all__ = [
    "analyze_coevolution",
    "analyze_sequence",
    "select_dca_contacts",
    "fold_coevo",
    "refine_coevo",
    "search_fold_space",
    "fold_dense",
    "relax_allatom",
    "score_allatom",
    "diagnose",
    "save_pdb",
    "build_helix_bundle",
    "build_twisted_sheet",
    "build_beta_barrel",
    "place_helix_on_sheet",
    "build_c2_symmetric",
    "assemble_chain_ca",
    "make_helix_ca",
    "make_strand_ca",
    "refine_candidate",
]
