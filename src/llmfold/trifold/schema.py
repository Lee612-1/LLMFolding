"""Typed Pairwise Geometric Belief Schema (LLM Pair-Head Representation).

Instead of emitting fragile 3D coordinates or ad-hoc torsion MC scripts, the LLM emits
an E(3)-invariant structured pairwise geometric specification (`FoldBelief`), directly
analogous to AlphaFold's Single (SSE/torsion) + Pair (distogram/contacts/orientations)
representations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class SSEElement:
    id: str
    ss_type: str  # "H" (alpha-helix) or "E" (beta-strand)
    start: int    # 1-indexed inclusive
    end: int      # 1-indexed inclusive
    confidence: float = 0.8
    start_xyz: Optional[Tuple[float, float, float]] = None  # optional coarse macro-scale 3D axis start (A)
    end_xyz: Optional[Tuple[float, float, float]] = None    # optional coarse macro-scale 3D axis end (A)


@dataclass
class BetaPairing:
    strand1: str
    strand2: str
    orientation: str  # "antiparallel" or "parallel"
    pairs: List[Tuple[int, int]]  # 1-indexed paired residues [(i, j), ...]
    confidence: float = 0.8


@dataclass
class SSEContact:
    sse1: str
    sse2: str
    packing: str  # "antiparallel", "parallel", "orthogonal", "packed"
    ca_dist: float = 10.0
    confidence: float = 0.7


@dataclass
class ResidueContact:
    i: int        # 1-indexed
    j: int        # 1-indexed
    d_min: float
    d_max: float
    atom: str = "CA"   # "CA", "CB", or "NO" (N_i - O_j)
    weight: float = 1.0
    kind: str = "contact"


@dataclass
class FoldBelief:
    hypothesis_id: str
    fold_summary: str
    sse: List[SSEElement] = field(default_factory=list)
    beta_pairings: List[BetaPairing] = field(default_factory=list)
    sse_contacts: List[SSEContact] = field(default_factory=list)
    contacts: List[ResidueContact] = field(default_factory=list)
    buried_residues: List[int] = field(default_factory=list)
    rg_scale: float = 1.0
    symmetry: Optional[Dict[str, Any]] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any], seq_len: int, default_id: str = "H1") -> "FoldBelief":
        """Parse and strictly sanitize an LLM-emitted JSON dictionary into a FoldBelief."""
        def clamp_idx(x: Any) -> Optional[int]:
            try:
                v = int(x)
            except Exception:
                return None
            if 1 <= v <= seq_len:
                return v
            return None

        def clamp_float(x: Any, lo: float, hi: float, default: float) -> float:
            try:
                v = float(x)
                if not (v == v):  # NaN
                    return default
                return max(lo, min(hi, v))
            except Exception:
                return default

        sse_list: List[SSEElement] = []
        sse_by_id: Dict[str, SSEElement] = {}
        for idx, item in enumerate(d.get("sse", []) or []):
            if not isinstance(item, dict):
                continue
            st = str(item.get("type", item.get("ss_type", ""))).strip().upper()
            if st.startswith("H") or st.startswith("A"):
                st = "H"
            elif st.startswith("E") or st.startswith("B") or st.startswith("S"):
                st = "E"
            else:
                continue
            s = clamp_idx(item.get("start"))
            e = clamp_idx(item.get("end"))
            if s is None or e is None:
                continue
            if s > e:
                s, e = e, s
            if (e - s + 1) < (4 if st == "H" else 3):
                continue
            sid = str(item.get("id") or f"{st}{idx+1}").strip()
            conf = clamp_float(item.get("confidence", 0.8), 0.1, 1.0, 0.8)

            def parse_xyz(raw: Any) -> Optional[Tuple[float, float, float]]:
                if isinstance(raw, (list, tuple)) and len(raw) == 3:
                    try:
                        vals = tuple(float(v) for v in raw)
                        if all(v == v and abs(v) < 500.0 for v in vals):
                            return vals
                    except Exception:
                        return None
                return None

            s_xyz = parse_xyz(item.get("start_xyz"))
            e_xyz = parse_xyz(item.get("end_xyz"))
            elem = SSEElement(
                id=sid, ss_type=st, start=s, end=e, confidence=conf, start_xyz=s_xyz, end_xyz=e_xyz
            )
            sse_list.append(elem)
            sse_by_id[sid] = elem

        # Remove overlapping SSE conflicts cleanly (keep earlier / higher confidence)
        sse_list.sort(key=lambda x: (-x.confidence, x.start))
        occupied = set()
        clean_sse: List[SSEElement] = []
        for elem in sse_list:
            rng = set(range(elem.start, elem.end + 1))
            if len(rng & occupied) <= 1:
                # Trim 1-residue edge overlap if any
                new_pts = sorted(rng - occupied)
                if len(new_pts) >= (4 if elem.ss_type == "H" else 3):
                    elem.start, elem.end = new_pts[0], new_pts[-1]
                    occupied.update(range(elem.start, elem.end + 1))
                    clean_sse.append(elem)
        clean_sse.sort(key=lambda x: x.start)
        sse_by_id = {e.id: e for e in clean_sse}

        # Parse beta pairings
        beta_list: List[BetaPairing] = []
        for item in d.get("beta_pairings", []) or []:
            if not isinstance(item, dict):
                continue
            s1 = str(item.get("strand1", "")).strip()
            s2 = str(item.get("strand2", "")).strip()
            ori = str(item.get("orientation", "antiparallel")).strip().lower()
            if "anti" in ori:
                ori = "antiparallel"
            elif "para" in ori:
                ori = "parallel"
            else:
                ori = "antiparallel"
            conf = clamp_float(item.get("confidence", 0.8), 0.1, 1.0, 0.8)
            pairs: List[Tuple[int, int]] = []
            raw_pairs = item.get("pairs")
            if isinstance(raw_pairs, list) and raw_pairs:
                for p in raw_pairs:
                    if isinstance(p, (list, tuple)) and len(p) >= 2:
                        i, j = clamp_idx(p[0]), clamp_idx(p[1])
                        if i is not None and j is not None and abs(i - j) >= 3:
                            pairs.append((i, j))
            elif s1 in sse_by_id and s2 in sse_by_id:
                # Auto-expand register from strand bounds + optional shift
                e1, e2 = sse_by_id[s1], sse_by_id[s2]
                r1 = list(range(e1.start, e1.end + 1))
                r2 = list(range(e2.start, e2.end + 1))
                if ori == "antiparallel":
                    r2 = list(reversed(r2))
                shift = int(item.get("shift", 0) or 0)
                if shift > 0:
                    r1 = r1[shift:]
                elif shift < 0:
                    r2 = r2[-shift:]
                n_p = min(len(r1), len(r2))
                for k in range(n_p):
                    if abs(r1[k] - r2[k]) >= 3:
                        pairs.append((r1[k], r2[k]))
            if pairs:
                # Canonical monotonic ordering by first residue index so physics is permutation-invariant
                pairs = sorted(set(pairs), key=lambda p: (p[0], p[1]))
                beta_list.append(
                    BetaPairing(strand1=s1, strand2=s2, orientation=ori, pairs=pairs, confidence=conf)
                )

        # Parse SSE-to-SSE contacts
        sse_contacts: List[SSEContact] = []
        for item in d.get("sse_contacts", []) or []:
            if not isinstance(item, dict):
                continue
            s1 = str(item.get("sse1", "")).strip()
            s2 = str(item.get("sse2", "")).strip()
            if s1 not in sse_by_id or s2 not in sse_by_id or s1 == s2:
                continue
            pack = str(item.get("packing", "packed")).strip().lower()
            if pack not in ("antiparallel", "parallel", "orthogonal", "packed"):
                pack = "packed"
            t1, t2 = sse_by_id[s1].ss_type, sse_by_id[s2].ss_type
            default_d = 9.8 if (t1 == "H" and t2 == "H") else (10.2 if (t1 != t2) else 9.0)
            ca_dist = clamp_float(item.get("ca_dist", default_d), 4.5, 18.0, default_d)
            conf = clamp_float(item.get("confidence", 0.7), 0.1, 1.0, 0.7)
            sse_contacts.append(
                SSEContact(sse1=s1, sse2=s2, packing=pack, ca_dist=ca_dist, confidence=conf)
            )

        # Parse explicit residue-residue contacts
        contacts: List[ResidueContact] = []
        for item in d.get("contacts", []) or []:
            if not isinstance(item, dict):
                continue
            i = clamp_idx(item.get("i"))
            j = clamp_idx(item.get("j"))
            if i is None or j is None or abs(i - j) < 2:
                continue
            atom = str(item.get("atom", "CA")).strip().upper()
            if atom not in ("CA", "CB", "NO"):
                atom = "CA"
            d_min = clamp_float(item.get("d_min", 4.0), 2.5, 40.0, 4.0)
            d_max = clamp_float(item.get("d_max", 9.0), d_min + 0.3, 60.0, max(d_min + 1.0, 9.0))
            w = clamp_float(item.get("weight", 1.0), 0.1, 5.0, 1.0)
            kind = str(item.get("kind", "contact")).strip().lower()
            contacts.append(
                ResidueContact(i=i, j=j, d_min=d_min, d_max=d_max, atom=atom, weight=w, kind=kind)
            )

        buried = []
        for x in d.get("buried_residues", []) or []:
            idx = clamp_idx(x)
            if idx is not None:
                buried.append(idx)
        buried = sorted(set(buried))

        rg_scale = clamp_float(d.get("rg_scale", 1.0), 0.75, 2.5, 1.0)
        return cls(
            hypothesis_id=str(d.get("hypothesis_id") or default_id),
            fold_summary=str(d.get("fold_summary") or ""),
            sse=clean_sse,
            beta_pairings=beta_list,
            sse_contacts=sse_contacts,
            contacts=contacts,
            buried_residues=buried,
            rg_scale=rg_scale,
            symmetry=d.get("symmetry") if isinstance(d.get("symmetry"), dict) else None,
        )

    def to_compact_summary(self) -> Dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "fold_summary": self.fold_summary,
            "num_sse": len(self.sse),
            "sse": [(e.id, e.ss_type, e.start, e.end, round(e.confidence, 2)) for e in self.sse],
            "num_beta_pairings": len(self.beta_pairings),
            "num_sse_contacts": len(self.sse_contacts),
            "num_contacts": len(self.contacts),
            "rg_scale": self.rg_scale,
        }
