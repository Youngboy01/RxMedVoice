"""
knowledge_graph.py
Read-only, in-memory O(1) clinical Knowledge Graph query engine (< 0.3 ms per turn).
Lowest dependency layer (zero internal rxvoice imports) so POCA similarity and
PharmacyKG can be imported anywhere without circular dependencies.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

DEFAULT_KG_PATH = Path(__file__).resolve().parent.parent / "data" / "pharmacy_kg.json"

_USAN_STEMS = (
    "vastatin",
    "statin",
    "prazole",
    "pril",
    "sartan",
    "olol",
    "azole",
    "cillin",
    "mycin",
)

_SEVERITY_RANK = {
    "contraindicated": 3,
    "major": 2,
    "moderate": 1,
}

_LEVEL_RANK = {
    "drug": 3,
    "mixed": 2,
    "class": 1,
}

_ALLERGY_REQUEST_RE = re.compile(
    r"\b(?:for\s+(?:my\s+)?allerg(?:y|ies)|"
    r"allerg(?:y|ies)\s+(?:pill|pills|medicine|medication|meds|prescription|refill|tablet|tablets))\b",
    re.IGNORECASE,
)
_ALLERGY_DECLARATION_RE = re.compile(
    r"\b(?:have\s+(?:a|an)\s+[a-z0-9\s-]{0,30}allerg(?:y|ies)|allergic\s+to)\b",
    re.IGNORECASE,
)
_PAIN_REQUEST_RE = re.compile(
    r"\b(?:for\s+(?:my\s+)?pain|"
    r"pain\s+(?:pill|pills|medicine|medication|meds|reliever|prescription|refill|killer|killers))\b",
    re.IGNORECASE,
)
_PAIN_SYMPTOM_GUARD_RE = re.compile(
    r"\b(?:chest\s+pain|severe\s+pain|sharp\s+pain|no\s+pain|without\s+pain)\b",
    re.IGNORECASE,
)


def bisim_similarity(a: str, b: str) -> float:
    """Kondrak & Dorr (2004) BI-SIM orthographic character-bigram alignment similarity (0.0-1.0)."""
    s1, s2 = a.lower().strip(), b.lower().strip()
    if not s1 or not s2:
        return 0.0
    if s1 == s2:
        return 1.0
    if len(s1) == 1 or len(s2) == 1:
        return 1.0 if s1 == s2 else 0.0
    bg1 = [s1[i : i + 2] for i in range(len(s1) - 1)]
    bg2 = [s2[i : i + 2] for i in range(len(s2) - 1)]
    m, n = len(bg1), len(bg2)
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sim = (
                1.0
                if bg1[i - 1] == bg2[j - 1]
                else (
                    0.5
                    if bg1[i - 1][0] == bg2[j - 1][0] or bg1[i - 1][1] == bg2[j - 1][1]
                    else 0.0
                )
            )
            dp[i][j] = max(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1] + sim)
    return dp[m][n] / max(m, n)


def _phonetic_key(word: str) -> str:
    """Lightweight Metaphone-style phonetic encoder for pharmaceutical names."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    for old, new in (
        ("ph", "f"),
        ("ck", "k"),
        ("ce", "se"),
        ("ci", "si"),
        ("cy", "sy"),
        ("x", "ks"),
        ("qu", "kw"),
        ("z", "s"),
        ("c", "k"),
        ("q", "k"),
        ("v", "f"),
    ):
        w = w.replace(old, new)
    head = w[0]
    body = re.sub(r"[aeiouyh]", "", w[1:])
    collapsed = re.sub(r"(.)\1+", r"\1", head + body)
    return collapsed


def poca_similarity(a: str, b: str) -> float:
    """FDA POCA-style composite similarity: (BI-SIM + phonetic similarity) / 2 with USAN stem guard."""
    s1, s2 = a.lower().strip(), b.lower().strip()
    if not s1 or not s2:
        return 0.0
    if s1 == s2:
        return 1.0
    ortho = bisim_similarity(s1, s2)
    p1, p2 = _phonetic_key(s1), _phonetic_key(s2)
    phon = difflib.SequenceMatcher(None, p1, p2).ratio() if (p1 and p2) else 0.0
    composite = (ortho + phon) / 2.0

    # USAN stem guard: if both drugs share the same class suffix (e.g. -statin), require root similarity
    for stem in _USAN_STEMS:
        if s1.endswith(stem) and s2.endswith(stem) and len(s1) > len(stem) + 1 and len(s2) > len(stem) + 1:
            root1, root2 = s1[: -len(stem)], s2[: -len(stem)]
            if bisim_similarity(root1, root2) < 0.45:
                return min(composite, 0.54)
    return composite


def _char_trigrams(term: str) -> Set[str]:
    clean = re.sub(r"[^a-z0-9]", "", term.lower())
    if len(clean) < 3:
        return {clean} if clean else set()
    return {clean[i : i + 3] for i in range(len(clean) - 2)}


@dataclass(frozen=True)
class AllergyConflict:
    allergen_input: str
    matched_group: str
    target_drug: str
    via_ingredient: Optional[str]


@dataclass(frozen=True)
class DDIEdge:
    a: str
    b: str
    level: str
    severity: str
    guidance: str
    source: str


@dataclass(frozen=True)
class LASAEdge:
    other: str
    source: str
    score: float
    risk: str


class PharmacyKG:
    """Read-only in-memory O(1) RAM-indexed clinical Knowledge Graph."""

    def __init__(self, data: dict):
        self.schema_version: str = data.get("schema_version", "1.0")
        self.scale_profile: str = data.get("scale_profile", "hackathon_top80")
        self.built_at: str = data.get("built_at", "")
        self.sources: List[str] = list(data.get("sources", []))

        nodes = data.get("nodes", {})
        edges = data.get("edges", {})

        # 1. Core node tables
        self.drugs: Dict[str, dict] = {
            k.lower().strip(): dict(v) for k, v in nodes.get("drugs", {}).items()
        }
        self.brands: List[str] = [b.lower().strip() for b in nodes.get("brands", [])]
        self.pharm_classes: Dict[str, dict] = {
            k.lower().strip(): dict(v) for k, v in nodes.get("pharm_classes", {}).items()
        }
        self.allergy_groups: Dict[str, dict] = {
            k.lower().strip(): dict(v) for k, v in nodes.get("allergy_groups", {}).items()
        }

        # 2-3. Brand <-> Drug indexes
        self.brand_to_drug: Dict[str, str] = {}
        self.drug_to_brands: Dict[str, List[str]] = {}
        for brand, drug in edges.get("tradename_of", []):
            b_low, d_low = brand.lower().strip(), drug.lower().strip()
            self.brand_to_drug[b_low] = d_low
            bucket = self.drug_to_brands.setdefault(d_low, [])
            if b_low not in bucket:
                bucket.append(b_low)

        # 4. Combination drug -> Ingredients
        self.drug_to_ingredients: Dict[str, Set[str]] = {}
        for combo, ing in edges.get("contains_ingredient", []):
            self.drug_to_ingredients.setdefault(combo.lower().strip(), set()).add(ing.lower().strip())

        # 5. Drug -> PharmClasses
        self.drug_to_classes: Dict[str, Set[str]] = {}
        for drug, cls_id in edges.get("has_class", []):
            self.drug_to_classes.setdefault(drug.lower().strip(), set()).add(cls_id.lower().strip())

        # 6-8. AllergyGroup indexes (strictly separate from PharmClass)
        self.drug_to_allergy_groups: Dict[str, Set[str]] = {}
        for drug, grp_id in edges.get("in_allergy_group", []):
            self.drug_to_allergy_groups.setdefault(drug.lower().strip(), set()).add(grp_id.lower().strip())

        self.allergy_alias_to_groups: Dict[str, Set[str]] = {}
        self.allergy_group_excludes: Dict[str, Set[str]] = {}
        for grp_id, grp_meta in self.allergy_groups.items():
            self.allergy_alias_to_groups.setdefault(grp_id, set()).add(grp_id)
            label_low = grp_meta.get("label", "").lower().strip()
            if label_low:
                self.allergy_alias_to_groups.setdefault(label_low, set()).add(grp_id)
            for alias in grp_meta.get("aliases", []):
                a_low = alias.lower().strip()
                if a_low:
                    self.allergy_alias_to_groups.setdefault(a_low, set()).add(grp_id)
            self.allergy_group_excludes[grp_id] = {
                ex.lower().strip() for ex in grp_meta.get("exclude_terms", []) if ex and ex.strip()
            }

        # 9. DDI index: keyed by frozenset({a, b}) for O(1) symmetric lookup
        self.ddi_index: Dict[frozenset, DDIEdge] = {}
        self.raw_ddi_count: int = len(edges.get("interacts_with", []))
        for item in edges.get("interacts_with", []):
            a_low = item["a"].lower().strip()
            b_low = item["b"].lower().strip()
            edge = DDIEdge(
                a=a_low,
                b=b_low,
                level=item.get("level", "drug"),
                severity=item.get("severity", "moderate"),
                guidance=item.get("guidance", ""),
                source=item.get("source", "FDA-CURATED"),
            )
            key = frozenset({a_low, b_low})
            existing = self.ddi_index.get(key)
            if existing is None or _SEVERITY_RANK.get(edge.severity, 0) > _SEVERITY_RANK.get(existing.severity, 0):
                self.ddi_index[key] = edge

        # 10. LASA index: symmetric adjacency list
        self.lasa_index: Dict[str, List[LASAEdge]] = {}
        self.raw_lasa_count: int = len(edges.get("lasa_risk", []))

        def _add_lasa(src: str, dst: str, source: str, score: float, risk: str) -> None:
            if not src or not dst or src == dst:
                return
            bucket = self.lasa_index.setdefault(src, [])
            for idx, existing in enumerate(bucket):
                if existing.other == dst:
                    if existing.source != "ISMP" and source == "ISMP":
                        bucket[idx] = LASAEdge(other=dst, source=source, score=score, risk=risk)
                    return
            bucket.append(LASAEdge(other=dst, source=source, score=score, risk=risk))

        for item in edges.get("lasa_risk", []):
            a_low = item["a"].lower().strip()
            b_low = item["b"].lower().strip()
            src_tag = item.get("source", "ISMP")
            score = float(item.get("score", 0.0))
            risk = item.get("risk", "")
            _add_lasa(a_low, b_low, src_tag, score, risk)
            _add_lasa(b_low, a_low, src_tag, score, risk)

        # 11. Layman term index: phrase -> (require_context_guard, set[class_id])
        self.layman_index: Dict[str, Tuple[bool, Set[str]]] = {}
        layman_nodes = nodes.get("layman_terms", {})
        layman_classes: Dict[str, Set[str]] = {}
        for phrase, cls_id in edges.get("layman_maps_to_class", []):
            layman_classes.setdefault(phrase.lower().strip(), set()).add(cls_id.lower().strip())
        for phrase, meta in layman_nodes.items():
            p_low = phrase.lower().strip()
            guard = bool(meta.get("require_context_guard", False))
            self.layman_index[p_low] = (guard, layman_classes.get(p_low, set()))

        # 12-13. Phonetic & trigram blocking indexes (for O(1) candidate blocking at 20k+ scale)
        self.phonetic_index: Dict[str, Set[str]] = {}
        self.trigram_index: Dict[str, Set[str]] = {}
        for drug in self.drugs:
            pk = _phonetic_key(drug)
            if pk:
                self.phonetic_index.setdefault(pk, set()).add(drug)
            for tg in _char_trigrams(drug):
                self.trigram_index.setdefault(tg, set()).add(drug)
        for brand, drug in self.brand_to_drug.items():
            pk = _phonetic_key(brand)
            if pk:
                self.phonetic_index.setdefault(pk, set()).add(drug)
            for tg in _char_trigrams(brand):
                self.trigram_index.setdefault(tg, set()).add(brand)

        # Cached ordered lists for fast repeated calls
        self._all_known_drugs_cache: List[str] = list(
            dict.fromkeys(list(self.drugs.keys()) + list(self.lasa_index.keys()))
        )
        self._phonetic_lexicon_cache: Dict[str, str] = {
            drug: meta["phonetic"]
            for drug, meta in self.drugs.items()
            if meta.get("phonetic")
        }

    @classmethod
    def from_dict(cls, data: dict) -> PharmacyKG:
        return cls(data)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> PharmacyKG:
        """Load compiled KG artifact (.json now; .db/.sqlite extension point for retail 20k scale)."""
        kg_path = Path(path) if path is not None else DEFAULT_KG_PATH
        suffix = kg_path.suffix.lower()
        if suffix in (".db", ".sqlite", ".sqlite3"):
            raise NotImplementedError(
                f"SQLite KG snapshot loader for {kg_path.name} is reserved for the retail 20k scale profile."
            )
        raw = json.loads(kg_path.read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def canonicalize(self, term: str) -> Optional[str]:
        """O(1) lookup resolving a generic or brand name to its canonical generic drug name."""
        if not term:
            return None
        low = term.lower().strip()
        if low in self.drugs:
            return low
        return self.brand_to_drug.get(low)

    def resolve_term(
        self,
        surface: str,
        patient_rx_drugs: Optional[List[str]] = None,
    ) -> Tuple[str, List[str]]:
        """Resolve an isolated candidate drug string with O(1) blocking and strict LASA fuzzy-veto."""
        if not surface or not surface.strip():
            return "unresolved", [surface]
        clean = surface.lower().strip()

        # Step 1: O(1) exact and whitespace-collapsed lookup
        exact = self.canonicalize(clean)
        if exact:
            return "resolved", [exact]
        collapsed = re.sub(r"\s+", "", clean)
        if collapsed != clean:
            exact_collapsed = self.canonicalize(collapsed)
            if exact_collapsed:
                return "resolved", [exact_collapsed]

        # Step 2: Deterministic priority-ordered blocking (patient Rx + LASA twins first,
        # never evicted by set-hash slicing, followed by phonetic bucket or ranked 3-grams)
        ordered_candidates: List[str] = []
        seen_candidates: Set[str] = set()

        def _add_candidate(drug_name: Optional[str]) -> None:
            if drug_name and drug_name not in seen_candidates:
                seen_candidates.add(drug_name)
                ordered_candidates.append(drug_name)

        patient_canon_set: Set[str] = set()
        if patient_rx_drugs:
            for rx_d in patient_rx_drugs:
                rx_low = (rx_d or "").lower().strip()
                if not rx_low:
                    continue
                canon = self.canonicalize(rx_low)
                if canon:
                    patient_canon_set.add(canon)
                    _add_candidate(canon)
                else:
                    patient_canon_set.add(rx_low)
            for rx_d in patient_rx_drugs:
                canon = self.canonicalize(rx_d)
                if canon:
                    for edge in self.get_lasa_neighbors(canon):
                        n_canon = self.canonicalize(edge.other)
                        if n_canon:
                            _add_candidate(n_canon)

        tier1_count = len(ordered_candidates)
        max_candidates = max(30, tier1_count)

        pk = _phonetic_key(clean)
        phonetic_hits = sorted(self.phonetic_index.get(pk, ())) if pk else []
        if phonetic_hits:
            for d in phonetic_hits:
                if len(ordered_candidates) >= max_candidates:
                    break
                _add_candidate(d)
        else:
            grams = _char_trigrams(clean)
            term_hits: Dict[str, int] = {}
            for tg in grams:
                for term in self.trigram_index.get(tg, ()):
                    term_hits[term] = term_hits.get(term, 0) + 1
            ranked_terms = sorted(
                ((cnt, t) for t, cnt in term_hits.items() if cnt >= 2),
                key=lambda item: (-item[0], item[1]),
            )[:25]
            for _, term in ranked_terms:
                if len(ordered_candidates) >= max_candidates:
                    break
                _add_candidate(self.canonicalize(term))

        if not ordered_candidates:
            return "unresolved", [surface]

        scored: List[Tuple[float, str]] = []
        for drug in ordered_candidates:
            best_for_drug = poca_similarity(clean, drug)
            for brand in self.drug_to_brands.get(drug, ()):
                b_score = poca_similarity(clean, brand)
                if b_score > best_for_drug:
                    best_for_drug = b_score
            scored.append((best_for_drug, drug))
        scored.sort(key=lambda x: (-x[0], x[1]))

        best_score, best_drug = scored[0]
        runner_score, runner_drug = scored[1] if len(scored) > 1 else (0.0, None)

        # Step 3: Strict Clinical LASA Fuzzy-Veto
        lasa_neighbors = self.get_lasa_neighbors(best_drug)
        if best_score >= 0.80 and not lasa_neighbors and (best_score - runner_score) >= 0.10:
            return "resolved", [best_drug]
        if best_score >= 0.78 and (lasa_neighbors or (runner_drug and (best_score - runner_score) < 0.10)):
            other: Optional[str] = None
            # Priority 1: LASA twin actually present on the patient's profile
            if patient_canon_set and lasa_neighbors:
                for edge in lasa_neighbors:
                    edge_canon = self.canonicalize(edge.other) or edge.other
                    if edge_canon != best_drug and edge_canon in patient_canon_set:
                        other = edge_canon
                        break
            # Priority 2: Close runner-up or runner-up that is itself a LASA neighbor
            if other is None and runner_drug and runner_drug != best_drug:
                neighbor_canons = {
                    (self.canonicalize(e.other) or e.other) for e in lasa_neighbors
                }
                if (best_score - runner_score) < 0.10 or runner_drug in neighbor_canons:
                    other = runner_drug
            # Priority 3: Highest-scoring ISMP LASA neighbor
            if other is None and lasa_neighbors:
                ranked_neighbors = sorted(
                    lasa_neighbors,
                    key=lambda e: (
                        1 if e.source == "ISMP" else 0,
                        poca_similarity(clean, e.other),
                        e.score,
                    ),
                    reverse=True,
                )
                other = ranked_neighbors[0].other
            return "ambiguous_lasa", [best_drug, other] if other else [best_drug]
        return "unresolved", [surface]

    def all_known_drugs(self) -> List[str]:
        """Return canonical drug names + LASA drug names."""
        return list(self._all_known_drugs_cache)

    def get_drug_meta(self, drug_name: str) -> dict:
        """O(1) drug metadata lookup (canonicalizing brand names automatically)."""
        if not drug_name:
            return {}
        canon = self.canonicalize(drug_name) or drug_name.lower().strip()
        return self.drugs.get(canon, {})

    def get_brands(self, drug_name: str) -> List[str]:
        """O(1) brand list lookup for a canonical or brand drug name."""
        if not drug_name:
            return []
        canon = self.canonicalize(drug_name) or drug_name.lower().strip()
        return list(self.drug_to_brands.get(canon, ()))

    def get_phonetic_lexicon(self) -> Dict[str, str]:
        """Return {drug: phonetic} for all drugs with non-empty phonetic respellings."""
        return dict(self._phonetic_lexicon_cache)

    def check_allergy_conflict(self, allergies: str, target_drug: str) -> Optional[AllergyConflict]:
        """2-hop immunological AllergyGroup & direct word-boundary conflict check."""
        if not allergies or not target_drug:
            return None

        target_low = target_drug.lower().strip()
        canon = self.canonicalize(target_low) or target_low
        ingredients = self.drug_to_ingredients.get(canon, set())
        target_units = [canon] + sorted(ingredients)

        # Map each AllergyGroup covering target_drug -> via_ingredient (None if direct on canon)
        target_groups: Dict[str, Optional[str]] = {}
        for g in self.drug_to_allergy_groups.get(canon, ()):
            target_groups[g] = None
        for ing in sorted(ingredients):
            for g in self.drug_to_allergy_groups.get(ing, ()):
                if g not in target_groups:
                    target_groups[g] = ing

        for raw in re.split(r"[,;]+", allergies):
            allergen_raw = raw.strip()
            allergen = allergen_raw.lower()
            if not allergen or allergen in ("nkda", "none", "no known drug allergies"):
                continue

            # 1. Direct exact match against target drug & its ingredients (exact first, then word-boundary)
            allergen_canon = self.canonicalize(allergen)
            for unit in target_units:
                if allergen == unit or (allergen_canon is not None and allergen_canon == unit):
                    return AllergyConflict(
                        allergen_input=allergen_raw,
                        matched_group="direct_match",
                        target_drug=canon,
                        via_ingredient=None if unit == canon else unit,
                    )
            for unit in target_units:
                if re.search(rf"\b{re.escape(allergen)}\b", unit):
                    return AllergyConflict(
                        allergen_input=allergen_raw,
                        matched_group="direct_match",
                        target_drug=canon,
                        via_ingredient=None if unit == canon else unit,
                    )

            # 2. AllergyGroup resolution via alias table or canonicalized drug's groups
            allergen_groups: Set[str] = set(self.allergy_alias_to_groups.get(allergen, ()))
            if allergen_canon:
                allergen_groups.update(self.drug_to_allergy_groups.get(allergen_canon, ()))
                for ing in self.drug_to_ingredients.get(allergen_canon, ()):
                    allergen_groups.update(self.drug_to_allergy_groups.get(ing, ()))

            overlap = allergen_groups & set(target_groups.keys())
            for grp in sorted(overlap):
                excludes = self.allergy_group_excludes.get(grp, set())
                if canon in excludes or target_low in excludes:
                    continue
                if any(re.search(rf"\b{re.escape(ex)}\b", canon) for ex in excludes):
                    continue
                return AllergyConflict(
                    allergen_input=allergen_raw,
                    matched_group=grp,
                    target_drug=canon,
                    via_ingredient=target_groups[grp],
                )

        return None

    def check_interaction(self, drug_a: str, drug_b: str) -> Optional[DDIEdge]:
        """O(1) fail-closed DDI check across drug-drug, mixed drug-class, and class-class edges."""
        a = self.canonicalize(drug_a)
        b = self.canonicalize(drug_b)
        if not a or not b or a == b:
            return None

        units_a = {a} | self.drug_to_ingredients.get(a, set())
        units_b = {b} | self.drug_to_ingredients.get(b, set())

        classes_a: Set[str] = set()
        for u in units_a:
            classes_a.update(self.drug_to_classes.get(u, ()))
        classes_b: Set[str] = set()
        for u in units_b:
            classes_b.update(self.drug_to_classes.get(u, ()))

        matches: List[DDIEdge] = []

        # 1. Drug/ingredient <-> drug/ingredient
        for ua in units_a:
            for ub in units_b:
                if ua == ub:
                    continue
                edge = self.ddi_index.get(frozenset({ua, ub}))
                if edge:
                    matches.append(edge)

        # 2. Mixed drug <-> class
        for ua in units_a:
            for cb in classes_b:
                edge = self.ddi_index.get(frozenset({ua, cb}))
                if edge:
                    matches.append(edge)
        for ca in classes_a:
            for ub in units_b:
                edge = self.ddi_index.get(frozenset({ca, ub}))
                if edge:
                    matches.append(edge)

        # 3. Class <-> class (includes same-class duplicate/additive toxicity like nsaid+nsaid)
        for ca in classes_a:
            for cb in classes_b:
                edge = self.ddi_index.get(frozenset({ca, cb}))
                if edge:
                    matches.append(edge)

        if not matches:
            return None

        matches.sort(
            key=lambda e: (_SEVERITY_RANK.get(e.severity, 0), _LEVEL_RANK.get(e.level, 0)),
            reverse=True,
        )
        return matches[0]

    def is_lasa_pair(self, a: str, b: str) -> bool:
        """O(1) check whether two drug/brand names form a known LASA pair."""
        if not a or not b:
            return False
        a_low, b_low = a.lower().strip(), b.lower().strip()
        if a_low == b_low:
            return False
        # Check direct surface-level LASA edge first (supports IR vs. ER formulation pairs)
        for edge in self.lasa_index.get(a_low, ()):
            if edge.other == b_low:
                return True
        canon_a = self.canonicalize(a_low) or a_low
        canon_b = self.canonicalize(b_low) or b_low
        if canon_a == canon_b:
            return False
        targets = {b_low, canon_b}
        for key in (a_low, canon_a):
            for edge in self.lasa_index.get(key, ()):
                if edge.other in targets:
                    return True
        return False

    def get_lasa_neighbors(self, drug: str) -> List[LASAEdge]:
        """O(1) lookup of all known ISMP/POCA LASA neighbors across both brand and canonical generic."""
        if not drug:
            return []
        low = drug.lower().strip()
        canon = self.canonicalize(low)

        keys: List[str] = [low]
        if canon and canon != low:
            keys.append(canon)
        if canon:
            for brand in self.drug_to_brands.get(canon, ()):
                if brand not in keys:
                    keys.append(brand)

        # Direct surface-level neighbors are always kept (e.g., IR oxycodone <-> ER oxycontin).
        # Merged brand/generic neighbors exclude self-equivalents (e.g., celecoxib never lists celebrex).
        direct_others = {e.other for e in self.lasa_index.get(low, ())}
        merged: Dict[str, LASAEdge] = {}
        for key in keys:
            for edge in self.lasa_index.get(key, ()):
                other = edge.other
                if other == low:
                    continue
                if other not in direct_others and canon:
                    other_canon = self.canonicalize(other) or other
                    if other == canon or other_canon == canon:
                        continue
                existing = merged.get(other)
                if existing is None or (existing.source != "ISMP" and edge.source == "ISMP"):
                    merged[other] = edge
        return list(merged.values())

    def resolve_layman_drugs(self, text: str, patient_rx_drugs: List[str]) -> Optional[str]:
        """Resolve a patient layman phrase (e.g. 'blood thinner') to a unique patient Rx drug."""
        if not text or not patient_rx_drugs:
            return None
        low = text.lower()

        for phrase, (require_guard, class_ids) in self.layman_index.items():
            if not class_ids:
                continue
            if require_guard:
                if phrase == "allergy":
                    if not _ALLERGY_REQUEST_RE.search(low):
                        continue
                    if _ALLERGY_DECLARATION_RE.search(low) and not re.search(
                        r"\ballerg(?:y|ies)\s+(?:pill|pills|medicine|medication|meds|prescription|refill)\b",
                        low,
                    ):
                        continue
                elif phrase == "pain":
                    if not _PAIN_REQUEST_RE.search(low) or _PAIN_SYMPTOM_GUARD_RE.search(low):
                        continue
                else:
                    if not re.search(rf"\b{re.escape(phrase)}\b", low):
                        continue
            else:
                if not re.search(rf"\b{re.escape(phrase)}\b", low):
                    continue

            matches: List[str] = []
            seen: Set[str] = set()
            for rx_drug in patient_rx_drugs:
                canon = self.canonicalize(rx_drug) or rx_drug.lower().strip()
                if canon in seen:
                    continue
                units = {canon} | self.drug_to_ingredients.get(canon, set())
                rx_classes: Set[str] = set()
                for u in units:
                    rx_classes.update(self.drug_to_classes.get(u, ()))
                if rx_classes & class_ids:
                    seen.add(canon)
                    matches.append(rx_drug)

            if len(matches) == 1:
                return matches[0]
        return None

    def get_stt_boost_terms(self, ctx: Optional[Any] = None, max_variants: int = 500) -> List[str]:
        """Build a two-tier Gradium STT keyword list from RAM (< 1 ms).

        Tier 1: Patient's active Rx drugs, their brands, symmetric LASA neighbors, and allergies.
        Tier 2: Formulary drugs ordered by dispense_rank + common_otc drugs + their brands,
                up to max_variants single-token lowercase/Title-case variants.
        """
        tier1_names: List[str] = []
        if ctx is not None:
            for rx in getattr(ctx, "prescriptions", []):
                drug = rx.get("drug_name", "")
                if drug:
                    tier1_names.append(drug)
                    tier1_names.extend(self.get_brands(drug))
                    for edge in self.get_lasa_neighbors(drug):
                        tier1_names.append(edge.other)
            raw_allergies_attr = getattr(ctx, "allergies", "")
            raw_allergies = (
                re.split(r"[,;]+", raw_allergies_attr)
                if isinstance(raw_allergies_attr, str)
                else list(raw_allergies_attr or [])
            )
            for allergy in raw_allergies:
                allergy = allergy.strip()
                if allergy and allergy.lower() not in ("nkda", "none"):
                    tier1_names.append(allergy)

        # Tier 2: Common OTC interaction drugs + formulary ordered by dispense_rank
        ranked_drugs = sorted(
            self.drugs.items(),
            key=lambda kv: (0 if kv[1].get("common_otc") else 1, kv[1].get("dispense_rank", 999), kv[0]),
        )
        tier2_names: List[str] = []
        for drug, _ in ranked_drugs:
            tier2_names.append(drug)
            tier2_names.extend(self.drug_to_brands.get(drug, ()))

        variants: List[str] = []
        seen: Set[str] = set()

        def _add_name(raw: str) -> None:
            for tok in re.findall(r"[a-zA-Z0-9]+", raw):
                if len(tok) < 3:
                    continue
                for form in (tok.lower(), tok.capitalize()):
                    if form not in seen:
                        seen.add(form)
                        variants.append(form)
                        if len(variants) >= max_variants:
                            return

        for name in tier1_names + tier2_names:
            _add_name(name)
            if len(variants) >= max_variants:
                break

        return variants[:max_variants]
