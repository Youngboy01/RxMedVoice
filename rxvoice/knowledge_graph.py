"""
knowledge_graph.py
Read-only, in-memory O(1) clinical Knowledge Graph query engine (< 0.3 ms per turn).
Lowest dependency layer (zero internal rxvoice imports) so POCA similarity,
ProductSpec, AllergyCheckResult, InteractionScreenResult, and PharmacyKG can be
imported anywhere without circular dependencies.
"""

from __future__ import annotations

import difflib
import hashlib
import heapq
import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

DEFAULT_KG_PATH = Path(__file__).resolve().parent.parent / "data" / "pharmacy_kg.json"

VALID_DEA_SCHEDULES: FrozenSet[str] = frozenset({"UNSCHEDULED", "C-II", "C-III", "C-IV", "C-V"})
VALID_PHONETIC_STATUSES: FrozenSet[str] = frozenset({"unreviewed", "reviewed_pass1", "prefer_phonetic"})
VALID_DDI_SEVERITIES: FrozenSet[str] = frozenset({"contraindicated", "major", "moderate"})
VALID_ALLERGY_STATUSES: FrozenSet[str] = frozenset(
    {"conflict", "contradictory_profile", "incomplete_profile", "unresolved_allergen", "clear"}
)

_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})
_MAX_TRIGRAM_POSTING = 250
_MAX_PHONETIC_BUCKET = 64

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

# Progressive release-form / dosage-form / salt stripping tables (C8 / C10)
_RELEASE_MOD_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "extended-release": "ER",
        "extended release": "ER",
        "er": "ER",
        "sustained-release": "SR",
        "sustained release": "SR",
        "sr": "SR",
        "controlled-release": "CR",
        "controlled release": "CR",
        "cr": "CR",
        "delayed-release": "DR",
        "delayed release": "DR",
        "dr": "DR",
        "immediate-release": "IR",
        "immediate release": "IR",
        "ir": "IR",
        "xl": "XL",
        "xr": "XR",
        "cd": "CD",
        "la": "LA",
        "ec": "EC",
    }
)

_DOSAGE_FORM_TOKENS: Tuple[str, ...] = (
    "tablets",
    "tablet",
    "tabs",
    "tab",
    "capsules",
    "capsule",
    "caps",
    "cap",
    "solution",
    "suspension",
    "syrup",
    "elixir",
    "injection",
    "spray",
    "inhaler",
    "cream",
    "ointment",
    "gel",
    "patch",
    "drops",
)

_NON_DISTINGUISHING_SALTS: Tuple[str, ...] = (
    "monohydrate/macrocrystals",
    "macrocrystals",
    "hydrochloride",
    "hcl",
    "succinate",
    "tartrate",
    "maleate",
    "fumarate",
    "mesylate",
    "besylate",
    "tosylate",
    "benzoate",
    "propionate",
    "furoate",
    "sodium",
    "potassium",
    "calcium",
    "magnesium",
    "sulfate",
    "phosphate",
    "acetate",
    "citrate",
    "bromide",
    "chloride",
)

_SALT_COUNTER_IONS: FrozenSet[str] = frozenset(
    {
        "sulfate",
        "chloride",
        "sodium",
        "potassium",
        "hcl",
        "hydrochloride",
        "tartrate",
        "succinate",
        "maleate",
        "besylate",
        "fumarate",
        "mesylate",
        "calcium",
        "magnesium",
        "acetate",
        "citrate",
        "phosphate",
        "bromide",
        "propionate",
        "furoate",
        "benzoate",
        "tosylate",
    }
)

_MULTI_SCHEDULE_INGREDIENTS: FrozenSet[str] = frozenset({"codeine"})

# Closed everyday food/environmental allergen allow-set (C11)
_NON_DRUG_ALLERGEN_ALLOWSET: FrozenSet[str] = frozenset(
    {
        "peanut",
        "peanuts",
        "tree nut",
        "tree nuts",
        "nuts",
        "walnut",
        "walnuts",
        "almond",
        "almonds",
        "cashew",
        "cashews",
        "pecan",
        "pecans",
        "shellfish",
        "shrimp",
        "crab",
        "lobster",
        "fish",
        "egg",
        "eggs",
        "milk",
        "dairy",
        "lactose",
        "soy",
        "wheat",
        "gluten",
        "sesame",
        "corn",
        "strawberry",
        "strawberries",
        "kiwi",
        "banana",
        "latex",
        "pollen",
        "grass",
        "ragweed",
        "dust",
        "dust mite",
        "dust mites",
        "mold",
        "mildew",
        "pet dander",
        "cat",
        "cats",
        "cat dander",
        "dog",
        "dogs",
        "dog dander",
        "bee",
        "bees",
        "bee sting",
        "bee venom",
        "wasp",
        "hornet",
        "insect sting",
        "insect venom",
        "nickel",
        "adhesive",
        "adhesives",
        "tape",
        "iodine",
        "contrast",
        "contrast dye",
        "dye",
        "seasonal allergies",
        "environmental",
        "wool",
        "perfume",
        "fragrance",
    }
)

# Closed MedDRA-core reaction / severity vocabulary for pure-reaction-note verification (C11)
_REACTION_VOCAB: FrozenSet[str] = frozenset(
    {
        "rash",
        "hives",
        "urticaria",
        "itching",
        "itch",
        "itchy",
        "pruritus",
        "swelling",
        "swollen",
        "angioedema",
        "anaphylaxis",
        "anaphylactic",
        "shock",
        "wheezing",
        "shortness",
        "breath",
        "breathing",
        "dyspnea",
        "bronchospasm",
        "throat",
        "tongue",
        "lip",
        "lips",
        "face",
        "facial",
        "edema",
        "flushing",
        "redness",
        "erythema",
        "blister",
        "blisters",
        "blistering",
        "sjs",
        "stevens",
        "johnson",
        "ten",
        "nausea",
        "vomiting",
        "emesis",
        "diarrhea",
        "gi",
        "gastrointestinal",
        "stomach",
        "upset",
        "pain",
        "cramp",
        "cramps",
        "cramping",
        "headache",
        "dizziness",
        "dizzy",
        "drowsiness",
        "sedation",
        "cough",
        "coughing",
        "fever",
        "chills",
        "myalgia",
        "muscle",
        "ache",
        "aches",
        "weakness",
        "hepatotoxicity",
        "liver",
        "kidney",
        "renal",
        "bleeding",
        "bruising",
        "syncope",
        "fainting",
        "palpitations",
        "tachycardia",
        "arrhythmia",
        "insomnia",
        "agitation",
        "anxiety",
        "tremor",
        "sweating",
        "photosensitivity",
        "intolerance",
        "sensitivity",
        "allergy",
        "allergic",
        "hypersensitivity",
        "reaction",
        "reactions",
        "mild",
        "moderate",
        "severe",
        "life",
        "threatening",
        "unknown",
        "severity",
        "acute",
        "delayed",
        "unspecified",
        "documented",
        "noted",
        "reported",
        "causes",
        "caused",
        "and",
        "or",
        "with",
        "plus",
        "to",
        "of",
        "in",
        "on",
        "the",
        "a",
        "an",
    }
)

_ALLERGY_HEADER_RE = re.compile(r"^\s*(?:drug\s+)?allerg(?:y|ies)\s*:\s*", re.IGNORECASE)
_INCOMPLETE_PROFILE_TOKENS: FrozenSet[str] = frozenset(
    {"", "unknown", "unk", "not documented", "undocumented", "n/a", "na", "pending", "unverified", "none documented", "missing"}
)
_NKDA_TOKENS: FrozenSet[str] = frozenset(
    {"nkda", "nka", "none", "no known drug allergies", "no known allergies", "no drug allergies", "no known allergy"}
)
_NEGATED_ALLERGY_RE = re.compile(
    r"\b(?:no|not|denies|negative\s+for)\s+(?:allergic\s+to\s+|allerg(?:y|ies)\s+to\s+)?[a-z0-9][a-z0-9\s-]{1,35}?\s*(?:allerg(?:y|ies)|reaction)\b|"
    r"\b(?:not\s+allergic\s+to)\s+[a-z0-9][a-z0-9\s-]{1,35}\b",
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


def _freeze_json_value(value: Any) -> Any:
    """Recursively freeze loaded JSON values into immutable MappingProxyType/tuple structures."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_json_value(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json_value(v) for v in value)
    raise TypeError(f"Unsupported non-JSON value in PharmacyKG: {type(value).__name__}")


def validate_kg_schema(raw: dict) -> None:
    """Validate structural, enum, combination, and closed-referential integrity of a KG dict."""
    if not isinstance(raw, Mapping):
        raise ValueError("KG root must be a mapping")
    nodes = raw.get("nodes")
    edges = raw.get("edges")
    if not isinstance(nodes, Mapping) or not isinstance(edges, Mapping):
        raise ValueError("KG must contain 'nodes' and 'edges' mappings")

    drugs = nodes.get("drugs")
    brands = nodes.get("brands")
    pharm_classes = nodes.get("pharm_classes")
    allergy_groups = nodes.get("allergy_groups")
    layman_terms = nodes.get("layman_terms")
    if not all(isinstance(x, Mapping) for x in (drugs, pharm_classes, allergy_groups, layman_terms)):
        raise ValueError("KG node tables (drugs, pharm_classes, allergy_groups, layman_terms) must be mappings")
    if not isinstance(brands, (list, tuple)):
        raise ValueError("KG nodes.brands must be a list or tuple")

    drug_keys = {str(k).lower().strip() for k in drugs}
    brand_set = {str(b).lower().strip() for b in brands}
    class_keys = {str(k).lower().strip() for k in pharm_classes}
    allergy_keys = {str(k).lower().strip() for k in allergy_groups}
    layman_keys = {str(k).lower().strip() for k in layman_terms}

    raw_warning_lasa = nodes.get("warning_only_lasa_terms", [])
    if not isinstance(raw_warning_lasa, (list, tuple)):
        raise ValueError("KG nodes.warning_only_lasa_terms must be a list or tuple")
    warning_set = {str(t).lower().strip() for t in raw_warning_lasa if str(t).strip()}
    if warning_set & drug_keys:
        raise ValueError(f"warning_only_lasa_terms overlaps drugs: {sorted(warning_set & drug_keys)}")
    if warning_set & brand_set:
        raise ValueError(f"warning_only_lasa_terms overlaps brands: {sorted(warning_set & brand_set)}")

    for drug_name, meta in drugs.items():
        if not isinstance(meta, Mapping):
            raise ValueError(f"Drug metadata for {drug_name!r} must be a mapping")
        sched = meta.get("dea_schedule")
        if sched not in VALID_DEA_SCHEDULES:
            raise ValueError(
                f"Invalid dea_schedule {sched!r} for drug {drug_name!r}; must be in {sorted(VALID_DEA_SCHEDULES)}"
            )
        pstatus = meta.get("phonetic_status")
        if pstatus is not None and pstatus not in VALID_PHONETIC_STATUSES:
            raise ValueError(
                f"Invalid phonetic_status {pstatus!r} for drug {drug_name!r}; must be in {sorted(VALID_PHONETIC_STATUSES)}"
            )

    brand_targets: Dict[str, str] = {}
    for pair in edges.get("tradename_of", ()):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Malformed tradename_of edge: {pair!r}")
        b = str(pair[0]).lower().strip()
        d = str(pair[1]).lower().strip()
        if b not in brand_set or d not in drug_keys:
            raise ValueError(f"Invalid tradename_of edge: ({b}, {d})")
        if b in brand_targets and brand_targets[b] != d:
            raise ValueError(f"Brand {b!r} maps to multiple drugs: {brand_targets[b]!r} and {d!r}")
        brand_targets[b] = d

    combo_ingredients: Dict[str, Set[str]] = {}
    for pair in edges.get("contains_ingredient", ()):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Malformed contains_ingredient edge: {pair!r}")
        combo = str(pair[0]).lower().strip()
        ing = str(pair[1]).lower().strip()
        if combo not in drug_keys or ing not in drug_keys or combo == ing:
            raise ValueError(f"Invalid contains_ingredient edge: ({combo}, {ing})")
        combo_ingredients.setdefault(combo, set()).add(ing)

    for drug_name, meta in drugs.items():
        d_low = str(drug_name).lower().strip()
        if meta.get("is_combination") is True and len(combo_ingredients.get(d_low, set())) < 2:
            raise ValueError(
                f"Combination drug {d_low!r} must have >= 2 distinct valid contains_ingredient edges"
            )

    for pair in edges.get("has_class", ()):
        d, cid = str(pair[0]).lower().strip(), str(pair[1]).lower().strip()
        if d not in drug_keys or cid not in class_keys:
            raise ValueError(f"Invalid has_class edge: ({d}, {cid})")

    for pair in edges.get("in_allergy_group", ()):
        d, gid = str(pair[0]).lower().strip(), str(pair[1]).lower().strip()
        if d not in drug_keys or gid not in allergy_keys:
            raise ValueError(f"Invalid in_allergy_group edge: ({d}, {gid})")

    for pair in edges.get("layman_maps_to_class", ()):
        phrase, cid = str(pair[0]).lower().strip(), str(pair[1]).lower().strip()
        if phrase not in layman_keys or cid not in class_keys:
            raise ValueError(f"Invalid layman_maps_to_class edge: ({phrase}, {cid})")

    valid_ddi_endpoints = drug_keys | class_keys
    for item in edges.get("interacts_with", ()):
        if not isinstance(item, Mapping):
            raise ValueError(f"Malformed interacts_with edge: {item!r}")
        a = str(item.get("a", "")).lower().strip()
        b = str(item.get("b", "")).lower().strip()
        sev = item.get("severity")
        src = item.get("source")
        if a not in valid_ddi_endpoints or b not in valid_ddi_endpoints:
            raise ValueError(f"Invalid interacts_with endpoints: ({a}, {b})")
        if sev not in VALID_DDI_SEVERITIES:
            raise ValueError(f"Invalid interacts_with severity {sev!r} on ({a}, {b})")
        if not src or not isinstance(src, str):
            raise ValueError(f"Missing interacts_with source on ({a}, {b})")

    valid_lasa_endpoints = drug_keys | brand_set | warning_set
    for item in edges.get("lasa_risk", ()):
        if not isinstance(item, Mapping):
            raise ValueError(f"Malformed lasa_risk edge: {item!r}")
        a = str(item.get("a", "")).lower().strip()
        b = str(item.get("b", "")).lower().strip()
        if not a or not b or a == b:
            raise ValueError(f"Invalid lasa_risk edge endpoints: ({a}, {b})")
        if a not in valid_lasa_endpoints or b not in valid_lasa_endpoints:
            raise ValueError(f"Unknown lasa_risk endpoint in ({a}, {b})")

    raw_brand_specs = nodes.get("brand_specs", {})
    if raw_brand_specs:
        if not isinstance(raw_brand_specs, Mapping):
            raise ValueError("KG nodes.brand_specs must be a mapping")
        for brand_name, spec in raw_brand_specs.items():
            b_low = str(brand_name).lower().strip()
            if b_low not in brand_set:
                raise ValueError(f"brand_specs entry {b_low!r} not in nodes.brands")
            ing = str((spec or {}).get("ingredient", "")).lower().strip()
            if ing not in drug_keys:
                raise ValueError(f"brand_specs[{b_low!r}] ingredient {ing!r} not in nodes.drugs")


@dataclass(frozen=True)
class AllergyConflict:
    allergen_input: str
    matched_group: str
    target_drug: str
    via_ingredient: Optional[str]


@dataclass(frozen=True)
class AllergyCheckResult:
    status: str
    conflict: Optional[AllergyConflict]
    unresolved_entries: Tuple[str, ...]
    resolved_allergens: Tuple[str, ...]
    reaction_notes: Tuple[str, ...]


@dataclass(frozen=True)
class DDIEdge:
    a: str
    b: str
    level: str
    severity: str
    guidance: str
    source: str
    evidence_sources: Tuple[str, ...] = ()
    has_source_conflict: bool = False


@dataclass(frozen=True)
class DuplicateIngredientConflict:
    ingredient: str
    drug_a: str
    drug_b: str
    severity: str = "major"
    guidance: str = ""


@dataclass(frozen=True)
class InteractionScreenResult:
    severe_edges: Tuple[DDIEdge, ...]
    moderate_edges: Tuple[DDIEdge, ...]
    duplicate_ingredients: Tuple[DuplicateIngredientConflict, ...]
    unmapped_drugs: Tuple[str, ...]


@dataclass(frozen=True)
class LASAEdge:
    other: str
    source: str
    score: float
    risk: str


@dataclass(frozen=True)
class ProductSpec:
    ingredient: str
    salt: Optional[str] = None
    release_form: Optional[str] = None
    dosage_form: Optional[str] = None
    route: Optional[str] = None
    has_conflict: bool = False


class ProductSpecIndex:
    """Data-driven ProductSpec ambiguity lattice derived from the compiled KG catalog."""

    def __init__(self, kg: PharmacyKG, brand_specs: Mapping[str, Mapping[str, Any]]):
        self._kg = kg
        self.brand_specs: Mapping[str, ProductSpec] = MappingProxyType(
            {
                b: ProductSpec(
                    ingredient=str(spec["ingredient"]).lower().strip(),
                    salt=(str(spec["salt"]).lower().strip() if spec.get("salt") else None),
                    release_form=(str(spec["release_form"]).upper().strip() if spec.get("release_form") else None),
                    dosage_form=(str(spec["dosage_form"]).lower().strip() if spec.get("dosage_form") else None),
                    route=(str(spec["route"]).lower().strip() if spec.get("route") else None),
                )
                for b, spec in brand_specs.items()
            }
        )

        salts_by_ing: Dict[str, Set[str]] = {}
        releases_by_ing: Dict[str, Set[str]] = {}
        releases_by_ing_salt: Dict[Tuple[str, str], Set[str]] = {}
        salts_by_ing_release: Dict[Tuple[str, str], Set[str]] = {}

        def _register(spec: ProductSpec) -> None:
            ing = spec.ingredient
            if spec.salt:
                salts_by_ing.setdefault(ing, set()).add(spec.salt)
            if spec.release_form:
                releases_by_ing.setdefault(ing, set()).add(spec.release_form)
            if spec.salt and spec.release_form:
                releases_by_ing_salt.setdefault((ing, spec.salt), set()).add(spec.release_form)
                salts_by_ing_release.setdefault((ing, spec.release_form), set()).add(spec.salt)

        for spec in self.brand_specs.values():
            _register(spec)

        for drug_name, meta in kg.drugs.items():
            ing = kg.canonical_ingredient(drug_name) or drug_name
            salt = str(meta["salt"]).lower().strip() if meta.get("salt") else None
            rel = str(meta["release_form"]).upper().strip() if meta.get("release_form") else None
            dform = str(meta["dosage_form"]).lower().strip() if meta.get("dosage_form") else None
            route = str(meta["route"]).lower().strip() if meta.get("route") else None
            if salt or rel or dform or route:
                _register(ProductSpec(ingredient=ing, salt=salt, release_form=rel, dosage_form=dform, route=route))

        self.multi_salt_ingredients: FrozenSet[str] = frozenset(
            ing for ing, salts in salts_by_ing.items() if len(salts) >= 2
        )
        self.multi_release_ingredients: FrozenSet[str] = frozenset(
            ing for ing, rels in releases_by_ing.items() if len(rels) >= 2
        )
        self.salt_implied_release: Mapping[Tuple[str, str], str] = MappingProxyType(
            {k: next(iter(v)) for k, v in releases_by_ing_salt.items() if len(v) == 1}
        )
        self.release_implied_salt: Mapping[Tuple[str, str], str] = MappingProxyType(
            {k: next(iter(v)) for k, v in salts_by_ing_release.items() if len(v) == 1}
        )

    def _extract_modifiers(self, text: str) -> Tuple[Optional[str], Optional[str], Optional[str], bool]:
        low = re.sub(r"\s+", " ", (text or "").lower().strip())
        if not low:
            return None, None, None, False
        releases: List[str] = []
        for phrase, code in _RELEASE_MOD_ALIASES.items():
            if re.search(rf"\b{re.escape(phrase)}\b", low) and code not in releases:
                releases.append(code)
        salts: List[str] = []
        for salt_tok in _NON_DISTINGUISHING_SALTS:
            if re.search(rf"\b{re.escape(salt_tok)}\b", low) and salt_tok not in salts:
                salts.append(salt_tok)
        dforms: List[str] = []
        for df_tok in _DOSAGE_FORM_TOKENS:
            if re.search(rf"\b{re.escape(df_tok)}\b", low):
                norm_df = df_tok.rstrip("s") if df_tok in ("tablets", "tabs", "capsules", "caps") else df_tok
                norm_df = {"tab": "tablet", "cap": "capsule"}.get(norm_df, norm_df)
                if norm_df not in dforms:
                    dforms.append(norm_df)
        has_conflict = len(releases) > 1 or len(salts) > 1 or len(dforms) > 1
        return (
            salts[0] if salts else None,
            releases[0] if releases else None,
            dforms[0] if dforms else None,
            has_conflict,
        )

    def parse_product_spec(
        self,
        surface: str,
        *,
        allow_internal_brand_tokens: bool = False,
        post_window: str = "",
    ) -> Optional[ProductSpec]:
        clean = re.sub(r"\s+", " ", (surface or "").lower().strip())
        if not clean:
            return None

        canon = self._kg.canonicalize(clean)
        ingredient = self._kg.canonical_ingredient(clean)
        if not ingredient:
            return None

        base_spec = self.brand_specs.get(clean)
        if base_spec is None and canon:
            meta = self._kg.get_drug_meta(canon)
            if meta.get("salt") or meta.get("release_form") or meta.get("dosage_form") or meta.get("route"):
                base_spec = ProductSpec(
                    ingredient=ingredient,
                    salt=(str(meta["salt"]).lower().strip() if meta.get("salt") else None),
                    release_form=(str(meta["release_form"]).upper().strip() if meta.get("release_form") else None),
                    dosage_form=(str(meta["dosage_form"]).lower().strip() if meta.get("dosage_form") else None),
                    route=(str(meta["route"]).lower().strip() if meta.get("route") else None),
                )

        if base_spec is not None and not allow_internal_brand_tokens:
            scan_text = post_window
        else:
            scan_text = f"{clean} {post_window}".strip()

        ext_salt, ext_rel, ext_df, ext_conflict = self._extract_modifiers(scan_text)

        salt = base_spec.salt if base_spec else None
        rel = base_spec.release_form if base_spec else None
        dform = base_spec.dosage_form if base_spec else None
        route = base_spec.route if base_spec else None
        has_conflict = ext_conflict

        if ext_salt:
            if salt and salt != ext_salt:
                has_conflict = True
            elif salt is None:
                salt = ext_salt
        if ext_rel:
            if rel and rel != ext_rel:
                has_conflict = True
            elif rel is None:
                rel = ext_rel
        if ext_df:
            if dform and dform != ext_df:
                has_conflict = True
            elif dform is None:
                dform = ext_df

        # Infer unambiguous paired salt <-> release_form from catalog
        if salt and rel is None:
            rel = self.salt_implied_release.get((ingredient, salt))
        if rel and salt is None:
            salt = self.release_implied_salt.get((ingredient, rel))

        return ProductSpec(
            ingredient=ingredient,
            salt=salt,
            release_form=rel,
            dosage_form=dform,
            route=route,
            has_conflict=has_conflict,
        )

    def compare_specs(self, caller_spec: ProductSpec, rx_spec: ProductSpec) -> str:
        """Compare caller vs Rx ProductSpec across the 4-case ambiguity lattice."""
        if caller_spec.has_conflict or rx_spec.has_conflict:
            return "conflict"
        if caller_spec.ingredient != rx_spec.ingredient:
            return "conflict"
        if caller_spec.salt and rx_spec.salt and caller_spec.salt != rx_spec.salt:
            return "conflict"
        if caller_spec.release_form and rx_spec.release_form and caller_spec.release_form != rx_spec.release_form:
            return "conflict"
        if caller_spec.dosage_form and rx_spec.dosage_form and caller_spec.dosage_form != rx_spec.dosage_form:
            return "conflict"
        if caller_spec.route and rx_spec.route and caller_spec.route != rx_spec.route:
            return "conflict"

        ing = caller_spec.ingredient
        if ing in self.multi_salt_ingredients and (caller_spec.salt is None or rx_spec.salt is None):
            return "ambiguous_salt"

        if ing in self.multi_release_ingredients:
            if caller_spec.release_form is not None and rx_spec.release_form is None:
                return "ambiguous_release"
            if rx_spec.release_form is not None and rx_spec.release_form != "IR" and caller_spec.release_form is None:
                return "ambiguous_release"

        return "match"


def _split_top_level_allergies(text: str) -> Tuple[List[str], bool]:
    """Split allergy string on ',', ';', '\\n', '|', '&', '+', and word 'and' only at bracket depth 0."""
    entries: List[str] = []
    buf: List[str] = []
    depth_paren = 0
    depth_brack = 0
    unbalanced = False
    n = len(text)
    i = 0

    def _flush() -> None:
        tok = "".join(buf).strip()
        buf.clear()
        if tok:
            entries.append(tok)

    while i < n:
        ch = text[i]
        if ch == "(":
            depth_paren += 1
            buf.append(ch)
            i += 1
            continue
        if ch == ")":
            if depth_paren == 0:
                unbalanced = True
            else:
                depth_paren -= 1
            buf.append(ch)
            i += 1
            continue
        if ch == "[":
            depth_brack += 1
            buf.append(ch)
            i += 1
            continue
        if ch == "]":
            if depth_brack == 0:
                unbalanced = True
            else:
                depth_brack -= 1
            buf.append(ch)
            i += 1
            continue

        if depth_paren == 0 and depth_brack == 0:
            if ch in (",", ";", "\n", "|", "&", "+"):
                _flush()
                i += 1
                continue
            if text[i : i + 3].lower() == "and":
                prev_ok = i == 0 or not text[i - 1].isalnum()
                next_ok = (i + 3 == n) or not text[i + 3].isalnum()
                if prev_ok and next_ok:
                    _flush()
                    i += 3
                    continue
        buf.append(ch)
        i += 1

    _flush()
    if depth_paren != 0 or depth_brack != 0:
        unbalanced = True
    return entries, unbalanced


def _peel_brackets(entry: str) -> Tuple[str, List[str], bool]:
    """Peel balanced (...) and [...] segments from an entry, detecting unbalanced brackets."""
    outer_buf: List[str] = []
    inners: List[str] = []
    unbalanced = False
    n = len(entry)
    i = 0
    while i < n:
        ch = entry[i]
        if ch in ("(", "["):
            close_ch = ")" if ch == "(" else "]"
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if entry[j] == ch:
                    depth += 1
                elif entry[j] == close_ch:
                    depth -= 1
                j += 1
            if depth != 0:
                unbalanced = True
                inner_txt = entry[i + 1 :].strip()
                if inner_txt:
                    inners.append(inner_txt)
                break
            inner_txt = entry[i + 1 : j - 1].strip()
            if inner_txt:
                inners.append(inner_txt)
            i = j
        elif ch in (")", "]"):
            unbalanced = True
            i += 1
        else:
            outer_buf.append(ch)
            i += 1
    outer = re.sub(r"\s+", " ", "".join(outer_buf)).strip()
    return outer, inners, unbalanced


class PharmacyKG:
    """Read-only, deep-frozen in-memory O(1) RAM-indexed clinical Knowledge Graph."""

    def __init__(self, data: dict):
        self.schema_version: str = str(data.get("schema_version", "1.0"))
        self.scale_profile: str = str(data.get("scale_profile", "hackathon_top80"))
        self.built_at: str = str(data.get("built_at", ""))
        self.sources: Tuple[str, ...] = tuple(str(s) for s in data.get("sources", ()))

        nodes = data.get("nodes", {})
        edges = data.get("edges", {})

        # Compute deterministic snapshot hash over schema/profile/nodes/edges (L4)
        hash_payload = {
            "schema_version": self.schema_version,
            "scale_profile": self.scale_profile,
            "nodes": nodes,
            "edges": edges,
        }
        self.version_sha256: str = hashlib.sha256(
            json.dumps(hash_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()

        # 1. Core node tables (deep-frozen via MappingProxyType/tuple)
        drugs_mut: Dict[str, Mapping[str, Any]] = {}
        for k, v in nodes.get("drugs", {}).items():
            d_low = str(k).lower().strip()
            meta = dict(v)
            if "dea_schedule" not in meta or meta["dea_schedule"] is None:
                meta["dea_schedule"] = "UNSCHEDULED"
            if "phonetic_status" not in meta:
                meta["phonetic_status"] = "prefer_phonetic" if meta.get("prefer_phonetic") else "unreviewed"
            drugs_mut[d_low] = _freeze_json_value(meta)
        self.drugs: Mapping[str, Mapping[str, Any]] = MappingProxyType(drugs_mut)

        self.brands: Tuple[str, ...] = tuple(str(b).lower().strip() for b in nodes.get("brands", ()))
        self.warning_only_lasa_terms: FrozenSet[str] = frozenset(
            str(t).lower().strip() for t in nodes.get("warning_only_lasa_terms", ()) if str(t).strip()
        )
        self.pharm_classes: Mapping[str, Mapping[str, Any]] = MappingProxyType(
            {str(k).lower().strip(): _freeze_json_value(dict(v)) for k, v in nodes.get("pharm_classes", {}).items()}
        )
        self.allergy_groups: Mapping[str, Mapping[str, Any]] = MappingProxyType(
            {str(k).lower().strip(): _freeze_json_value(dict(v)) for k, v in nodes.get("allergy_groups", {}).items()}
        )

        # 2-3. Brand <-> Drug indexes
        b2d_mut: Dict[str, str] = {}
        d2b_mut: Dict[str, List[str]] = {}
        for brand, drug in edges.get("tradename_of", ()):
            b_low, d_low = str(brand).lower().strip(), str(drug).lower().strip()
            b2d_mut[b_low] = d_low
            bucket = d2b_mut.setdefault(d_low, [])
            if b_low not in bucket:
                bucket.append(b_low)
        self.brand_to_drug: Mapping[str, str] = MappingProxyType(b2d_mut)
        self.drug_to_brands: Mapping[str, Tuple[str, ...]] = MappingProxyType(
            {d: tuple(bs) for d, bs in d2b_mut.items()}
        )

        # 4. Combination drug -> Ingredients
        d2i_mut: Dict[str, Set[str]] = {}
        for combo, ing in edges.get("contains_ingredient", ()):
            d2i_mut.setdefault(str(combo).lower().strip(), set()).add(str(ing).lower().strip())
        self.drug_to_ingredients: Mapping[str, FrozenSet[str]] = MappingProxyType(
            {k: frozenset(v) for k, v in d2i_mut.items()}
        )

        # 5. Drug -> PharmClasses
        d2c_mut: Dict[str, Set[str]] = {}
        for drug, cls_id in edges.get("has_class", ()):
            d2c_mut.setdefault(str(drug).lower().strip(), set()).add(str(cls_id).lower().strip())
        self.drug_to_classes: Mapping[str, FrozenSet[str]] = MappingProxyType(
            {k: frozenset(v) for k, v in d2c_mut.items()}
        )

        # 6-8. AllergyGroup indexes (strictly separate from PharmClass)
        d2ag_mut: Dict[str, Set[str]] = {}
        for drug, grp_id in edges.get("in_allergy_group", ()):
            d2ag_mut.setdefault(str(drug).lower().strip(), set()).add(str(grp_id).lower().strip())
        self.drug_to_allergy_groups: Mapping[str, FrozenSet[str]] = MappingProxyType(
            {k: frozenset(v) for k, v in d2ag_mut.items()}
        )

        alias_mut: Dict[str, Set[str]] = {}
        excludes_mut: Dict[str, FrozenSet[str]] = {}
        for grp_id, grp_meta in self.allergy_groups.items():
            alias_mut.setdefault(grp_id, set()).add(grp_id)
            label_low = str(grp_meta.get("label", "")).lower().strip()
            if label_low:
                alias_mut.setdefault(label_low, set()).add(grp_id)
            for alias in grp_meta.get("aliases", ()):
                a_low = str(alias).lower().strip()
                if a_low:
                    alias_mut.setdefault(a_low, set()).add(grp_id)
            excludes_mut[grp_id] = frozenset(
                str(ex).lower().strip() for ex in grp_meta.get("exclude_terms", ()) if ex and str(ex).strip()
            )
        self.allergy_alias_to_groups: Mapping[str, FrozenSet[str]] = MappingProxyType(
            {k: frozenset(v) for k, v in alias_mut.items()}
        )
        self.allergy_group_excludes: Mapping[str, FrozenSet[str]] = MappingProxyType(excludes_mut)

        # 9. DDI index: keyed by frozenset({a, b}) for O(1) symmetric lookup
        ddi_mut: Dict[frozenset, DDIEdge] = {}
        self.raw_ddi_count: int = len(edges.get("interacts_with", ()))
        for item in edges.get("interacts_with", ()):
            a_low = str(item["a"]).lower().strip()
            b_low = str(item["b"]).lower().strip()
            ev_sources = item.get("evidence_sources")
            if ev_sources:
                ev_tuple = tuple(str(s) for s in ev_sources)
            else:
                ev_tuple = (str(item.get("source", "FDA-CURATED")),)
            edge = DDIEdge(
                a=a_low,
                b=b_low,
                level=str(item.get("level", "drug")),
                severity=str(item.get("severity", "moderate")),
                guidance=str(item.get("guidance", "")),
                source=str(item.get("source", "FDA-CURATED")),
                evidence_sources=ev_tuple,
                has_source_conflict=bool(item.get("has_source_conflict", False)),
            )
            key = frozenset({a_low, b_low})
            existing = ddi_mut.get(key)
            if existing is None or _SEVERITY_RANK.get(edge.severity, 0) > _SEVERITY_RANK.get(existing.severity, 0):
                ddi_mut[key] = edge
        self.ddi_index: Mapping[frozenset, DDIEdge] = MappingProxyType(ddi_mut)

        # 10. LASA index: symmetric adjacency list
        lasa_mut: Dict[str, List[LASAEdge]] = {}
        self.raw_lasa_count: int = len(edges.get("lasa_risk", ()))

        def _add_lasa(src: str, dst: str, source: str, score: float, risk: str) -> None:
            if not src or not dst or src == dst:
                return
            bucket = lasa_mut.setdefault(src, [])
            for idx, existing in enumerate(bucket):
                if existing.other == dst:
                    if existing.source != "ISMP" and source == "ISMP":
                        bucket[idx] = LASAEdge(other=dst, source=source, score=score, risk=risk)
                    return
            bucket.append(LASAEdge(other=dst, source=source, score=score, risk=risk))

        for item in edges.get("lasa_risk", ()):
            a_low = str(item["a"]).lower().strip()
            b_low = str(item["b"]).lower().strip()
            src_tag = str(item.get("source", "ISMP"))
            score = float(item.get("score", 0.0))
            risk = str(item.get("risk", ""))
            _add_lasa(a_low, b_low, src_tag, score, risk)
            _add_lasa(b_low, a_low, src_tag, score, risk)
        self.lasa_index: Mapping[str, Tuple[LASAEdge, ...]] = MappingProxyType(
            {k: tuple(v) for k, v in lasa_mut.items()}
        )

        # 11. Layman term index: phrase -> (require_context_guard, frozenset[class_id])
        layman_mut: Dict[str, Tuple[bool, FrozenSet[str]]] = {}
        layman_nodes = nodes.get("layman_terms", {})
        layman_classes: Dict[str, Set[str]] = {}
        for phrase, cls_id in edges.get("layman_maps_to_class", ()):
            layman_classes.setdefault(str(phrase).lower().strip(), set()).add(str(cls_id).lower().strip())
        for phrase, meta in layman_nodes.items():
            p_low = str(phrase).lower().strip()
            guard = bool(meta.get("require_context_guard", False))
            layman_mut[p_low] = (guard, frozenset(layman_classes.get(p_low, set())))
        self.layman_index: Mapping[str, Tuple[bool, FrozenSet[str]]] = MappingProxyType(layman_mut)

        # 12-13. Phonetic & load-time pruned trigram blocking indexes (M3)
        phon_mut: Dict[str, Set[str]] = {}
        trig_mut: Dict[str, Set[str]] = {}
        for drug in self.drugs:
            pk = _phonetic_key(drug)
            if pk:
                phon_mut.setdefault(pk, set()).add(drug)
            for tg in _char_trigrams(drug):
                trig_mut.setdefault(tg, set()).add(drug)
        for brand, drug in self.brand_to_drug.items():
            pk = _phonetic_key(brand)
            if pk:
                phon_mut.setdefault(pk, set()).add(drug)
            for tg in _char_trigrams(brand):
                trig_mut.setdefault(tg, set()).add(brand)

        self.phonetic_index: Mapping[str, FrozenSet[str]] = MappingProxyType(
            {k: frozenset(v) for k, v in phon_mut.items()}
        )
        # Prune ultra-dense suffix trigrams once at load time (M3)
        self.trigram_index: Mapping[str, FrozenSet[str]] = MappingProxyType(
            {k: frozenset(v) for k, v in trig_mut.items() if len(v) <= _MAX_TRIGRAM_POSTING}
        )

        # 14. O(1) surface, collapsed, phonetic-respelling & ProductSpec tables (C8, C15, M3, M9, L4)
        surface_mut: Dict[str, str] = {d: d for d in self.drugs}
        for brand, drug in self.brand_to_drug.items():
            surface_mut[brand] = drug
        self._surface_to_canon: Mapping[str, str] = MappingProxyType(surface_mut)

        collapsed_mut: Dict[str, str] = {}
        for surf, canon in surface_mut.items():
            c_key = re.sub(r"[\s-]+", "", surf)
            if c_key and c_key not in collapsed_mut:
                collapsed_mut[c_key] = canon
        self._collapsed_index: Mapping[str, str] = MappingProxyType(collapsed_mut)

        warn_collapsed_mut: Dict[str, str] = {}
        for w_term in self.warning_only_lasa_terms:
            c_key = re.sub(r"[\s-]+", "", w_term)
            if c_key and c_key not in warn_collapsed_mut:
                warn_collapsed_mut[c_key] = w_term
        self._warning_collapsed_index: Mapping[str, str] = MappingProxyType(warn_collapsed_mut)

        all_surfaces = list(surface_mut.keys()) + list(self.warning_only_lasa_terms)
        self._max_surface_tokens: int = max((len(s.split()) for s in all_surfaces), default=1)

        # Immutable caches — warning_only_lasa_terms strictly excluded from all_known_drugs (M9)
        self._all_known_drugs_cache: Tuple[str, ...] = tuple(self.drugs.keys())
        phonetic_lex = {
            drug: str(meta["phonetic"])
            for drug, meta in self.drugs.items()
            if meta.get("phonetic")
        }
        self._phonetic_lexicon_cache: Mapping[str, str] = MappingProxyType(phonetic_lex)
        self._phonetic_to_drug: Mapping[str, str] = MappingProxyType(
            {re.sub(r"[^a-z0-9]+", " ", p.lower()).strip(): d for d, p in phonetic_lex.items() if p.strip()}
        )

        # Precompute formulary-only Tier-2 STT boost variants once at load time (C5, M3)
        ranked_drugs = sorted(
            self.drugs.items(),
            key=lambda kv: (0 if kv[1].get("common_otc") else 1, kv[1].get("dispense_rank", 999), kv[0]),
        )
        boost_variants: List[str] = []
        boost_seen: Set[str] = set()

        def _add_boost_name(raw_name: str) -> None:
            for tok in re.findall(r"[a-zA-Z0-9]+", raw_name):
                if len(tok) < 3:
                    continue
                for form in (tok.lower(), tok.capitalize()):
                    if form not in boost_seen:
                        boost_seen.add(form)
                        boost_variants.append(form)

        # Canonical generic tokens first so every formulary drug fits well within the 500-variant cap
        for drug, _ in ranked_drugs:
            _add_boost_name(drug)
        for drug, _ in ranked_drugs:
            for brand in self.drug_to_brands.get(drug, ()):
                _add_boost_name(brand)
        self._tier2_boost_variants: Tuple[str, ...] = tuple(boost_variants)

        # ProductSpecIndex (C8)
        raw_brand_specs = nodes.get("brand_specs", {})
        self.product_spec_index: ProductSpecIndex = ProductSpecIndex(self, raw_brand_specs)

    @classmethod
    def from_dict(cls, data: dict, validate: bool = True) -> PharmacyKG:
        if validate:
            validate_kg_schema(data)
        return cls(data)

    @classmethod
    def load(cls, path: Optional[Path] = None, validate: bool = True) -> PharmacyKG:
        """Load compiled KG artifact (.json now; .db/.sqlite extension point for retail 20k scale)."""
        kg_path = Path(path) if path is not None else DEFAULT_KG_PATH
        suffix = kg_path.suffix.lower()
        if suffix in (".db", ".sqlite", ".sqlite3"):
            raise NotImplementedError(
                f"SQLite KG snapshot loader for {kg_path.name} is reserved for the retail 20k scale profile."
            )
        raw = json.loads(kg_path.read_text(encoding="utf-8"))
        return cls.from_dict(raw, validate=validate)

    def canonicalize(self, term: str) -> Optional[str]:
        """O(1) lookup resolving a generic or brand name to its canonical formulary drug name."""
        if not term:
            return None
        low = term.lower().strip()
        if low in self.drugs:
            return low
        return self.brand_to_drug.get(low)

    def canonical_ingredient(self, term: str) -> Optional[str]:
        """Progressive release-modifier then non-distinguishing salt stripping (C8, C10)."""
        if not term:
            return None
        low = re.sub(r"\s+", " ", term.lower().strip())
        if not low:
            return None

        if low in _MULTI_SCHEDULE_INGREDIENTS:
            return None

        def _active_moiety(canon_name: str) -> str:
            meta = self.drugs.get(canon_name, _EMPTY_MAPPING)
            explicit_ai = meta.get("active_ingredient")
            if explicit_ai and str(explicit_ai).lower().strip() in self.drugs:
                return str(explicit_ai).lower().strip()
            # Preserve salt-named drugs (e.g. "morphine sulfate"), strip formulation suffix ("oxycodone er" -> "oxycodone")
            for suffix in (" er", " xr", " sr", " xl", " cr", " dr", " ir"):
                if canon_name.endswith(suffix):
                    base = canon_name[: -len(suffix)].strip()
                    if base in self.drugs:
                        return base
            return canon_name

        # 1. Exact formulary / brand match
        direct = self.canonicalize(low)
        if direct:
            return _active_moiety(direct)

        # 2. Strip release and dosage modifiers FIRST (preserves "morphine sulfate" from "morphine sulfate ER")
        stripped = low
        for phrase in sorted(_RELEASE_MOD_ALIASES.keys(), key=len, reverse=True):
            stripped = re.sub(rf"\b{re.escape(phrase)}\b", " ", stripped)
        for df in _DOSAGE_FORM_TOKENS:
            stripped = re.sub(rf"\b{re.escape(df)}\b", " ", stripped)
        stripped = re.sub(r"\s+", " ", stripped).strip(" -/")
        if not stripped:
            return None
        if stripped in _MULTI_SCHEDULE_INGREDIENTS:
            return None
        after_mod = self.canonicalize(stripped)
        if after_mod:
            return _active_moiety(after_mod)

        # 3. Strip non-distinguishing salt counter-ions ONLY on miss (fixes "oxycodone HCl" -> "oxycodone")
        salt_stripped = stripped
        for salt in _NON_DISTINGUISHING_SALTS:
            salt_stripped = re.sub(rf"\b{re.escape(salt)}\b", " ", salt_stripped)
        salt_stripped = re.sub(r"\s+", " ", salt_stripped).strip(" -/")
        if not salt_stripped or salt_stripped in _SALT_COUNTER_IONS:
            return None
        if salt_stripped in _MULTI_SCHEDULE_INGREDIENTS:
            return None
        after_salt = self.canonicalize(salt_stripped)
        if after_salt:
            return _active_moiety(after_salt)
        return None

    def parse_product_spec(
        self,
        surface: str,
        *,
        allow_internal_brand_tokens: bool = False,
        post_window: str = "",
    ) -> Optional[ProductSpec]:
        return self.product_spec_index.parse_product_spec(
            surface,
            allow_internal_brand_tokens=allow_internal_brand_tokens,
            post_window=post_window,
        )

    def compare_product_specs(self, caller_spec: ProductSpec, rx_spec: ProductSpec) -> str:
        return self.product_spec_index.compare_specs(caller_spec, rx_spec)

    def get_schedule_status(self, drug_name: str, strength: Optional[str] = None) -> str:
        """Fail-closed DEA schedule classification returning closed enum or 'UNKNOWN' (never None)."""
        if not drug_name or not str(drug_name).strip():
            return "UNKNOWN"
        low = re.sub(r"\s+", " ", str(drug_name).lower().strip())
        canon = self.canonicalize(low)
        if canon is None:
            ing = self.canonical_ingredient(low)
            if ing is None:
                return "UNKNOWN"
            canon = ing
        meta = self.drugs.get(canon)
        if not meta:
            return "UNKNOWN"
        sched = meta.get("dea_schedule")
        if sched in VALID_DEA_SCHEDULES:
            return str(sched)
        return "UNKNOWN"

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
        collapsed = re.sub(r"[\s-]+", "", clean)
        if collapsed != clean:
            exact_collapsed = self._collapsed_index.get(collapsed)
            if exact_collapsed:
                return "resolved", [exact_collapsed]

        # Step 2: Deterministic priority-ordered blocking (patient Rx + LASA twins first,
        # followed by bounded phonetic bucket or pruned ranked 3-grams via heapq.nlargest)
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
        raw_phonetic_hits = self.phonetic_index.get(pk, ()) if pk else ()
        if raw_phonetic_hits and len(raw_phonetic_hits) <= _MAX_PHONETIC_BUCKET:
            for d in sorted(raw_phonetic_hits):
                if len(ordered_candidates) >= max_candidates:
                    break
                _add_candidate(d)
        elif not raw_phonetic_hits:
            grams = _char_trigrams(clean)
            if grams:
                term_hits: Dict[str, int] = {}
                for tg in grams:
                    for term in self.trigram_index.get(tg, ()):
                        term_hits[term] = term_hits.get(term, 0) + 1
                min_shared = max(2, len(grams) // 3)
                top_terms = heapq.nlargest(
                    10,
                    ((cnt, t) for t, cnt in term_hits.items() if cnt >= min_shared),
                    key=lambda item: (item[0], item[1]),
                )
                for _, term in top_terms:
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
            if patient_canon_set and lasa_neighbors:
                for edge in lasa_neighbors:
                    edge_canon = self.canonicalize(edge.other) or edge.other
                    if edge_canon != best_drug and edge_canon in patient_canon_set:
                        other = edge_canon
                        break
            if other is None and runner_drug and runner_drug != best_drug:
                neighbor_canons = {(self.canonicalize(e.other) or e.other) for e in lasa_neighbors}
                if (best_score - runner_score) < 0.10 or runner_drug in neighbor_canons:
                    other = runner_drug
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
        """Return canonical formulary drug names (warning_only_lasa_terms strictly excluded)."""
        return list(self._all_known_drugs_cache)

    def get_drug_meta(self, drug_name: str) -> Mapping[str, Any]:
        """O(1) read-only drug metadata lookup (canonicalizing brand names automatically)."""
        if not drug_name:
            return _EMPTY_MAPPING
        canon = self.canonicalize(drug_name) or drug_name.lower().strip()
        return self.drugs.get(canon, _EMPTY_MAPPING)

    def get_brands(self, drug_name: str) -> List[str]:
        """O(1) brand list lookup for a canonical or brand drug name."""
        if not drug_name:
            return []
        canon = self.canonicalize(drug_name) or drug_name.lower().strip()
        return list(self.drug_to_brands.get(canon, ()))

    def get_phonetic_lexicon(self) -> Dict[str, str]:
        """Return {drug: phonetic} for all drugs with non-empty phonetic respellings."""
        return dict(self._phonetic_lexicon_cache)

    def _is_pure_reaction_note(self, text: str) -> bool:
        """Return True ONLY when text contains 100% pure MedDRA reaction/severity prose and zero drugs/allergens."""
        clean = re.sub(r"[,;:/()\[\]\-–—]+", " ", (text or "").lower()).strip()
        if not clean:
            return False
        if self.canonicalize(clean) or self.canonical_ingredient(clean):
            return False
        if clean in self.allergy_alias_to_groups or clean in self.warning_only_lasa_terms:
            return False
        tokens = [t for t in clean.split() if t]
        if not tokens:
            return False
        for tok in tokens:
            if tok in self.drugs or tok in self.brand_to_drug or tok in self.warning_only_lasa_terms:
                return False
            if tok in self.allergy_alias_to_groups or tok in _NON_DRUG_ALLERGEN_ALLOWSET:
                return False
            if tok not in _REACTION_VOCAB:
                return False
        return True

    def _resolve_allergen_atom(self, phrase: str) -> Tuple[Optional[str], Optional[str]]:
        """Resolve an allergen atom to (kind, canonical_value).

        kind in {"drug", "allergy_alias", "non_drug", None}.
        Excludes standalone salt counter-ions and warning_only_lasa_terms (fail closed).
        """
        clean = re.sub(r"\s+", " ", (phrase or "").lower().strip())
        if not clean or clean in _SALT_COUNTER_IONS:
            return None, None
        if clean in self.warning_only_lasa_terms:
            return None, None

        canon = self.canonicalize(clean)
        if canon is None and "/" in clean:
            slash_hyphen = re.sub(r"\s*/\s*", "-", clean)
            canon = self.canonicalize(slash_hyphen)
        if canon:
            return "drug", canon

        # Progressive salt/release stripping (never stripping into warning_only terms or salt ions)
        ing = self.canonical_ingredient(clean)
        if ing:
            return "drug", ing

        if clean in self.allergy_alias_to_groups:
            return "allergy_alias", clean

        if clean in _NON_DRUG_ALLERGEN_ALLOWSET:
            return "non_drug", clean

        return None, None

    def evaluate_allergy_profile(self, allergies: Optional[str], target_drug: str) -> AllergyCheckResult:
        """Conservation-of-Semantics chart allergy parser & cross-reactivity evaluator (C11).

        Status priority: conflict > contradictory_profile > incomplete_profile > unresolved_allergen > clear.
        """
        target_raw = (target_drug or "").strip()
        if not target_raw:
            return AllergyCheckResult("clear", None, (), (), ())

        target_low = re.sub(r"\s+", " ", target_raw.lower())
        canon = self.canonicalize(target_low) or self.canonical_ingredient(target_low) or target_low
        ingredients = self.drug_to_ingredients.get(canon, frozenset())
        target_units: Set[str] = {canon} | set(ingredients)
        if canon in self.drugs:
            active_ing = self.canonical_ingredient(canon)
            if active_ing:
                target_units.add(active_ing)

        # Map each AllergyGroup covering target_drug -> via_ingredient (None if direct on canon)
        target_groups: Dict[str, Optional[str]] = {}
        for g in self.drug_to_allergy_groups.get(canon, ()):
            target_groups[g] = None
        for ing in sorted(ingredients):
            for g in self.drug_to_allergy_groups.get(ing, ()):
                if g not in target_groups:
                    target_groups[g] = ing

        if allergies is None or not str(allergies).strip():
            return AllergyCheckResult("incomplete_profile", None, (), (), ())

        stripped_header = _ALLERGY_HEADER_RE.sub("", str(allergies).strip()).strip()
        low_full = stripped_header.lower()
        if low_full in _INCOMPLETE_PROFILE_TOKENS:
            return AllergyCheckResult("incomplete_profile", None, (), (), ())

        top_entries, top_unbalanced = _split_top_level_allergies(stripped_header)
        if not top_entries:
            return AllergyCheckResult("incomplete_profile", None, (), (), ())

        has_unbalanced = top_unbalanced
        saw_nkda = False
        saw_incomplete = False
        saw_contradictory = False
        conflicts: List[AllergyConflict] = []
        unresolved: List[str] = []
        resolved: List[str] = []
        reaction_notes: List[str] = []

        def _check_resolved_conflict(raw_label: str, kind: str, canon_val: str) -> None:
            if kind == "non_drug":
                return
            allergen_canon = canon_val if kind == "drug" else None
            # 1. Symmetric active-ingredient expansion & direct match (salt-ion guarded)
            if allergen_canon:
                allergen_units: Set[str] = {allergen_canon} | set(self.drug_to_ingredients.get(allergen_canon, ()))
                active_ai = self.canonical_ingredient(allergen_canon)
                if active_ai:
                    allergen_units.add(active_ai)
                for u in sorted(allergen_units & target_units):
                    if u in _SALT_COUNTER_IONS:
                        continue
                    conflicts.append(
                        AllergyConflict(
                            allergen_input=raw_label,
                            matched_group="direct_match",
                            target_drug=canon,
                            via_ingredient=(None if u == canon else u),
                        )
                    )
                    return

            # 2. AllergyGroup resolution (with exclude_terms enforcement)
            allergen_groups: Set[str] = set(self.allergy_alias_to_groups.get(canon_val, ()))
            if allergen_canon:
                allergen_groups.update(self.drug_to_allergy_groups.get(allergen_canon, ()))
                for ing in self.drug_to_ingredients.get(allergen_canon, ()):
                    allergen_groups.update(self.drug_to_allergy_groups.get(ing, ()))

            overlap = allergen_groups & set(target_groups.keys())
            for grp in sorted(overlap):
                excludes = self.allergy_group_excludes.get(grp, frozenset())
                if canon in excludes or target_low in excludes:
                    continue
                if any(re.search(rf"\b{re.escape(ex)}\b", canon) for ex in excludes):
                    continue
                conflicts.append(
                    AllergyConflict(
                        allergen_input=raw_label,
                        matched_group=grp,
                        target_drug=canon,
                        via_ingredient=target_groups[grp],
                    )
                )
                return

        def _process_atom(atom_raw: str, *, allow_split: bool = True) -> None:
            nonlocal saw_nkda, saw_incomplete, saw_contradictory
            atom = atom_raw.strip()
            if not atom:
                return
            atom_low = re.sub(r"\s+", " ", atom.lower())
            if atom_low in _NKDA_TOKENS:
                saw_nkda = True
                return
            if atom_low in _INCOMPLETE_PROFILE_TOKENS:
                saw_incomplete = True
                return
            if _NEGATED_ALLERGY_RE.search(atom_low):
                saw_contradictory = True
                return

            kind, val = self._resolve_allergen_atom(atom_low)
            if kind is not None and val is not None:
                resolved.append(val)
                _check_resolved_conflict(atom, kind, val)
                return

            if allow_split:
                # Try ':' or spaced dashes (' - ', ' – ', ' — ') first, preserving hyphenated drugs
                if ":" in atom or re.search(r"\s[-–—]\s", atom):
                    parts = [p.strip() for p in re.split(r":|\s[-–—]\s", atom) if p.strip()]
                    if len(parts) > 1:
                        for idx, part in enumerate(parts):
                            if idx > 0 and self._is_pure_reaction_note(part):
                                reaction_notes.append(part)
                            else:
                                _process_atom(part, allow_split=True)
                        return

                # Try '/' conservation (only discard piece if 100% pure reaction note)
                if "/" in atom:
                    parts = [p.strip() for p in atom.split("/") if p.strip()]
                    if len(parts) > 1:
                        for idx, part in enumerate(parts):
                            if idx > 0 and self._is_pure_reaction_note(part):
                                reaction_notes.append(part)
                            else:
                                _process_atom(part, allow_split=False)
                        return

            unresolved.append(atom)

        for top_entry in top_entries:
            outer, inners, entry_unbal = _peel_brackets(top_entry)
            if entry_unbal:
                has_unbalanced = True
            if outer:
                _process_atom(outer, allow_split=True)
            for inner in inners:
                if not entry_unbal and self._is_pure_reaction_note(inner):
                    reaction_notes.append(inner)
                else:
                    sub_entries, sub_unbal = _split_top_level_allergies(inner)
                    if sub_unbal:
                        has_unbalanced = True
                    for sub in sub_entries:
                        _process_atom(sub, allow_split=True)

        first_conflict = conflicts[0] if conflicts else None
        if first_conflict is not None:
            status = "conflict"
        elif saw_contradictory or (saw_nkda and (resolved or unresolved or reaction_notes or saw_incomplete)):
            status = "contradictory_profile"
        elif saw_incomplete or (not saw_nkda and not resolved and not unresolved):
            status = "incomplete_profile"
        elif has_unbalanced or unresolved:
            status = "unresolved_allergen"
        else:
            status = "clear"

        return AllergyCheckResult(
            status=status,
            conflict=first_conflict,
            unresolved_entries=tuple(unresolved),
            resolved_allergens=tuple(resolved),
            reaction_notes=tuple(reaction_notes),
        )

    def check_allergy_conflict(self, allergies: str, target_drug: str) -> Optional[AllergyConflict]:
        """Backward-compatible allergy conflict helper delegating to evaluate_allergy_profile()."""
        return self.evaluate_allergy_profile(allergies, target_drug).conflict

    def _pair_ddi_edge(self, a: str, b: str) -> Optional[DDIEdge]:
        units_a = {a} | set(self.drug_to_ingredients.get(a, ()))
        units_b = {b} | set(self.drug_to_ingredients.get(b, ()))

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

    def check_interaction(self, drug_a: str, drug_b: str) -> Optional[DDIEdge]:
        """O(1) fail-closed DDI check across drug-drug, mixed drug-class, and class-class edges."""
        a = self.canonicalize(drug_a)
        b = self.canonicalize(drug_b)
        if not a or not b or a == b:
            return None
        return self._pair_ddi_edge(a, b)

    def screen_interactions(self, drugs: Sequence[str]) -> InteractionScreenResult:
        """Exhaustive order-independent multi-pair DDI & duplicate-ingredient screener (C12)."""
        mapped_canons: List[str] = []
        seen_canons: Set[str] = set()
        unmapped: List[str] = []
        seen_unmapped: Set[str] = set()

        for raw in drugs:
            clean = re.sub(r"\s+", " ", (raw or "").strip())
            if not clean:
                continue
            low = clean.lower()
            canon = self.canonicalize(low) or self.canonical_ingredient(low)
            if canon and canon in self.drugs:
                if canon not in seen_canons:
                    seen_canons.add(canon)
                    mapped_canons.append(canon)
            else:
                if low not in seen_unmapped:
                    seen_unmapped.add(low)
                    unmapped.append(low)

        mapped_sorted = sorted(mapped_canons)
        severe: List[DDIEdge] = []
        moderate: List[DDIEdge] = []
        duplicates: List[DuplicateIngredientConflict] = []

        for i, a in enumerate(mapped_sorted):
            units_a = {a} | set(self.drug_to_ingredients.get(a, ()))
            for b in mapped_sorted[i + 1 :]:
                units_b = {b} | set(self.drug_to_ingredients.get(b, ()))
                shared = sorted(units_a & units_b)
                for ing in shared:
                    duplicates.append(
                        DuplicateIngredientConflict(
                            ingredient=ing,
                            drug_a=a,
                            drug_b=b,
                            severity="major",
                            guidance=(
                                f"Both {a} and {b} contain {ing}, creating duplicate-therapy and overdose risk."
                            ),
                        )
                    )
                edge = self._pair_ddi_edge(a, b)
                if edge is not None:
                    if edge.severity in ("contraindicated", "major"):
                        severe.append(edge)
                    else:
                        moderate.append(edge)

        severe.sort(key=lambda e: (-_SEVERITY_RANK.get(e.severity, 0), e.a, e.b))
        moderate.sort(key=lambda e: (e.a, e.b))
        return InteractionScreenResult(
            severe_edges=tuple(severe),
            moderate_edges=tuple(moderate),
            duplicate_ingredients=tuple(duplicates),
            unmapped_drugs=tuple(sorted(unmapped)),
        )

    def is_lasa_pair(self, a: str, b: str) -> bool:
        """O(1) check whether two drug/brand names form a known LASA pair."""
        if not a or not b:
            return False
        a_low, b_low = a.lower().strip(), b.lower().strip()
        if a_low == b_low:
            return False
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
                units = {canon} | set(self.drug_to_ingredients.get(canon, ()))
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
        """Return precomputed, formulary-only Gradium STT boost terms (zero PHI, ~0.001 ms)."""
        del ctx  # Zero patient PHI (Rx/allergies) ever leaves local boundary (C5)
        cap = max(0, int(max_variants))
        return list(self._tier2_boost_variants[:cap])

    def describe_coverage(self) -> dict:
        """Return honest, zero-PHI coverage & pronunciation review summary (L4)."""
        phonetic_counts = {status: 0 for status in sorted(VALID_PHONETIC_STATUSES)}
        for meta in self.drugs.values():
            st = str(meta.get("phonetic_status", "unreviewed"))
            phonetic_counts[st] = phonetic_counts.get(st, 0) + 1
        return {
            "schema_version": self.schema_version,
            "scale_profile": self.scale_profile,
            "version_sha256": self.version_sha256,
            "sources": list(self.sources),
            "counts": {
                "drugs": len(self.drugs),
                "brands": len(self.brands),
                "pharm_classes": len(self.pharm_classes),
                "allergy_groups": len(self.allergy_groups),
                "ddi_edges": self.raw_ddi_count,
                "lasa_edges": self.raw_lasa_count,
                "warning_only_lasa_terms": len(self.warning_only_lasa_terms),
            },
            "phonetic_status_counts": phonetic_counts,
        }
