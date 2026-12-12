"""
safety_gate.py
Deterministic disfluency cleaner, entity extractor, and clinical safety gate.
Handles:
- Filler/self-correction cleanup ("uh, hydralazine? wait no, hydroxyzine")
- Fuzzy drug name resolution against cached RxNorm ontology
- LASA (Look-Alike, Sound-Alike) disambiguation
- Allergy & expired/zero-refill gates
"""

import difflib
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .knowledge_graph import PharmacyKG, _phonetic_key, bisim_similarity, poca_similarity
from .memory_store import PatientContext, PharmacyMemoryStore


@dataclass
class ExtractedRequest:
    cleaned_text: str
    intent: str  # "refill" | "dosage_info" | "status" | "unknown"
    rx_id: Optional[str]
    drug_name: Optional[str]
    ambiguous_drugs: List[str]


@dataclass
class SafetyDecision:
    action: str  # "refill_confirmed" | "dosage_info" | "status_info" | "lasa_disambiguate" | "blocked_allergy" | "blocked_no_refills" | "blocked_expired" | "not_found"
    response_text: str
    rx_id: Optional[str] = None
    drug_name: Optional[str] = None
    critical_tokens: List[str] = None


_POLITE_IDIOM_RE = re.compile(
    r"[,\.\s]*\b(?:sorry\s+to\s+bother(?:\s+you)?|sorry\s+about\s+that|excuse\s+me)\b[\.\?!]*",
    flags=re.IGNORECASE,
)
_NON_CONTENT_TAIL_RE = re.compile(
    r"^(?:to\s+bother(?:\s+you)?|about\s+that|please|thanks|thank\s+you)[\.\?!\s]*$",
    flags=re.IGNORECASE,
)
_EDIT_MARKER_RE = re.compile(
    r"(?:\?\s*\bno\b"
    r"|\b(?:wait[,\.\?!\s]+no|no[,\.\?!\s]+wait|scratch\s+that|make\s+that|make\s+it|"
    r"let\s+me\s+start\s+over|correction|my\s+bad|oops|i\s+meant?)\b"
    r"|[,;.?!—–-]\s*\b(?:actually|sorry)\b)"
    r"(?=[,\.\?!;—–\-\s]+)",
    flags=re.IGNORECASE,
)
_PREFIX_NEG_RE = re.compile(
    r"\b(?:don'?t|do\s+not|didn'?t|not|never|cancel|stop|hold)\b",
    flags=re.IGNORECASE,
)

_SPOKEN_DIGITS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}


def clean_disfluencies(transcript: str) -> str:
    """Strip fillers, partial-word cutoffs, rough-copy repetitions, and resolve Shriberg self-repairs."""
    text = transcript.strip()
    # 1. Remove polite idioms so "sorry to bother you" never triggers a self-repair wipe
    text = _POLITE_IDIOM_RE.sub(" ", text)
    # 2. Remove filler words
    text = re.sub(r"\b(um+|uh+|er+|ah+)\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\blike,\s*", "", text, flags=re.IGNORECASE)
    # 3. Strip hyphenated partial-word cutoffs (e.g. "hydro- hydroxyzine" -> "hydroxyzine")
    text = re.sub(r"\b[a-zA-Z]{1,6}-\s+(?=[a-zA-Z])", "", text)

    # 4. Collapse 1-to-3 word alphabetic rough-copy repetitions (skipping digits/IDs and spoken digits)
    def _collapse_non_digit_rep(m: re.Match) -> str:
        phrase = m.group(1)
        if any(tok.lower() in _SPOKEN_DIGITS for tok in phrase.split()):
            return m.group(0)
        return phrase

    for _ in range(2):
        text = re.sub(
            r"\b([a-zA-Z]+(?:\s+[a-zA-Z]+){0,2})[\s,-]+\1\b",
            _collapse_non_digit_rep,
            text,
            flags=re.IGNORECASE,
        )
    # 5. Match the last interregnum edit marker (including post-question "? no," and punctuation-gated actually/sorry)
    matches = list(_EDIT_MARKER_RE.finditer(text))
    if matches:
        corrected_tail = re.sub(r"^[,\.\?!;—–\-\s]+", "", text[matches[-1].end() :]).strip()
        if corrected_tail and not _NON_CONTENT_TAIL_RE.match(corrected_tail):
            # Preserve intent cue from prefix before the first edit marker if tail lacks it and prefix is not negated
            if not re.search(r"\b(refill|renew|take|dose|dosage|status|check)\b", corrected_tail, re.I):
                prefix = text[: matches[0].start()]
                if not _PREFIX_NEG_RE.search(prefix):
                    prefix_intent = re.match(r"^(.*?\b(?:refill|renew|check|status|about)\b)", prefix, re.I) or re.match(
                        r"^(.*?\bneed\b)", prefix, re.I
                    )
                else:
                    prefix_intent = None
                if prefix_intent:
                    text = f"{prefix_intent.group(1)} {corrected_tail}"
                else:
                    text = corrected_tail
            else:
                text = corrected_tail
    return re.sub(r"\s+", " ", text).strip()

def _refill_word(count: int) -> str:
    """Return singular or plural refill label for a given count."""
    return "refill" if count == 1 else "refills"


def _normalize_spoken_rx_digits(text: str) -> str:
    """Convert spoken digit words (e.g. 'four zero nine two') and 'dash'/'hyphen'."""
    out = re.sub(r"\b(?:dash|hyphen)\b", "-", text, flags=re.IGNORECASE)
    for word, digit in _SPOKEN_DIGITS.items():
        out = re.sub(rf"\b{word}\b", digit, out, flags=re.IGNORECASE)
    return out


def extract_rx_id(text: str, patient_rx_ids: Optional[List[str]] = None) -> Optional[str]:
    """Extract normalized prescription ID (any prefix like RX-4092, id-234, pid-9274, xyz-2937)."""
    normalized = _normalize_spoken_rx_digits(text)

    # 1. Patient-scoped match first (exact prefix+digits or unique 3-8 digit match not followed by a dose unit)
    if patient_rx_ids:
        compact_digits = re.sub(r"(?<=\d)\s+(?=\d)", "", normalized)
        for rx_id in patient_rx_ids:
            m_id = re.match(r"^([a-zA-Z]+)-?(\d+)$", rx_id.strip())
            if m_id:
                pfx, num = m_id.group(1), m_id.group(2)
                if re.search(rf"\b{re.escape(pfx)}\s*-?\s*{re.escape(num)}\b", compact_digits, re.IGNORECASE):
                    return rx_id
        spoken_nums = [
            n
            for n in re.findall(r"\b(\d{3,8})\b", compact_digits)
            if not re.search(rf"\b{n}\s*(?:mg|mcg|g|ml|milligrams|micrograms|grams|milliliters)\b", compact_digits, re.I)
        ]
        for rx_id in patient_rx_ids:
            rx_num = re.sub(r"\D", "", rx_id)
            if rx_num and rx_num in spoken_nums:
                return rx_id

    # 2. Spoken RX homophones (e.g. "R X dash 4092", "are X-4092", "our ex four oh nine two")
    m = re.search(r"\b(?:r|are|our)\s*-?\s*(?:x|ex)\s*-?\s*(\d[\d\s-]{1,7}\d)\b", normalized, flags=re.IGNORECASE)
    if m:
        digits = re.sub(r"\D", "", m.group(1))
        return f"RX-{digits}"

    # 3. General <2-4 letter prefix>-<3-8 digits> (e.g. "id-234", "pid-9274", "xyz-2937")
    m_gen = re.search(r"\b([a-zA-Z]{2,4})\s*-\s*(\d[\d\s-]{1,7}\d)\b", normalized)
    if m_gen:
        prefix = m_gen.group(1).upper()
        digits = re.sub(r"\D", "", m_gen.group(2))
        return f"{prefix}-{digits}"

    return None


_PSEUDO_NEG_PATTERNS = (
    r"\bdon'?t\s+know\b",
    r"\bdo\s+not\s+know\b",
    r"\bnot\s+sure\b",
    r"\bdon'?t\s+remember\b",
    r"\bdo\s+not\s+remember\b",
    r"\bdon'?t\s+have\b",
    r"\bdo\s+not\s+have\b",
    r"\bdon'?t\s+stop\b",
    r"\bdo\s+not\s+stop\b",
    r"\bno\s+refills?\b",
    r"\bzero\s+refills?\b",
)


def _split_clauses(text: str) -> List[str]:
    parts = re.split(r"[,\.\;\?\!]+|\b(?:but|however|instead|rather|except)\b", text.lower())
    return [p.strip() for p in parts if p.strip()]


def _mask_pseudo_negations(clause: str) -> str:
    out = clause
    for pat in _PSEUDO_NEG_PATTERNS:
        out = re.sub(pat, " ", out, flags=re.IGNORECASE)
    return out


def _clause_has_negation(clause: str) -> bool:
    masked = _mask_pseudo_negations(clause)
    return bool(re.search(r"\b(?:don'?t|do\s+not|not|no|never|won'?t|can'?t|cannot|hold\s+off)\b", masked))


def _filter_negated_drugs(
    text: str,
    all_drugs: List[str],
    kg: Optional[PharmacyKG] = None,
) -> List[str]:
    """In contrastive utterances ('don't refill X, refill Y'), drop drugs appearing only in negated clauses."""
    if len(all_drugs) <= 1:
        return all_drugs
    clauses = [
        re.sub(r"\b([a-zA-Z]{4,})(\d+(?:\.\d+)?)", r"\1 \2", c)
        for c in _split_clauses(text)
    ]
    affirmed_drugs = []
    for d in all_drugs:
        terms = [d.lower()]
        if kg is not None:
            terms.extend(bn.lower() for bn in kg.get_brands(d))
        in_affirmed = any(
            not _clause_has_negation(c) and any(re.search(rf"\b{re.escape(t)}\b", c) for t in terms)
            for c in clauses
        )
        if in_affirmed:
            affirmed_drugs.append(d)
    return affirmed_drugs if affirmed_drugs else all_drugs


def detect_intent(text: str) -> str:
    """Clause-scoped NegEx/ConText + action-polarity intent detection."""
    clauses = _split_clauses(text)
    affirmed = set()
    negated = set()
    double_neg = False

    for clause in clauses:
        masked = _mask_pseudo_negations(clause)
        has_neg = bool(re.search(r"\b(?:don'?t|do\s+not|not|no|never(?!\s*mind)|won'?t|can'?t|cannot|hold\s+off)\b", masked))
        is_cancel_cue = bool(re.search(r"\b(?:cancel|never\s*mind|forget\s+it)\b", masked))
        is_dosage_cue = bool(
            re.search(
                r"\b(?:how\s+many(?!\s+refills?)|how\s+should|can\s+i\s+take|should\s+i|is\s+it\s+(?:safe|okay)|what\s+if|dosage|dose|warning|interaction|interact|side\s+effect|with\s+it|without\s+food|with\s+food)\b",
                masked,
            )
        )
        is_status_cue = bool(
            re.search(
                r"\b(?:status|ready|how\s+many\s+refills?|refills?\s+(?:left|remaining)|"
                r"when\s+(?:is|will|can\s+i\s+pick)|"
                r"(?:can|could|please)\s+(?:you\s+)?check\b|"
                r"check\s+(?:on|the\s+status|my\s+refill|my\s+prescription|if|it|that))\b",
                masked,
            )
        )
        is_refill_cue = bool(re.search(r"\b(?:refill|renew|out\s+of|run\s+out|more\s+of)\b", masked))

        if has_neg and is_cancel_cue:
            double_neg = True
            continue
        if is_dosage_cue:
            affirmed.add("dosage_info")
        if is_status_cue and not (has_neg and not is_dosage_cue):
            affirmed.add("status")
        if is_refill_cue:
            if has_neg:
                negated.add("refill")
            else:
                affirmed.add("refill")
        if is_cancel_cue:
            affirmed.add("cancel")

    if "refill" in negated and not affirmed:
        m_contrast = re.search(r"\b(?:rather|instead)\b[\s,]*(.+)$", text.lower())
        if m_contrast and not _clause_has_negation(m_contrast.group(1)):
            affirmed.add("refill")

    if double_neg and not (affirmed - {"refill"}):
        return "unknown"
    if "dosage_info" in affirmed:
        return "dosage_info"
    if "status" in affirmed:
        return "status"
    if "refill" in affirmed:
        return "refill"
    if "cancel" in affirmed or "refill" in negated:
        return "cancel"
    return "refill" if (extract_rx_id(text) and not negated) else "unknown"


def resolve_drugs(
    text: str,
    known_drugs: List[str],
    brand_to_generic: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[str], List[str]]:
    """
    Find exact, brand-mapped, and fuzzy/POCA drug matches in cleaned text.
    Pre-splits stuck dosage units ('apixaban5mg') and checks up to 4-gram ASR splits ('a pix a ban').
    """
    low = re.sub(r"(?<=[a-zA-Z])(?=\d)", " ", text.lower())
    exact_hits: List[str] = []
    matched_surface_terms: List[str] = []
    remaining_text = low

    if brand_to_generic:
        for brand, generic in brand_to_generic.items():
            if re.search(rf"\b{re.escape(brand)}\b", remaining_text):
                if generic not in exact_hits:
                    exact_hits.append(generic)
                matched_surface_terms.append(brand)
                remaining_text = re.sub(rf"\b{re.escape(brand)}\b", " ", remaining_text)

    for d in sorted(known_drugs, key=len, reverse=True):
        if brand_to_generic and d in brand_to_generic:
            continue
        if re.search(rf"\b{re.escape(d)}\b", remaining_text):
            if d not in exact_hits:
                exact_hits.append(d)
            matched_surface_terms.append(d)
            remaining_text = re.sub(rf"\b{re.escape(d)}\b", " ", remaining_text)

    # Mask exact-hit tokens before running fuzzy matching so a clean LASA drug (e.g. "prednisone")
    # never falsely fuzzy-matches its twin ("prednisolone") from the same word span.
    remaining_drugs = [
        d for d in known_drugs
        if d not in exact_hits and not (brand_to_generic and d in brand_to_generic)
    ]
    fuzzy_hits: List[str] = []
    if remaining_drugs:
        masked_low = low
        for term in matched_surface_terms:
            masked_low = re.sub(rf"\b{re.escape(term)}\b", " ", masked_low)
        words = re.findall(r"[a-zA-Z-]+", masked_low)
        candidates = (
            words
            + [f"{words[i]}{words[i+1]}" for i in range(len(words) - 1)]
            + [f"{words[i]}{words[i+1]}{words[i+2]}" for i in range(len(words) - 2)]
            + [f"{words[i]}{words[i+1]}{words[i+2]}{words[i+3]}" for i in range(len(words) - 3)]
        )
        for drug in remaining_drugs:
            best_score = 0.0
            for token in candidates:
                if len(token) < 5:
                    continue
                score = max(
                    difflib.SequenceMatcher(None, token, drug).ratio(),
                    poca_similarity(token, drug),
                )
                if score > best_score:
                    best_score = score
            if best_score >= 0.78:
                fuzzy_hits.append(drug)

    combined = exact_hits + fuzzy_hits
    if not combined:
        return None, []
    return combined[0], combined


def process_caller_request(
    raw_transcript: str,
    patient_id: str,
    store: PharmacyMemoryStore,
    prior_intent: Optional[str] = None,
) -> Tuple[ExtractedRequest, SafetyDecision]:
    """Run deterministic perception cleanup, memory lookup, safety gates, and state commit."""
    ctx: Optional[PatientContext] = store.get_patient(patient_id)
    if not ctx:
        req = ExtractedRequest(raw_transcript, "unknown", None, None, [])
        return req, SafetyDecision(
            action="not_found",
            response_text="I could not locate your patient profile. Please verify your date of birth with a pharmacist.",
            critical_tokens=[],
        )

    cleaned = clean_disfluencies(raw_transcript)
    patient_rx_ids = [rx["rx_id"] for rx in ctx.prescriptions]
    rx_id = extract_rx_id(cleaned, patient_rx_ids=patient_rx_ids)
    intent = detect_intent(cleaned)
    if intent == "unknown" and prior_intent:
        intent = prior_intent

    kg = store.kg
    known_drugs = kg.all_known_drugs()
    best_drug, all_drugs = resolve_drugs(cleaned, known_drugs, brand_to_generic=kg.brand_to_drug)
    if len(all_drugs) > 1 and intent != "dosage_info":
        all_drugs = _filter_negated_drugs(cleaned, all_drugs, kg=kg)
        best_drug = all_drugs[0] if all_drugs else best_drug
    if not best_drug and not rx_id:
        layman_drug = kg.resolve_layman_drugs(cleaned, [rx["drug_name"] for rx in ctx.prescriptions])
        if layman_drug:
            best_drug = layman_drug
            all_drugs = [layman_drug]

    req = ExtractedRequest(
        cleaned_text=cleaned,
        intent=intent,
        rx_id=rx_id,
        drug_name=best_drug,
        ambiguous_drugs=all_drugs,
    )

    if intent == "cancel":
        return req, SafetyDecision(
            action="cancelled",
            rx_id=rx_id,
            drug_name=best_drug,
            response_text="Understood, I have not processed any refill. Let me know if you need anything else.",
            critical_tokens=[],
        )

    # Gate 1: Multiple conflicting drugs mentioned (LASA confusion or ambiguous refill)
    if len(all_drugs) > 1:
        is_lasa_pair = any(
            kg.is_lasa_pair(d, other)
            for i, d in enumerate(all_drugs)
            for other in all_drugs[i + 1 :]
        )
        if is_lasa_pair or intent == "refill":
            pair_str = " or ".join(all_drugs[:2])
            return req, SafetyDecision(
                action="lasa_disambiguate",
                drug_name=all_drugs[0],
                response_text=(
                    f"To keep your medication safe, please confirm whether you mean {pair_str}. "
                    "You can tell me the prescription number or what condition you take it for."
                ),
                critical_tokens=all_drugs[:2],
            )
        # For dosage/interaction questions (e.g., "take apixaban with ibuprofen"), prioritize the patient's active Rx drug
        active_match = next(
            (d for d in all_drugs if any(rx["drug_name"].lower() == d.lower() for rx in ctx.prescriptions)),
            all_drugs[0],
        )
        best_drug = active_match
        req.drug_name = best_drug

    # Locate matching prescription in pre-loaded patient memory
    matched_rx = None
    if rx_id:
        matched_rx = next((rx for rx in ctx.prescriptions if rx["rx_id"].upper() == rx_id.upper()), None)
    if not matched_rx and best_drug:
        matched_rx = next((rx for rx in ctx.prescriptions if rx["drug_name"].lower() == best_drug.lower()), None)

    # Gate 2: LASA Check — O(1) KG ISMP/POCA edges + dynamic POCA fallback ONLY for OOV drugs
    if not matched_rx and best_drug:
        for twin in kg.get_lasa_neighbors(best_drug):
            twin_rx = next((rx for rx in ctx.prescriptions if rx["drug_name"].lower() == twin.other), None)
            if twin_rx:
                return req, SafetyDecision(
                    action="lasa_disambiguate",
                    drug_name=best_drug,
                    rx_id=twin_rx["rx_id"],
                    response_text=(
                        f"I heard {best_drug}, which sounds similar to {twin.other} {twin_rx['strength']} "
                        f"on your profile. Please confirm which medication you need before I process anything."
                    ),
                    critical_tokens=[best_drug, twin.other, twin_rx["strength"]],
                )
        # Dynamic FDA POCA tripwire ONLY when best_drug is out-of-formulary (not in PharmacyKG)
        if kg.canonicalize(best_drug) is None:
            for rx in ctx.prescriptions:
                if poca_similarity(best_drug, rx["drug_name"]) >= 0.65:
                    return req, SafetyDecision(
                        action="lasa_disambiguate",
                        drug_name=best_drug,
                        rx_id=rx["rx_id"],
                        response_text=(
                            f"I heard {best_drug}, which sounds similar to {rx['drug_name']} {rx['strength']} "
                            f"on your profile. Please confirm which medication you need before I process anything."
                        ),
                        critical_tokens=[best_drug, rx["drug_name"], rx["strength"]],
                    )

    if not matched_rx:
        return req, SafetyDecision(
            action="not_found",
            drug_name=best_drug,
            rx_id=rx_id,
            response_text="I could not find a matching prescription on your profile. Let me connect you to a pharmacist.",
            critical_tokens=[t for t in (best_drug, rx_id) if t],
        )

    drug = matched_rx["drug_name"]
    strength = matched_rx["strength"]
    rx_code = matched_rx["rx_id"]

    # Gate 3: Allergy check via 2-hop PharmacyKG AllergyGroup graph
    allergy_conflict = kg.check_allergy_conflict(ctx.allergies, drug)
    if allergy_conflict:
        matched_allergy = allergy_conflict.allergen_input.lower()
        return req, SafetyDecision(
            action="blocked_allergy",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"Safety alert: your profile lists a {matched_allergy} allergy, which conflicts with {drug} {strength}. "
                "I cannot process this refill. Please speak with your pharmacist."
            ),
            critical_tokens=[drug, strength, matched_allergy],
        )

    # Handle dosage / warning info (fail-closed DDI lookup via PharmacyKG)
    if intent == "dosage_info":
        warning = kg.get_drug_meta(drug).get("warning", "")
        extra_drugs = [d for d in all_drugs if d.lower() != drug.lower()]
        guidance = warning
        if extra_drugs:
            co_drug = extra_drugs[0]
            ddi = kg.check_interaction(drug, co_drug)
            if ddi is not None:
                guidance = f"{warning} {ddi.guidance}".strip() if warning else ddi.guidance
            else:
                fail_closed = (
                    f"I do not have verified interaction data for {drug} with {co_drug}. "
                    "Please check with your pharmacist before taking them together."
                )
                guidance = f"{warning} {fail_closed}".strip() if warning else fail_closed
        return req, SafetyDecision(
            action="dosage_info",
            rx_id=rx_code,
            drug_name=drug,
            response_text=f"For {drug} {strength}, your instructions are: {matched_rx['sig']}. {guidance}".strip(),
            critical_tokens=[drug, strength],
        )

    # Handle status check
    if intent == "status":
        rem = matched_rx["refills_remaining"]
        return req, SafetyDecision(
            action="status_info",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"Prescription {rx_code} for {drug} {strength} is {matched_rx['status']} "
                f"with {rem} {_refill_word(rem)} remaining."
            ),
            critical_tokens=[rx_code, drug, strength, str(rem)],
        )

    if intent != "refill":
        return req, SafetyDecision(
            action="clarify_intent",
            rx_id=rx_code,
            drug_name=drug,
            response_text=(
                f"I found prescription {rx_code} for {drug} {strength}. "
                "Would you like to refill it, check its status, or hear dosage instructions?"
            ),
            critical_tokens=[rx_code, drug, strength],
        )

    # Gate 4: Refill commit (Two-Phase Commit)
    commit = store.commit_refill(patient_id, rx_code)
    if not commit["ok"]:
        reason = commit["reason"]
        if reason == "prescription_expired":
            return req, SafetyDecision(
                action="blocked_expired",
                rx_id=rx_code,
                drug_name=drug,
                response_text=(
                    f"Prescription {rx_code} for {drug} {strength} is expired. "
                    "We will need a new prescription from your doctor."
                ),
                critical_tokens=[rx_code, drug, strength],
            )
        if reason == "no_refills_remaining":
            return req, SafetyDecision(
                action="blocked_no_refills",
                rx_id=rx_code,
                drug_name=drug,
                response_text=(
                    f"Prescription {rx_code} for {drug} {strength} has 0 refills remaining. "
                    "I can send a renewal request to your prescriber."
                ),
                critical_tokens=[rx_code, drug, strength, "0"],
            )
        return req, SafetyDecision(
            action="not_found",
            rx_id=rx_code,
            drug_name=drug,
            response_text="I could not verify the refill update in our system. Please hold for a pharmacist.",
            critical_tokens=[rx_code, drug],
        )

    updated = commit["rx"]
    # Post-turn audit log (off critical path)
    store.write_audit_log_async(patient_id, rx_code, "REFILL_CONFIRMED", f"{drug} {strength}")

    rem = updated["refills_remaining"]
    return req, SafetyDecision(
        action="refill_confirmed",
        rx_id=rx_code,
        drug_name=drug,
        response_text=(
            f"Confirmed. I have refilled prescription {rx_code} for {drug} {strength}, "
            f"{updated['sig']}. You have {rem} {_refill_word(rem)} remaining."
        ),
        critical_tokens=[rx_code, drug, strength, str(rem)],
    )
