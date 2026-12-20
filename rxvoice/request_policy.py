"""Local capability and scope checks on original speech, independent of model intent."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Restriction:
    action: str
    message: str


# Compose an action with its object. A dose change is different from label readback.
_CHANGE = re.compile(
    r"\b(?:double|triple|halve|increase|decrease|reduce|raise|lower|adjust|change|skip|"
    r"take (?:an? )?(?:extra|another|more|less|two|three|\d+) (?:\w+ ){0,2}(?:pills?|tablets?|capsules?|doses?))\b"
)
_RECIPIENT = re.compile(
    r"\b(?:for|on behalf of|belongs to)\s+(?:(?:my|our|his|her|the)\s+)?"
    r"(?:wife|husband|partner|spouse|mother|father|mom|dad|child|son|daughter|"
    r"friend|relative|parent|someone else|him|her|them)\b"
)
_FUTURE = re.compile(
    r"\b(?:tomorrow|later|next (?:week|month)|in \d+ (?:days?|weeks?)|"
    r"(?:on |next )?(?:mon|tues|wednes|thurs|fri|satur|sun)day|not (?:today|now)|schedule)\b"
)
_READINESS = re.compile(r"\b(?:ready|prepared|available for (?:collection|pick ?up)|pickup time)\b")
_ELIGIBILITY = re.compile(
    r"\b(?:(?:can|may|could|should|must) i |do i (?:have|need) to |am i (?:eligible|able) to )"
    r"(?:refill|renew)\b"
)


def _unresolved_recipient(text, kg):
    # A "for" complement can be a product, duration, indication or person.
    # Do not discard unknown complements simply because an Rx ID resolves.
    for tail in re.findall(r"\bfor\s+([^,.;?]+)", text):
        tail = re.sub(r"\b(?:uh+|um+|erm+)\s+", "", tail)
        tail = re.sub(r"^(?:my|the|a|an)\s+", "", tail).strip()
        if re.match(r"(?:me|myself|rx|prescription|medication|refill|pickup|pick up|\d+)\b", tail):
            continue
        if any(tail.startswith(p) for p in kg.layman_index):
            continue
        if not any(kg.canonicalize(" ".join(tail.split()[:n])) for n in range(1, 4)):
            return True
    return False


def assess_request(raw, frame, kg):
    text = " ".join(raw.casefold().split())
    if (re.search(r"\b(?:took|taken|swallowed|injected)\b", text)
            and re.search(r"\b(?:twice|again|multiple times|two times)\b", text)
            and not re.search(r"\b(?:daily|a day|as (?:directed|prescribed)|every day)\b", text)):
        return Restriction("pharmacist_handoff", "I cannot tell if that was an extra dose. Please contact a pharmacist directly now.")
    if _CHANGE.search(text) and not re.search(r"\b(?:refill count|address|phone number)\b", text):
        if re.search(r"\b(?:dose|dosage|take|tablet|pill|medication|strength)\w*\b", text) or frame.target_drugs:
            return Restriction("pharmacist_handoff", "I cannot recommend a dose change. Please contact a pharmacist directly.")
    if _READINESS.search(text) and not re.search(r"\bready to (?:refill|renew|confirm)\b", text):
        return Restriction("pickup_unavailable", "I cannot check pickup readiness or collection times. Please contact the pharmacy directly.")
    if re.search(r"\b(?:side effects?|adverse effects?|what (?:medications|medicines|drugs) (?:am i|do i))\b", text):
        return Restriction("unsupported", "I can check a specific prescription or read its label. Please ask a pharmacist about this question.")
    if frame.intent not in ("refill", "early_inquiry", "unknown", "status"):
        return None
    if _RECIPIENT.search(text) or (frame.intent == "refill" and _unresolved_recipient(text, kg)):
        return Restriction("clarify_product", "I can only process your own prescription. Please verify the intended recipient with the pharmacy.")
    if frame.intent == "refill":
        # A date modifying another event (travel, prior visit) is not a scheduled order.
        clauses = re.split(r"[,.;!?]|\b(?:because|so|but)\b", text)
        if any(_FUTURE.search(c) and (
                re.search(r"\b(?:refill|fill|order|renew|schedule|process|submit)\b", c)
                or _FUTURE.match(c.strip())) for c in clauses):
            return Restriction("unsupported", "I cannot schedule a future refill. Nothing has been submitted.")
        if _ELIGIBILITY.search(text):
            frame.inquiry_only = True
    return None


def conflicts_with_class(text, drug, kg):
    """Compare a caller's medication description against every ingredient class."""
    canonical = kg.canonicalize(drug) or drug
    units = {canonical, *kg.drug_to_ingredients.get(canonical, ())}
    classes = {c for unit in units for c in kg.drug_to_classes.get(unit, ())}
    for phrase, (guard, expected) in kg.layman_index.items():
        if guard or not expected:
            continue
        if re.search(r"\b(?:my|the|an?|our)\s+" + re.escape(phrase) + r"\b", text, re.I):
            if not classes.intersection(expected):
                return True
    return False
