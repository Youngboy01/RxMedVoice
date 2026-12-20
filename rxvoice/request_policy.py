"""Local capability and scope checks on original speech, independent of model intent."""
from dataclasses import dataclass
import re

from .nlu_extractor import extract_all_rx_ids, expand_identifier_repetitions


@dataclass(frozen=True)
class Restriction:
    action: str
    message: str


# Compose an action with its object. A dose change is different from label readback.
_CHANGE = re.compile(
    r"\b(?:double|triple|halve|increase|decrease|reduce|raise|lower|adjust|change|skip|"
    r"take (?:an? )?(?:extra|another|more|less|two|three|\d+) (?:\w+ ){0,2}(?:pills?|tablets?|capsules?|doses?))\b"
)
_RELATION = (
    r"(?:wife|husband|partner|spouse|mother|father|mom|dad|child|son|daughter|"
    r"friend|relative|parent|sister|brother|grandmother|grandfather|someone else|him|her|them)"
)
_RECIPIENT = re.compile(
    rf"\b(?:(?:for|on behalf of|belongs to)\s+(?:(?:my|our|his|her|the|a)\s+)?{_RELATION}"
    rf"|(?:my|our)\s+{_RELATION}(?:'s|\s+(?:needs?|wants?|takes?|uses?|has)))\b"
)
_MONTHS = "january february march april may june july august september october november december".split()
_MONTH = "(?:" + "|".join(m[:3] + "(?:" + m[3:] + ")?" for m in _MONTHS) + ")"
_FUTURE = re.compile(
    r"\b(?:tomorrow|later|next (?:week|month)|(?:in|after) (?:\d+|[a-z-]+(?: [a-z-]+)?) (?:hours?|days?|weeks?|months?)|"
    rf"{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?|\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?|"
    r"(?:on |next )?(?:mon|tues|wednes|thurs|fri|satur|sun)day|not (?:today|now)|schedule)\b"
)
_READINESS = re.compile(r"\b(?:ready|prepared|waiting (?:for me|at)|(?:when|what time)\b.{0,36}\b(?:collect|pick up)|available for (?:collection|pick ?up)|pickup time)\b")
_ELIGIBILITY = re.compile(
    r"\b(?:(?:can|may|could|should|must) i |do i (?:have|need) to |am i (?:eligible|able) to )"
    r"(?:refill|renew)\b|\b(?:eligible|due|qualify|allowed)\s+(?:for|to)\b"
)


def _unresolved_recipient(text, kg):
    # A "for" complement can be a product, duration, indication or person.
    # Do not discard unknown complements simply because an Rx ID resolves.
    for tail in re.findall(r"\bfor\s+([^,.;?]+)", text):
        tail = re.sub(r"\b(?:uh+|um+|erm+)\s+", "", tail)
        tail = re.sub(r"^(?:my|the|a|an)\s+", "", tail).strip()
        if extract_all_rx_ids(tail):
            continue
        if re.match(r"(?:me|myself|rx|prescription|medication|refill|pickup|pick up|\d+)\b", tail):
            continue
        if any(tail.startswith(p) for p in kg.layman_index):
            continue
        if not any(kg.canonicalize(" ".join(tail.split()[:n])) for n in range(1, 4)):
            return True
    return False


@dataclass(frozen=True)
class RequestScope:
    """Local evidence independent of the provider's proposed action."""
    recipient: str | None
    timing: str | None
    inquiry: bool

    @classmethod
    def parse(cls, text, kg):
        recipient = _RECIPIENT.search(text)
        unknown = _unresolved_recipient(text, kg)
        timing = None
        for clause in re.split(r"[,.;!?]|\b(?:because|so|but)\b", text):
            date = _FUTURE.search(clause)
            if date and (re.search(r"\b(?:refill|fill|order|renew|schedule|process|submit)\b", clause)
                         or not clause[:date.start()].strip()):
                timing = date.group()
                break
        return cls(recipient.group() if recipient else ("unknown" if unknown else None),
                   timing, bool(_ELIGIBILITY.search(text)))


def assess_request(raw, frame, kg):
    text = " ".join(expand_identifier_repetitions(raw).casefold().split())
    if (re.search(r"\b(?:took|taken|swallowed|injected)\b", text)
            and re.search(r"\b(?:twice|again|multiple times|two times)\b", text)
            and not re.search(r"\b(?:daily|a day|as (?:directed|prescribed)|every day)\b", text)):
        return Restriction("pharmacist_handoff", "I cannot tell if that was an extra dose. Please contact a pharmacist directly now.")
    if frame.quantity_exprs and re.search(r"\b(?:instead of|rather than|switch to)\b", text) and re.search(r"\b(?:take|use|inject)\b", text):
        return Restriction("pharmacist_handoff", "I cannot recommend a dose change. Please contact a pharmacist directly.")
    if _CHANGE.search(text) and not re.search(r"\b(?:refill count|address|phone number)\b", text):
        if re.search(r"\b(?:dose|dosage|take|tablet|pill|medication|strength)\w*\b", text) or frame.target_drugs:
            return Restriction("pharmacist_handoff", "I cannot recommend a dose change. Please contact a pharmacist directly.")
    if _READINESS.search(text) and not re.search(r"\bready to (?:refill|renew|confirm)\b", text):
        return Restriction("pickup_unavailable", "I cannot check pickup readiness or collection times. Please contact the pharmacy directly.")
    if re.search(r"\b(?:side effects?|adverse effects?|what (?:medications|medicines|drugs) (?:am i|do i))\b", text):
        return Restriction("unsupported", "I can check a specific prescription or read its label. Please ask a pharmacist about this question.")
    if frame.intent not in ("refill", "early_inquiry", "unknown", "status"):
        return None
    if frame.speaker_mismatch:
        return None  # The session resolver clears the offer and asks for a replacement.
    scope = RequestScope.parse(text, kg)
    if scope.recipient and (scope.recipient != "unknown" or frame.intent == "refill"):
        return Restriction("clarify_product", "I can only process your own prescription. Please verify the intended recipient with the pharmacy.")
    if frame.intent == "refill" and scope.timing:
        return Restriction("unsupported", "I cannot schedule a future refill. Nothing has been submitted.")
    if scope.inquiry:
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
