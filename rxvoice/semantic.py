"""Compact semantic contract for synthetic voice trials."""
def options(*values):
    return dict(type="string", enum=list(values))


def schema(intents, escalations):
    text = dict(type="string")
    strings = dict(type="array", items=text)
    item = dict(name=text, dose=text, role=options("target", "excluded", "partner", "unnamed"))
    fields = dict(request_words=text, intent=options(*sorted(intents | {"early_inquiry", "past"})),
                  items=dict(type="array", items=dict(type="object", properties=item,
                             required=list(item), additionalProperties=False)),
                  rx=strings, form=options("none", "modifier", "unresolved", "change"),
                  escalation=options(*sorted(escalations)), uncertain=dict(type="boolean"))
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


PROMPT = """Extract only. request_words: quote explicit refill request now, else empty. Current supply request=refill even after history. Only timing questions=early_inquiry. Remaining refills=status. History alone=past. Distinguish cancellation from stopping therapy. Per product copy name verbatim, final numeric dose+unit, empty if absent. Include unnamed forms, exclude retractions. rx=all current RX IDs. Flag unsure identity/dose. Escalate emergencies, reactions and handoff."""


def unpack(result):
    """Convert per-product evidence without assigning one drug's strength to another."""
    items = result["items"]
    targets = [x for x in items if x["role"] == "target"]
    ambiguous = any(x["role"] == "unnamed" or (x["role"] == "target" and not x["name"]) for x in items)
    role = result["form"]
    if ambiguous:
        role = "additional" if targets else "unresolved"
    return dict(result, names=[x["name"] for x in targets],
                strength=targets[0]["dose"] if len(targets) == 1 else "",
                negated=[x["name"] for x in items if x["role"] == "excluded"],
                other=[x["name"] for x in items if x["role"] == "partner"],
                form=role)

