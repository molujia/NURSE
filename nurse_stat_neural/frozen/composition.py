"""Preserve candidate membership and prioritize supported reference rankings."""


def expand_order(prefix, inventory):
    """Retain all calibrated ranks and append only their previously omitted candidates."""
    eligible = set(inventory)
    if (not prefix or len(prefix) != len(set(prefix)) or len(inventory) != len(eligible)
            or not set(prefix) <= eligible):
        raise ValueError("The calibrated order differs from the registered candidate inventory")
    seen = set(prefix)
    return [*prefix, *(candidate for candidate in inventory if candidate not in seen)]


def choose_evidenced_order(legacy, qualified, initial):
    """Keep one ordering in any arm, with no double credit for overlapping telemetry."""
    previous = expand_order(legacy["ranking"], initial)
    if legacy.get("abstention"):
        return previous, "prior_conflict"
    if legacy["contributions"]:
        return previous, "calibrated_evidence"
    if tuple(initial) != qualified:
        return list(qualified), "additional_verified_evidence"
    return previous, "no_rule_applied"
