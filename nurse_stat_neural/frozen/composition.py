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


def apply_reference_rankings(result, legacy, initial):
    """Preserve the reference precedence in both the final order and its explanation."""
    selected = {arm: choose_evidenced_order(legacy[arm], order, initial)
                for arm, order in result["rankings"].items()}
    output = result | {"rankings": {arm: order for arm, (order, _) in selected.items()}}
    combined_source = selected["both"][1]
    explanation = result.get("explanation")
    if explanation and combined_source in {"calibrated_evidence", "prior_conflict"}:
        explanation = explanation | {
            "resolution": "retain_reference_order",
            "reference_selection": combined_source,
            "summary": "The branches disagree. The combined ranking follows the frozen reference order.",
        }
    if legacy["both"].get("abstention") == "COMPETING_CANDIDATES":
        explanation = (explanation or {
            "status": "reference_competing_candidates",
            "resolution": "retain_reference_order",
            "summary": "The frozen reference recorded competing candidates and retained its reference order.",
        }) | {"reference_abstention": "COMPETING_CANDIDATES"}
    if explanation:
        output["explanation"] = explanation
    return output
