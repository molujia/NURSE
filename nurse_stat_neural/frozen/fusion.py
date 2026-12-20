"""Ranking fusion used by the frozen statistical front end."""

from collections import defaultdict


def combined_service_ranking(statistical, early_residual, dependency_evidence):
    """Fuse independent rankings, using typed evidence only for a unique supported backend."""
    weights = defaultdict(float)
    for order in (statistical, early_residual):
        if len(set(order)) != len(order):
            raise ValueError("Expected distinct candidates within each ranking")
        for position, candidate in enumerate(order, 1):
            weights[candidate] += 1 / (1 + position)
    order = sorted(weights, key=lambda name: (-weights[name], name))
    supported = {row["entity"] for row in dependency_evidence}
    if len(supported) == 1:
        target, = supported
        order = [target, *[name for name in order if name != target]]
    return order
