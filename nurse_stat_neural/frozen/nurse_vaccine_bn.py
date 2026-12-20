"""Compare observed and interventional binary networks on matched trial windows."""

from dataclasses import dataclass
from itertools import product
from math import prod


@dataclass(frozen=True)
class WindowObservation:
    block: str
    phase: str
    # A value is fixed only by a verified intervention receipt for this same window.
    intervention: str | None
    values: dict[str, bool]


def validate_graph(graph):
    available = set()
    for target, parents in graph.items():
        if target in available or len(set(parents)) != len(parents) or not set(parents) <= available:
            raise ValueError("Network graph must be supplied in directed topological order")
        available.add(target)


def fit(graph, windows, *, preserve_interventions):
    """Estimate a CPT per node with a beta(1, 1) prior and independent block counts."""
    validate_graph(graph)
    if any(set(window.values) != set(graph) or window.intervention not in {*graph, None} for window in windows):
        raise ValueError("The shared observation view does not match the registered graph")
    if preserve_interventions:
        if not any(window.intervention for window in windows):
            raise ValueError("CBN fitting requires verified assignments")
    elif any(window.intervention for window in windows):
        raise ValueError("Provide an observational projection to the BN")
    tables = {}
    for target, parents in graph.items():
        counts = {}
        for window in windows:
            if preserve_interventions and window.intervention == target:
                continue
            key = tuple(window.values[parent] for parent in parents)
            row = counts.setdefault(key, {"positive": 0, "total": 0, "blocks": set()})
            row["positive"] += int(window.values[target])
            row["total"] += 1
            row["blocks"].add(window.block)
        tables[target] = {key: {"p": (row["positive"] + 1) / (row["total"] + 2),
                                "windows": row["total"], "blocks": len(row["blocks"])}
                          for key, row in counts.items()}
    return tables


def loggable_tables(graph, tables):
    return {node: {"parents": list(parents), "states": [{"parent_values": list(key), **row}
                                                        for key, row in sorted(tables[node].items())]}
            for node, parents in graph.items()}


def likelihood(graph, tables, values, *, do=None):
    """Use truncated factorization only when the caller supplies a registered do variable."""
    if set(values) != set(graph) or do not in {*graph, None}:
        raise ValueError("Cannot infer from missing signals or an unknown intervention")
    terms = []
    for node, parents in graph.items():
        if node == do:
            continue
        key = tuple(values[parent] for parent in parents)
        row = tables[node].get(key)
        if not row:
            return None
        p = row["p"]
        terms.append(p if values[node] else 1 - p)
    return prod(terms)


def outcome_probability(graph, tables, *, source, target, source_value, intervene, observed=None):
    """Compute a conditional or a do probability, with abstention for unknown CPT rows."""
    if source not in graph or target not in graph or source == target:
        raise ValueError("Expected distinct registered source and outcome variables")
    observed = {} if observed is None else observed
    if not set(observed) <= (set(graph) - {source, target}):
        raise ValueError("Conditioning context must exclude the treatment and outcome")
    free = [node for node in graph if node != source and node not in observed]
    denominator = numerator = 0.0
    for state in product((False, True), repeat=len(free)):
        values = {**observed, **dict(zip(free, state, strict=True))}
        values[source] = source_value
        p = likelihood(graph, tables, values, do=source if intervene else None)
        if p is None:
            return None
        denominator += p
        if values[target]:
            numerator += p
    return numerator / denominator if denominator else None
