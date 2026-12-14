"""Frozen NURSE snapshot localization and replay."""

from pathlib import Path

from .nurse_unified_cbn import CausalProfile
from .nurse_unified_evidence import AttributionRule
from .protocol_evidence import load
from .runtime import EFFECTS, GRAPH, LOG_MARGIN, SIGNAL


PROFILE_PATH = Path(__file__).with_name("profile.json")


def load_profile(path=PROFILE_PATH):
    """Load the qualified protocol rules without fitting or provider calls."""
    return decode_profile(load(path))


def decode_profile(profile):
    attribution, propagation = profile["attribution"], profile["propagation"]
    payload = propagation["tables"]
    if payload.keys() != GRAPH.keys():
        raise ValueError("The frozen graph has different variables")
    graph = {name: tuple(payload[name]["parents"]) for name in GRAPH}
    effects = {name: tuple(labels) for name, labels in propagation["effects"].items()}
    if (graph != GRAPH or propagation["margin"] != LOG_MARGIN
            or attribution["signal"] != SIGNAL or effects != EFFECTS):
        raise ValueError("The profile differs from the frozen runtime contract")
    tables = {
        name: {tuple(state["parent_values"]): {k: v for k, v in state.items() if k != "parent_values"}
               for state in row["states"]}
        for name, row in payload.items()
    }
    rule = AttributionRule(**(attribution | {"qualification_refs": tuple(attribution["qualification_refs"])}))
    return rule, CausalProfile(graph, tables, propagation["sources"], effects, tuple(propagation["references"]))
