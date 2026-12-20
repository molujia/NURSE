"""Calibrated statistical initial order for a normalized snapshot."""

from .baseline_inputs import prepare
from .baseline_timing import LocalizationClock
from .composition import expand_order
from .fusion import combined_service_ranking
from .native.nodes import observe_nodes, read_nodes, score_nodes
from .native.observations import read_case
from .native.ranking import measure, score
from .residual import torcl


SERVICE_PROFILE = {"attenuation": 0.25, "transition_weight": 0.5, "dependency_weight": 1.0}
HOST_PROFILE = {"centered_memory": True, "peer_weight": 0.0, "use_effect_floor": True}


def calibrated_initial(directory, scope, eligible):
    """Use the calibrated statistics, with the original observation-time boundaries."""
    context = read_case(directory)
    if scope == "node":
        nodes = read_nodes(directory, context)
        if nodes is None or set(nodes.incident.hosts) != set(eligible):
            raise ValueError("Missing the registered Host observations")
        measured = observe_nodes(nodes, centered_memory=HOST_PROFILE["centered_memory"])
        ranking = score_nodes(measured, peer_weight=HOST_PROFILE["peer_weight"], use_effect_floor=HOST_PROFILE["use_effect_floor"])
        prefix = [row["node"] for row in ranking]
        return expand_order(prefix, eligible) if prefix else list(eligible)

    if scope != "service" or set(context.services) != set(eligible):
        raise ValueError("Missing the registered Service observations")
    measured = measure(context)
    ranked = score(context, measured, **SERVICE_PROFILE)
    statistical = [row["service"] for row in ranked["ranking"]]
    residual, _ = torcl(prepare(directory, completed_spans_only=True), None, LocalizationClock())
    order = combined_service_ranking(statistical, [entity for entity, _ in residual], [])
    return expand_order(order, eligible)
