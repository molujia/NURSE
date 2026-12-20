"""Bind exporter measurements to verified Kubernetes node identities."""

from collections import defaultdict
from dataclasses import dataclass, replace
from ipaddress import ip_address
import json
from statistics import median

from .dynamic import Incident, Signal, localize

from .observations import _number


# Utilization and availability provide ranking evidence. PSI measurements
# independently identify resource pressure.
METRICS = {
    "cpu_busy": ("cpu", "%", 1, "symptom"),
    "memory_available": ("memory", "bytes", -1, "symptom"),
    "cpu_pressure": ("cpu", "seconds/s", 1, "pressure"),
    "memory_pressure": ("memory", "seconds/s", 1, "pressure"),
    "io_pressure": ("disk", "seconds/s", 1, "pressure"),
}
PEER_WEIGHTS = (0.0, 0.5, 1.0)
EFFECT_FLOORS = {
    "cpu_busy": 1.0,
    "memory_available": 64 * 1024 * 1024,
    "cpu_pressure": 0.002,
    "memory_pressure": 0.002,
    "io_pressure": 0.002,
}
CENTERED_MEMORY_FLOOR_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class NodeInputs:
    incident: Incident
    reference_s: float
    observation_s: float
    missing: tuple[str, ...]


def _address(instance):
    host, sep, port = instance.rpartition(":")
    if not sep or not port.isdecimal():
        return None
    try:
        return str(ip_address(host.strip("[]")))
    except ValueError:
        return None


def read_nodes(directory, case):
    path = directory / "node-telemetry.json"
    if not path.exists():
        return None
    pack = json.loads(path.read_text(encoding="utf-8"))
    matches = defaultdict(set)
    for row in pack["inventory"]:
        if row.get("node") and row.get("internal_ip"):
            matches[str(ip_address(row["internal_ip"]))].add(row["node"])
    hosts = sorted({node for nodes in matches.values() for node in nodes})
    signals = []
    missing = []
    for metric, (family, unit, direction, role) in METRICS.items():
        by_node = defaultdict(list)
        for row in pack["metrics"].get(metric, ()):
            instance = row.get("metric", {}).get("instance", "")
            nodes = matches.get(_address(instance), set())
            if len(nodes) != 1:
                continue
            by_node[next(iter(nodes))].append((instance, row.get("values", ())))
        for host in hosts:
            series = by_node[host]
            if len(series) != 1:
                missing.append(f"{host}/{metric}")
                continue
            instance, points = series[0]
            values = []
            for pair in points:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    continue
                t, value = map(_number, pair)
                if t is not None and value is not None and case.start <= t < case.stop and value >= 0:
                    values.append((t, value))
            if values:
                signals.append(Signal("host", host, family, metric, unit, tuple(values),
                                      f"node-telemetry.json#{metric}/{instance}", direction, role))
            else:
                missing.append(f"{host}/{metric}")
    return NodeInputs(Incident("node-observations", case.anchor, tuple(hosts), (), tuple(signals)),
                      case.anchor - case.start, case.stop - case.anchor, tuple(sorted(missing)))


def observe_nodes(prepared, *, centered_memory=False):
    if prepared is None:
        return {"hosts": [], "signals": [], "state": "node_telemetry_not_supplied"}
    incident = prepared.incident
    offsets = {}
    if centered_memory:
        for signal in incident.signals:
            if signal.metric == "memory_available":
                before = [value for t, value in signal.values if incident.anchor - prepared.reference_s <= t < incident.anchor]
                if before:
                    offsets[signal.entity] = median(before)
        signals = tuple(
            replace(s, values=tuple((t, value - offsets[s.entity]) for t, value in s.values))
            if s.metric == "memory_available" and s.entity in offsets else s
            for s in incident.signals
        )
        incident = replace(incident, signals=signals)
    result = localize(incident, reference_s=prepared.reference_s, observation_s=prepared.observation_s)
    for receipt in [*result["signals"], *(e for host in result["hosts"] for e in host["evidence"])]:
        if receipt["metric"] == "memory_available" and receipt["entity"] in offsets:
            receipt["reference_centered"] = True
            for field in ("reference_median", "observation_median"):
                if receipt[field] is not None:
                    receipt[field] += offsets[receipt["entity"]]
    return {**result, "state": "observed" if incident.signals else "no_bound_node_signals",
            "missing_series": prepared.missing}


def _effect_floor(row, enabled):
    if not enabled:
        return 0.0
    return CENTERED_MEMORY_FLOOR_BYTES if row.get("reference_centered") else EFFECT_FLOORS[row["metric"]]


def score_nodes(observed, *, peer_weight=0.0, use_effect_floor=False):
    if type(peer_weight) not in (int, float) or peer_weight not in PEER_WEIGHTS:
        raise ValueError("Unknown node peer correction weight.")
    if type(use_effect_floor) is not bool:
        raise ValueError("Expected a boolean physical effect gate.")
    metrics = defaultdict(dict)
    for row in observed["signals"]:
        if row["score"] is not None:
            floor = _effect_floor(row, use_effect_floor)
            metrics[row["metric"]][row["host"]] = row["score"] if row["effect"] >= floor else 0.0
    ranking = []
    for row in observed["hosts"]:
        adjusted = []
        for evidence in row["evidence"]:
            metric = evidence["metric"]
            direct = metrics[metric].get(row["host"])
            if direct is None:
                continue
            peers = [value for host, value in metrics[metric].items() if host != row["host"]]
            common = median(peers) if len(peers) >= 2 else 0.0
            contribution = max(0.0, direct - peer_weight * common)
            adjusted.append({"metric": metric, "direct_score": direct,
                             "minimum_effect": _effect_floor(evidence, use_effect_floor),
                             "peer_median": common, "peer_count": len(peers), "contribution": contribution})
        score = max((e["contribution"] for e in adjusted), default=0.0)
        ranking.append({"node": row["host"], "score": score, "evidence": adjusted})
    ranking.sort(key=lambda item: (-item["score"], item["node"]))
    return [row for row in ranking if row["score"] > 0]
