"""Adapt the shared observation pack without using scenario identities."""

from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path

from .dynamic import Signal


RESOURCE_METRICS = {
    "cpu": ("cpu", "cores"), "memory": ("memory", "bytes"),
    "disk_read": ("disk", "bytes/s"), "network_receive": ("network", "bytes/s"),
    "network_transmit": ("network", "bytes/s"),
}
DEPLOYMENT_METRICS = {"unavailable_replicas": ("availability", "replicas")}
SERVICE_METRICS = {
    "valkey_auth_rejection": ("backend_access", "fraction"),
    "valkey_over_capacity_bytes": ("backend_capacity", "bytes"),
}
SERVER_KINDS = {2, "2", "SERVER", "SPAN_KIND_SERVER"}
CLIENT_KINDS = {3, "3", "CLIENT", "SPAN_KIND_CLIENT"}
ERROR_CODES = {2, "2", "ERROR", "STATUS_CODE_ERROR"}
PHASES = ("normal", "incident")


@dataclass(frozen=True)
class Observations:
    start: float
    anchor: float
    stop: float
    step: int
    pods: dict
    metrics: dict
    traces: tuple
    topology: tuple = ((), ())
    reference_end: float | None = None

    @property
    def normal_stop(self):
        return self.anchor if self.reference_end is None else self.reference_end

    @property
    def services(self):
        return frozenset(row["service"] for phase in self.pods.values() for row in phase.values()
                         if isinstance(row.get("service"), str) and row["service"])


def _json(directory, filename, fallback=None):
    path = directory / filename
    if fallback is not None and not path.is_file():
        return fallback
    return json.loads(path.read_text(encoding="utf-8"))


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def read_case(directory):
    directory = Path(directory)
    window = _json(directory, "window.json")
    start, anchor, stop = (_number(window[key]) for key in ("normal_start", "alarm", "end"))
    normal_stop = _number(window.get("normal_end", anchor))
    step = window["metric_step"]
    if None in (start, normal_stop, anchor, stop) or not start < normal_stop <= anchor < stop:
        raise ValueError("Invalid normal or alarm window.")
    if type(step) is not int or step <= 0:
        raise ValueError("Invalid alarm window or sampling step.")
    pods = {phase: _json(directory, f"{phase}-pods.json", {}) for phase in PHASES}
    traces = tuple(_json(directory, f"{phase}-jaeger.json", []) for phase in PHASES)
    topology = tuple(_json(directory, f"{phase}-topology.json", []) for phase in PHASES)
    return Observations(start, anchor, stop, step, pods, _json(directory, "metrics.json", {}),
                        traces, topology, normal_stop)


def _pod_bindings(case):
    first, second = (case.pods[phase] for phase in PHASES)
    bindings = {}
    for pod in sorted(first.keys() & second.keys()):
        old, new = first[pod], second[pod]
        uid = old.get("uid")
        if uid and uid == new.get("uid") and old.get("service") == new.get("service") in case.services:
            bindings[pod] = old["service"]
    return bindings


def metric_signals(case):
    bindings = _pod_bindings(case)
    services = case.services
    descriptors = (
        ("pod", "usage", RESOURCE_METRICS),
        ("deployment", "symptom", DEPLOYMENT_METRICS),
        ("service", "constraint", SERVICE_METRICS),
    )
    for level, role, metrics in descriptors:
        yield from _bound_metric_signals(case, level, role, metrics, bindings, services)


def _bound_metric_signals(case, level, role, metrics, bindings, services):
    for name, (family, unit) in metrics.items():
        for row in case.metrics.get(name, ()):
            labels = row.get("metric", {})
            entity = labels.get(level)
            service = bindings.get(entity) if level == "pod" else entity
            if service not in services:
                continue
            points = []
            for pair in row.get("values", ()):
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    continue
                t, value = map(_number, pair)
                if t is not None and value is not None and case.start <= t < case.stop and value >= 0:
                    points.append((t, value))
            if points:
                label = json.dumps(labels, sort_keys=True, separators=(",", ":"))
                yield Signal(level, entity, family, name, unit, tuple(points), f"metrics.json#{name}:{label}",
                             1, role), service


def _attrs(row):
    return {attribute["key"]: next(iter(attribute.get("value", {}).values()), None)
            for attribute in row.get("attributes", ()) if "key" in attribute}


def _span_error(span, *, client=False):
    if (span.get("status") or {}).get("code") in ERROR_CODES:
        return True
    attrs = _attrs(span)
    code = _number(attrs.get("http.response.status_code", attrs.get("http.status_code")))
    grpc = _number(attrs.get("rpc.grpc.status_code"))
    return (code is not None and 500 <= code < 600) or (client and grpc is not None and grpc > 0)


def _destination(span, services):
    attrs = _attrs(span)
    names = set()
    for field in ("server.address", "net.peer.name", "peer.service"):
        value = attrs.get(field)
        if not isinstance(value, str):
            continue
        if value in services:
            names.add(value)
        elif ".svc" in value and value.split(".", 1)[0] in services:
            names.add(value.split(".", 1)[0])
    return names.pop() if len(names) == 1 else None


def _span_time(span, edge):
    try:
        return int(span[f"{edge}TimeUnixNano"])
    except (TypeError, KeyError, ValueError):
        return None


def _selector_matches(selector, labels):
    if any(labels.get(key) != value for key, value in (selector.get("matchLabels") or {}).items()):
        return False
    for term in selector.get("matchExpressions") or ():
        key, op = term["key"], term["operator"]
        value, options = labels.get(key), term.get("values") or ()
        matches = {"In": value in options, "NotIn": value not in options,
                   "Exists": key in labels, "DoesNotExist": key not in labels}
        if not matches.get(op, False):
            return False
    return True


def denied_endpoints(endpoint_pods, pod_labels, ingress):
    """Summarize unconditional ingress denials under additive Kubernetes policies."""
    result = {}
    for service, endpoints in endpoint_pods.items():
        if not endpoints or not all(pod in pod_labels for pod in endpoints):
            continue
        denied = 0
        blockers = set()
        for pod in endpoints:
            matching = [(name, spec) for name, spec in ingress
                        if _selector_matches(spec["podSelector"], pod_labels[pod])]
            if matching and not any(spec.get("ingress") for _, spec in matching):
                denied += 1
                blockers.update(name for name, _ in matching)
        result[service] = {"ready_pods": len(endpoints), "denied_pods": denied,
                           "policy_names": sorted(blockers)}
    return result


def routing_signals(case, dependencies):
    destination_series = defaultdict(list)
    local_series = defaultdict(list)
    services = case.services
    for phase, samples in zip(PHASES, case.topology):
        lo, hi = (case.start, case.normal_stop) if phase == "normal" else (case.anchor, case.stop)
        for row in samples:
            time = row["time"]
            if not lo <= time < hi:
                continue
            for target, state in row.get("endpoint_ingress", {}).items():
                if target in services and state["ready_pods"] > 0:
                    destination_series[target].append((time, state["denied_pods"] / state["ready_pods"]))
            for caller, target in dependencies:
                policy = row["policies"].get(target)
                callers = row["caller_nodes"].get(caller, ())
                endpoints = set(row["endpoint_nodes"].get(target, ()))
                if not (callers and endpoints and policy in {"Cluster", "Local"}):
                    continue
                unreachable = sum(node not in endpoints for node in callers) if policy == "Local" else 0
                local_series[caller, target].append((time, unreachable / len(callers)))
    for (caller, target), points in local_series.items():
        yield Signal("service", target, "routing_availability", "unreachable_caller_fraction", "fraction",
                     tuple(points), f"normal/incident-topology.json#{caller}->{target}", 1, "constraint")
    for target, points in destination_series.items():
        yield Signal("service", target, "routing_availability", "denied_ingress_fraction", "fraction",
                     tuple(points), f"normal/incident-topology.json#endpoint_ingress/{target}", 1, "constraint")


def trace_signals(case):
    buckets = defaultdict(list)
    client_buckets = defaultdict(list)
    owners = {}
    links = set()
    services = case.services
    for phase, trace in zip(PHASES, case.traces):
        lo, hi = (case.start, case.normal_stop) if phase == "normal" else (case.anchor, case.stop)
        for resource in trace:
            attrs = _attrs(resource.get("resource", {}))
            pod = case.pods[phase].get(attrs.get("k8s.pod.name"), {})
            if pod.get("uid") and attrs.get("k8s.pod.uid") not in (None, pod["uid"]):
                pod = {}
            service = pod.get("service") or attrs.get("k8s.deployment.name") or attrs.get("service.name")
            if service not in services:
                continue
            for scope in resource.get("scopeSpans", ()):
                for span in scope.get("spans", ()):
                    start, end = (_span_time(span, edge) for edge in ("start", "end"))
                    trace_id, span_id = span.get("traceId"), span.get("spanId")
                    if not trace_id or not span_id or start is None or end is None or not lo <= start / 1e9 <= end / 1e9 < hi:
                        continue
                    key = phase, trace_id, span_id
                    if key in owners:
                        continue
                    owners[key] = service
                    parent = span.get("parentSpanId")
                    if phase == "normal" and parent:
                        links.add((key, (phase, trace_id, parent)))
                    left = case.anchor + math.floor((end / 1e9 - case.anchor) / case.step) * case.step
                    if not lo <= left or left + case.step > hi:
                        continue
                    if span.get("kind") in SERVER_KINDS:
                        buckets[service, left].append(((end - start) / 1e6, _span_error(span)))
                    if span.get("kind") in CLIENT_KINDS:
                        target = _destination(span, services)
                        if target and service != target:
                            client_buckets[service, target, left].append(_span_error(span, client=True))
    series = defaultdict(list)
    for (service, time), spans in sorted(buckets.items()):
        if len(spans) < 3:
            continue
        latencies = sorted(latency for latency, _ in spans)
        series[service, "trace_latency_p90"].append((time, latencies[math.ceil(0.9 * len(spans)) - 1]))
        series[service, "trace_error_ratio"].append((time, sum(error for _, error in spans) / len(spans)))
    signals = tuple(Signal("service", service, name, name, "ms" if name.endswith("p90") else "fraction",
                           tuple(values), f"normal/incident-jaeger.json#{service}/server",
                           1, "symptom") for (service, name), values in sorted(series.items()))
    client_series = defaultdict(list)
    for (caller, target, time), observations in sorted(client_buckets.items()):
        if len(observations) >= 3:
            client_series[caller, target].append((time, sum(observations) / len(observations)))
    dependency_signals = tuple(
        Signal("service", target, "trace_error_ratio", "trace_dependency_error_ratio", "fraction", tuple(values),
               f"normal/incident-jaeger.json#{caller}->{target}/client", 1, "dependency")
        for (caller, target), values in sorted(client_series.items())
    )
    edges = {(owners[parent], owners[child]) for child, parent in links
             if parent in owners and owners[parent] != owners[child]}
    return signals + dependency_signals, tuple(sorted(edges))
