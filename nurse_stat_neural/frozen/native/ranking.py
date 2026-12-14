"""Compute traceable service support from persistent local shifts."""

from collections import defaultdict
import math
from statistics import quantiles

from .dynamic import signal_shift

from .observations import metric_signals, routing_signals, trace_signals


ATTENUATIONS = (0.0, 0.25, 0.5, 0.75)
TRANSITION_WEIGHTS = (0.0, 0.5, 1.0)
DEPENDENCY_WEIGHTS = (0.0, 1.0)


def _transition_support(case, measures, dependencies):
    placements = {}
    for phase in ("normal", "incident"):
        by_service = defaultdict(set)
        for pod in case.pods[phase].values():
            if pod.get("service") and pod.get("uid"):
                by_service[pod["service"]].add(pod["uid"])
        placements[phase] = by_service
    traces = {r["service"]: r for r in measures if r["metric"] == "trace_error_ratio"}
    callers = defaultdict(set)
    for caller, callee in dependencies:
        if (callee, caller) not in dependencies:
            callers[callee].add(caller)
    for service, previous in sorted(placements["normal"].items()):
        current = placements["incident"].get(service, set())
        trace = traces.get(service)
        if previous & current or trace is None or trace["reference_n"] < 5:
            continue
        if trace["status"] != "supported" and trace["observation_n"] >= trace["reference_n"] / 2:
            continue
        symptoms = [traces[caller] for caller in callers[service]
                    if caller in traces and traces[caller]["status"] == "supported"]
        if symptoms:
            yield service, {
                "before_pod_count": len(previous), "after_pod_count": len(current),
                "before_pod_uids": sorted(previous), "after_pod_uids": sorted(current),
                "target_trace": trace, "caller_error_receipts": sorted(symptoms, key=lambda row: row["service"]),
                "source": "normal/incident-pods.json and normal/incident-jaeger.json",
            }


def measure(case):
    trace, dependencies = trace_signals(case)
    measures = []
    dependency_routing = routing_signals(case, dependencies)
    candidates = (*metric_signals(case), *((signal, signal.entity) for signal in (*trace, *dependency_routing)))
    for signal, service in candidates:
        receipt = signal_shift(signal, case.anchor, reference_s=case.normal_stop - case.start,
                               reference_end=case.normal_stop, observation_s=case.stop - case.anchor)
        measures.append({"service": service, **receipt})
    return measures, dependencies


def score(case, measured, *, attenuation=0.0, transition_weight=0.0, dependency_weight=0.0):
    if type(attenuation) not in (float, int) or attenuation not in ATTENUATIONS:
        raise ValueError("Unknown caller attenuation.")
    if type(transition_weight) not in (float, int) or transition_weight not in TRANSITION_WEIGHTS:
        raise ValueError("Unknown transition weight.")
    if type(dependency_weight) not in (float, int) or dependency_weight not in DEPENDENCY_WEIGHTS:
        raise ValueError("Unknown dependency weight.")
    measures, dependencies = measured
    scales = defaultdict(dict)
    for row in measures:
        if row["role"] == "dependency" and not dependency_weight:
            continue
        score = row["score"]
        if score is not None and row["status"] != "insufficient":
            family, service = row["family"], row["service"]
            scales[family][service] = max(scales[family].get(service, 0.0), score)
    normalization = {
        family: max(1.0, quantiles(values.values(), method="inclusive")[2]) if len(values) > 1 else 1.0
        for family, values in scales.items()
    }
    by_family = {}
    for row in measures:
        if not row["score"] or (row["role"] == "dependency" and not dependency_weight):
            continue
        contribution = math.log1p(row["score"] / normalization[row["family"]])
        if row["role"] == "usage":
            contribution *= 0.5
        elif row["role"] == "dependency":
            contribution *= dependency_weight
        key = row["service"], row["family"]
        incumbent = by_family.get(key)
        if incumbent is None or contribution > incumbent["value"]:
            by_family[key] = {"value": contribution, "evidence": row}
    by_service = defaultdict(list)
    for (service, _), entry in by_family.items():
        by_service[service].append(entry)
    ranking = []
    for service, entries in by_service.items():
        strongest = sorted(entries, key=lambda entry: (-entry["value"], entry["evidence"]["family"]))[:2]
        score = math.fsum(entry["value"] for entry in strongest)
        ranking.append({"service": service, "score": score, "local_score": score, "contributions": strongest})
    rows = {row["service"]: row for row in ranking}
    if transition_weight:
        for service, evidence in _transition_support(case, measures, dependencies):
            row = rows.setdefault(service, {"service": service, "score": 0.0,
                                           "local_score": 0.0, "contributions": []})
            contribution = transition_weight * max(math.log1p(part["score"])
                                                   for part in evidence["caller_error_receipts"])
            row["score"] += contribution
            row["transition_support"] = {"contribution": contribution, **evidence}
    if attenuation:
        edge_set = set(dependencies)
        by_caller = defaultdict(list)
        for caller, callee in dependencies:
            if (callee, caller) not in edge_set:
                by_caller[caller].append(callee)
        for name, row in rows.items():
            if "transition_support" in row or any(part["evidence"]["role"] == "usage"
                                                  for part in row["contributions"]):
                continue
            families = {part["evidence"]["family"] for part in row["contributions"]}
            corroborated = []
            for dep in by_caller[name]:
                downstream = rows.get(dep)
                if downstream is not None and any(p["evidence"]["family"] in families
                                                  for p in downstream["contributions"]):
                    corroborated.append(dep)
            if corroborated:
                row["score"] = (1 - attenuation) * row["local_score"]
                row["caller_attenuation"] = {"fraction": attenuation, "observed_callees": corroborated}
    ranking = list(rows.values())
    ranking.sort(key=lambda row: (-row["score"], row["service"]))
    return {"ranking": ranking, "measurements": measures, "normal_call_edges": dependencies,
            "window": (case.start, case.anchor, case.stop), "metric_step": case.step,
            "caller_attenuation": attenuation, "transition_weight": transition_weight,
            "dependency_weight": dependency_weight}


def diagnose(case, **settings):
    return score(case, measure(case), **settings)
