"""Localize hosts and workloads from time-scoped, typed telemetry."""

import math
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass, replace


RANKING_MODES = ("local", "cohort", "contrast", "corroborated", "family")
MIN_REFERENCE = 5
MIN_OBSERVATION = 3
MIN_COVERAGE = 0.5
SHIFT_THRESHOLD = 1.0


@dataclass(frozen=True)
class Placement:
    pod: str
    service: str
    host: str
    start: float
    stop: float
    source: str
    certainty: str = "observed"


@dataclass(frozen=True)
class Signal:
    kind: str
    entity: str
    family: str
    metric: str
    unit: str
    values: tuple[tuple[float, float], ...]
    source: str
    direction: int = 1
    role: str = "symptom"


@dataclass(frozen=True)
class Incident:
    case_id: str
    anchor: float
    hosts: tuple[str, ...]
    placements: tuple[Placement, ...]
    signals: tuple[Signal, ...]


def _timing(anchor, reference_s, observation_s):
    if not all(math.isfinite(length) and length > 0 for length in (reference_s, observation_s)):
        raise ValueError("Reference and observation durations must be positive and finite.")
    if not math.isfinite(anchor):
        raise ValueError("The incident anchor must be finite.")
    return (anchor - reference_s, anchor), (anchor, anchor + observation_s)


def _coverage(rows, cadence, width):
    if not rows or cadence is None:
        return 0.0
    span = rows[-1][0] - rows[0][0] + cadence
    return min(1.0, span / width, len(rows) * cadence / width)


def _onset(before, after, cadence):
    """Bound onset by the previous baseline observation and sustained crossing."""
    last_normal = next((timestamp for timestamp, z in reversed(before) if z < SHIFT_THRESHOLD), None)
    for (timestamp, z), (next_time, next_z) in zip(after, after[1:]):
        if z < SHIFT_THRESHOLD:
            last_normal = timestamp
            continue
        if next_z >= SHIFT_THRESHOLD and next_time - timestamp <= 2.5 * cadence:
            return [last_normal, timestamp] if last_normal is not None else None
    return None


def signal_shift(signal, anchor, *, reference_s=180, observation_s=90, reference_end=None):
    """Describe a sustained, directed change with native units and coverage."""
    reference, observation = _timing(anchor, reference_s, observation_s)
    if reference_end is not None:
        if not math.isfinite(reference_end) or reference_end > anchor:
            raise ValueError("The reference window must end at or before the incident anchor.")
        reference = (reference_end - reference_s, reference_end)
    if signal.direction not in (-1, 1):
        raise ValueError("Signal direction must be 1 or -1.")
    samples = {}
    conflict = False
    for timestamp, value in signal.values:
        in_window = reference[0] <= timestamp < reference[1] or observation[0] <= timestamp < observation[1]
        if in_window and math.isfinite(value):
            if timestamp in samples and samples[timestamp] != value:
                conflict = True
            samples[timestamp] = value
    sorted_samples = sorted(samples.items())
    before = [(timestamp, value) for timestamp, value in sorted_samples if timestamp < anchor]
    after = [(timestamp, value) for timestamp, value in sorted_samples if timestamp >= anchor]
    gaps = [right[0] - left[0] for group in (before, after) for left, right in zip(group, group[1:])]
    cadence = statistics.median(gaps) if gaps else None
    ref_coverage = _coverage(before, cadence, reference_s)
    obs_coverage = _coverage(after, cadence, observation_s)
    coverage = min(ref_coverage, obs_coverage)
    receipt = {
        "kind": signal.kind, "entity": signal.entity, "family": signal.family,
        "metric": signal.metric, "unit": signal.unit, "source": signal.source,
        "direction": signal.direction, "role": signal.role,
        "reference": list(reference), "observation": list(observation),
        "reference_n": len(before), "observation_n": len(after),
        "cadence_s": cadence, "coverage": coverage,
        "reference_coverage": ref_coverage, "observation_coverage": obs_coverage,
        "reference_median": None, "reference_scale": None, "observation_median": None,
        "effect": None, "shift_z": None, "score": None, "onset": None,
        "status": "insufficient", "reason": None,
    }
    if conflict:
        receipt["reason"] = "conflicting_samples"
        return receipt
    if len(before) < MIN_REFERENCE or len(after) < MIN_OBSERVATION or coverage < MIN_COVERAGE:
        receipt["reason"] = "coverage"
        return receipt
    reference_median = statistics.median(value for _, value in before)
    observation_median = statistics.median(value for _, value in after)
    mad = statistics.median(abs(value - reference_median) for _, value in before)
    scale = max(1.4826 * mad, 0.05 * abs(reference_median), 1e-9)
    effect = signal.direction * (observation_median - reference_median)
    relative_shift = effect / scale
    if not all(math.isfinite(value) for value in (scale, effect, relative_shift)):
        receipt["reason"] = "nonfinite_effect"
        return receipt
    before_z = [(timestamp, signal.direction * (value - reference_median) / scale) for timestamp, value in before]
    after_z = [(timestamp, signal.direction * (value - reference_median) / scale) for timestamp, value in after]
    onset = _onset(before_z, after_z, cadence)
    support = relative_shift >= SHIFT_THRESHOLD and onset is not None
    receipt.update({
        "reference_median": reference_median, "reference_scale": scale,
        "observation_median": observation_median, "effect": effect, "shift_z": relative_shift,
        "score": math.log1p(relative_shift) * coverage if support else 0.0,
        "onset": onset if support else None, "status": "supported" if support else "stable",
    })
    return receipt


def _overlaps(placement, start, stop):
    return placement.start < stop and start < placement.stop


def _signal_placement(signal, placements, anchor, start, stop):
    if signal.kind == "pod":
        candidates = [item for item in placements if item.pod == signal.entity and _overlaps(item, start, stop)]
    elif signal.kind == "service":
        candidates = [item for item in placements if item.service == signal.entity and _overlaps(item, start, stop)]
    else:
        return []
    if len({item.host for item in candidates}) != 1:
        return []
    if signal.kind == "pod" and len(candidates) != 1:
        return []
    # A service aggregate is attributable when every observed replica spans the event on one host.
    if any(not item.start <= anchor < item.stop for item in candidates):
        return []
    return candidates


def _measure(incident, reference_s, observation_s):
    reference, observation = _timing(incident.anchor, reference_s, observation_s)
    measurements = []
    placements = sorted(set(incident.placements), key=lambda p: (
        p.pod, p.service, p.host, p.start, p.stop, p.source, p.certainty,
    ))
    for signal in incident.signals:
        bindings = _signal_placement(signal, placements, incident.anchor, reference[0], observation[1])
        if bindings:
            start = max(item.start for item in bindings)
            stop = min(item.stop for item in bindings)
            signal = replace(signal, values=tuple(row for row in signal.values if start <= row[0] < stop))
        receipt = signal_shift(signal, incident.anchor, reference_s=reference_s, observation_s=observation_s)
        receipt["host"] = signal.entity if signal.kind == "host" else bindings[0].host if bindings else None
        receipt["service"] = signal.entity if signal.kind == "service" else bindings[0].service if bindings else None
        receipt["placements"] = [asdict(item) for item in bindings]
        measurements.append(receipt)
    return measurements


def _comparable_key(row):
    return row["service"], row["family"], row["metric"], row["unit"], row["direction"], row["role"]


def _peer_controls(measurements):
    peers = defaultdict(dict)
    for row in measurements:
        if row["kind"] == "pod" and row["host"] and row["service"] and row["score"] is not None:
            by_host = peers[_comparable_key(row)]
            host = row["host"]
            by_host[host] = max(by_host.get(host, 0.0), row["score"])
    return peers


def _corrected_score(row, peers, mode):
    if mode != "contrast" or row["kind"] != "pod":
        return row["score"], None
    controls = {entity: score for entity, score in peers.get(_comparable_key(row), {}).items()
                if entity != row["host"]}
    if not controls:
        return row["score"], None
    middle = statistics.median(controls.values())
    return max(0.0, row["score"] - middle), {"host_scores": controls, "median": middle}


def _preference(row, name):
    return row["score"] is None, -(row["score"] or 0.0), row[name]


def _rank_entities(measurements, kind, placements):
    rows = {}
    name = "pod" if kind == "pod" else "service"
    for item in placements:
        entity = getattr(item, name)
        rows.setdefault(entity, {name: entity, "score": None, "status": "insufficient", "evidence": []})
    for receipt in measurements:
        if receipt["kind"] == kind:
            entity = receipt["entity"]
        elif kind == "service" and receipt["kind"] == "pod" and receipt["service"] is not None:
            entity = receipt["service"]
        else:
            continue
        row = rows.setdefault(entity, {name: entity, "score": None, "status": "insufficient", "evidence": []})
        row["evidence"].append(receipt)
        if kind == "pod":
            row["host"] = receipt["host"]
            row["service"] = receipt["service"]
        if receipt["role"] != "usage" and receipt["score"] is not None:
            row["score"] = max(row["score"] or 0.0, receipt["score"])
            row["status"] = "observed"
    for row in rows.values():
        if kind == "pod":
            row.setdefault("host", None)
            row.setdefault("service", None)
    return sorted(rows.values(), key=lambda row: _preference(row, name))


def _bounded_support(scores):
    strongest = sorted(scores, reverse=True)[:2]
    if not strongest:
        return None
    return sum(weight * score / (1.0 + score) for weight, score in zip((1.0, 0.5), strongest))


def _rank_hosts(incident, measurements, mode):
    peers = _peer_controls(measurements)
    rows = defaultdict(list)
    for receipt in measurements:
        host = receipt["host"]
        if host is None or receipt["role"] == "usage":
            continue
        evidence = dict(receipt)
        if receipt["score"] is None:
            evidence.update({"contribution": None, "peer_control": None})
        else:
            contribution, control = _corrected_score(receipt, peers, mode)
            evidence.update({"contribution": contribution, "peer_control": control})
        rows[host].append(evidence)
    hosts = set(incident.hosts) | set(rows) | {item.host for item in incident.placements if item.start <= incident.anchor < item.stop}
    profiles = {}
    family_support = defaultdict(dict)
    for host in sorted(hosts):
        direct = []
        by_service = {}
        by_family = defaultdict(dict)
        for evidence in rows[host]:
            contribution = evidence["contribution"]
            if contribution is None:
                continue
            if evidence["kind"] == "host":
                direct.append(contribution)
            elif evidence["service"]:
                service = evidence["service"]
                by_service[service] = max(by_service.get(service, 0.0), contribution)
                if mode == "family":
                    family = by_family[evidence["family"]]
                    family[service] = max(family.get(service, 0.0), contribution)
        for family, services in by_family.items():
            family_support[family][host] = _bounded_support(services.values())
        profiles[host] = (direct, by_service)

    ranking = []
    for host, (direct, by_service) in profiles.items():
        strongest = sorted(by_service.values(), reverse=True)[:3]
        workload = None
        family_details = {}
        if strongest:
            if mode == "family":
                for family, scores in family_support.items():
                    if host not in scores:
                        continue
                    controls = [score for node, score in scores.items() if node != host]
                    median = statistics.median(controls) if len(controls) >= 2 else 0.0
                    family_details[family] = {
                        "score": scores[host], "peer_median": median, "peer_count": len(controls),
                        "contribution": max(0.0, scores[host] - median),
                    }
                workload = max(item["contribution"] for item in family_details.values())
            elif mode == "corroborated":
                workload = _bounded_support(strongest)
            else:
                workload = strongest[0] if mode == "local" else 0.6 * strongest[0] + 0.4 * statistics.mean(strongest)
        host_score = max(direct) if direct else None
        components = [score for score in (host_score, workload) if score is not None]
        final_score = max(components) + 0.25 * min(components) if len(components) == 2 else next(iter(components), None)
        ranking.append({
            "host": host, "score": final_score, "status": "observed" if components else "insufficient",
            "direct_score": host_score, "workload_score": workload,
            "observed_services": len(by_service), "evidence": rows[host],
        })
        if mode == "family":
            ranking[-1]["family_scores"] = family_details
    return sorted(ranking, key=lambda row: _preference(row, "host"))


def localize(incident, *, reference_s=180, observation_s=90, mode="contrast"):
    """Rank candidates using only observations available for this incident."""
    if mode not in RANKING_MODES:
        raise ValueError(f"Unknown dynamic ranking mode {mode!r}.")
    measurements = _measure(incident, reference_s, observation_s)
    placements = [item for item in incident.placements if item.start <= incident.anchor < item.stop]
    return {
        "case_id": incident.case_id, "anchor": incident.anchor, "mode": mode,
        "reference_s": reference_s, "observation_s": observation_s,
        "hosts": _rank_hosts(incident, measurements, mode),
        "pods": _rank_entities(measurements, "pod", placements),
        "services": _rank_entities(measurements, "service", placements),
        "signals": measurements,
    }
