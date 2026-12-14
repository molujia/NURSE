"""Deterministic topic selection for the observation-statistics role."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import isfinite
from pathlib import Path

from .protocol_evidence import load, read_spans


TAILS = ("call_high", "call_low", "false_activation_high", "false_activation_low")
CONTRAST_ARMS = ("treatment", "alternative", "sham")
MATCHED_BLOCKS = 2


@dataclass(frozen=True)
class TopicPolicy:
    topics_per_tail: int = 1
    max_control_arms: int = 24
    min_calls: int = 2
    min_measured_healthy_windows: int = 18
    min_healthy_coverage: float = 0.95

    def __post_init__(self):
        for name in ("topics_per_tail", "max_control_arms", "min_calls",
                     "min_measured_healthy_windows"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not self.min_calls or not self.min_measured_healthy_windows:
            raise ValueError("Expected positive measurement floors")
        if type(self.min_healthy_coverage) not in (int, float) or not 0 < self.min_healthy_coverage <= 1:
            raise ValueError("min_healthy_coverage must be in (0, 1]")


def _operation(client, server):
    if client.operation and client.operation == server.operation:
        return ("grpc", *client.operation)
    route = server.attrs.get("http.route")
    method = server.attrs.get("http.request.method", server.attrs.get("http.method"))
    if isinstance(route, str) and route and isinstance(method, str) and method:
        return ("http", method, route)
    return None


def _read_capture(directory, relative):
    path = (directory / relative).resolve(strict=True)
    path.relative_to(directory)
    return load(path)


def call_inventory(manifest_path):
    """Count uniquely paired calls in complete, comparable healthy captures."""
    directory = manifest_path.resolve().parent
    windows = load(manifest_path)["windows"]
    complete = [row for row in windows if row["golden"] == "healthy" and row["complete"] is True]
    if not complete:
        return {"calls": [], "healthy_trace_windows": 0, "excluded_windows": len(windows)}
    sampling = {Fraction(str(row["sampling_probability"])) for row in complete}
    if len(sampling) != 1 or not 0 < next(iter(sampling)) <= 1:
        raise ValueError("Compare captures from one known sampling regime")
    distinct_ids = {row["id"] for row in complete}
    if len(distinct_ids) != len(complete):
        raise ValueError("A healthy window was listed twice")

    exposure = Fraction()
    inventory = defaultdict(set)
    seen = {}
    previous_end = None
    for row in sorted(complete, key=lambda row: row["start"]):
        lo, hi = row["start"], row["end"]
        if (not isfinite(lo) or not isfinite(hi) or not lo < hi
                or (previous_end is not None and lo < previous_end)):
            raise ValueError("Healthy trace windows must be valid and disjoint")
        previous_end = hi
        exposure += Fraction(str(hi)) - Fraction(str(lo))
        pods = _read_capture(directory, row["pods"])
        spans = {}
        for span in read_spans(_read_capture(directory, row["traces"]), pods):
            if lo <= span.start <= span.end < hi:
                key = (span.trace, span.span)
                previous = seen.setdefault(key, span)
                if previous != span:
                    raise ValueError("Trace records disagree about a span")
                spans[key] = span

        replies = defaultdict(list)
        for span in spans.values():
            if span.kind == 2 and span.parent:
                replies[span.trace, span.parent].append(span)
        for key, span in spans.items():
            if span.kind != 3 or span.failed:
                continue
            peers = [(peer, _operation(span, peer)) for peer in replies.get(key, ())
                     if peer.service != span.service and not peer.failed]
            matched = [(peer, protocol) for peer, protocol in peers if protocol]
            if len(matched) == 1:
                peer, protocol = matched[0]
                inventory[span.service, peer.service, *protocol].add(key)

    return {
        "calls": [
            {"path": list(path), "observed_calls": len(events),
             "exposure_seconds": str(exposure), "sampling_probability": str(next(iter(sampling)))}
            for path, events in sorted(inventory.items())
        ],
        "healthy_trace_windows": len(complete),
        "excluded_windows": len(windows) - len(complete),
    }


def _call_topics(inventory, policy, excluded):
    topics = []
    paths = set()
    for record in inventory["calls"]:
        path = tuple(record["path"])
        if (len(path) < 3 or not all(isinstance(x, str) and x for x in path)
                or path in paths or path[0] == path[1]):
            raise ValueError("Expected distinct, normalized inter-service call paths")
        paths.add(path)
        samples = record["observed_calls"]
        exposure = Fraction(record["exposure_seconds"])
        sampling = Fraction(record["sampling_probability"])
        if type(samples) is not int or samples < 0 or exposure <= 0 or not 0 < sampling <= 1:
            raise ValueError("Invalid call count or exposure")
        topic = {"kind": "call", "path": list(path), "observed_calls": samples,
                 "exposure_seconds": str(exposure), "sampling_probability": str(sampling)}
        if samples < policy.min_calls:
            excluded.append(topic | {"reason": "insufficient_observed_calls"})
            continue
        rate = samples / (exposure * sampling)
        topics.append((rate, path, topic | {"estimated_calls_per_second": str(rate)}))
    # Measurement inputs from distinct sampling regimes are not comparable.
    if len({Fraction(record["sampling_probability"]) for record in inventory["calls"]}) > 1:
        raise ValueError("Call inventory combines sampling regimes")
    return sorted(topics, key=lambda row: (row[0], row[1]))


def _stat_topics(report, policy, excluded):
    topics = []
    states = report["windows"]
    for key, row in sorted(report["checks"].items()):
        counts = Counter(window[key] for window in states.values())
        active, inactive, unknown = (counts.pop(state, 0) for state in ("active", "inactive", "unknown"))
        total = active + inactive + unknown
        if counts or (active, inactive, unknown, total) != tuple(
            row[name] for name in ("active", "inactive", "unknown", "eligible")
        ):
            raise ValueError(f"Healthy-window report disagrees with measured states for {key}")
        measured = active + inactive
        topic = {"kind": "statistic", "statistic": key, "activations": active,
                 "measured_healthy_windows": measured, "eligible_healthy_windows": total}
        if (measured < policy.min_measured_healthy_windows or
                Fraction(measured, total) < Fraction(str(policy.min_healthy_coverage))):
            excluded.append(topic | {"reason": "insufficient_healthy_coverage"})
            continue
        rate = Fraction(active, measured)
        topics.append((rate, (key,), topic | {"false_activation_rate": str(rate)}))
    return sorted(topics, key=lambda row: (row[0], row[1]))


def select_topics(inventory, healthy_report, policy=TopicPolicy()):
    """Allocate complete matched controls to four extremes with one fixed order."""
    excluded = []
    calls = _call_topics(inventory, policy, excluded)
    stats = _stat_topics(healthy_report, policy, excluded)
    buckets = dict(zip(TAILS, (calls[::-1], calls, stats[::-1], stats), strict=True))
    selections = {}
    coverage = {tail: {"eligible": len(rows), "selected": [], "state": "empty" if not rows else "available"}
                for tail, rows in buckets.items()}
    arms = len(CONTRAST_ARMS) * MATCHED_BLOCKS
    reserved = 0
    for _ in range(policy.topics_per_tail):
        for tail, rows in buckets.items():
            selected = coverage[tail]["selected"]
            available = [(key, topic) for _, key, topic in rows if key not in selected]
            if not available:
                continue
            if reserved + arms <= policy.max_control_arms:
                new = next((pair for pair in available if (pair[1]["kind"], pair[0]) not in selections), None)
            else:
                new = None
            chosen = new or next((pair for pair in available if (pair[1]["kind"], pair[0]) in selections), None)
            if chosen is None:
                coverage[tail]["state"] = "budget_exhausted"
                continue
            key, topic = chosen
            identity = (topic["kind"], key)
            if identity not in selections:
                selections[identity] = topic | {"strata": [], "max_control_arms": arms,
                                                "state": "requires_qualified_controls"}
                reserved += arms
            selections[identity]["strata"].append(tail)
            selected.append(key)
            coverage[tail]["state"] = "selected"
    for pair in (TAILS[:2], TAILS[2:]):
        rows = buckets[pair[1]]
        if rows and rows[0][0] == rows[-1][0]:
            for tail in pair:
                coverage[tail]["measured_extrema_equal"] = True
    return {"policy": asdict(policy), "healthy_catalog_sha256": healthy_report["catalog_sha256"],
            "control_arms": list(CONTRAST_ARMS), "matched_blocks": MATCHED_BLOCKS,
            "planned": list(selections.values()),
            "strata": coverage, "excluded": excluded, "reserved_control_arms": reserved}
