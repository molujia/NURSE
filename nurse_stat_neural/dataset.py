"""Read RE1-TT telemetry separately from benchmark scoring labels."""

import csv
import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path


DISCOVERY = ((-240, -180), (0, 60))
CONFIRMATION = (((-150, -90), (120, 180)), ((-60, 0), (240, 300)))
PRE_INJECTION_CONTROL = ((-240, -180), (-120, -60))
SUPPORTED_METRICS = frozenset({"cpu", "mem", "disk", "latency"})
SUPPLEMENTARY_METRICS = frozenset({"error", "workload"})
LATENCY_SOURCE_PRIORITY = {"latency": 0, "latency-90": 1, "latency-50": 2}
ALLOWED_WINDOWS = (DISCOVERY, *CONFIRMATION, PRE_INJECTION_CONTROL)


@dataclass(frozen=True)
class CaseRef:
    case_id: str
    anchor: int
    folder: Path


@dataclass
class Telemetry:
    case_id: str
    anchor: int
    series: dict[tuple[str, str], tuple[tuple[int, float], ...]]
    source_columns: dict[tuple[str, str], str] = field(default_factory=dict)

    def window(self, service, metric, bounds):
        begin, end = bounds
        return tuple((t, v) for t, v in self.series.get((service, metric), ())
                     if begin <= t < end)


def inventory(dataset_path: Path) -> tuple[CaseRef, ...]:
    cases = []
    for path in dataset_path.glob("*/*/inject_time.txt"):
        anchor = int(path.read_text(encoding="utf-8").strip())
        case_id = hashlib.sha256(f"re1-tt:{anchor}".encode()).hexdigest()[:16]
        cases.append(CaseRef(case_id, anchor, path.parent))
    cases.sort(key=lambda case: case.anchor)
    if not cases or len({case.anchor for case in cases}) != len(cases):
        raise ValueError("RE1-TT must have unique supplied anchor timestamps")
    return tuple(cases)


def _number(value):
    try:
        parsed = float(value)
    except (ValueError, TypeError):
        return None
    return parsed if math.isfinite(parsed) else None


def _telemetry_columns(fieldnames, profile):
    metrics = SUPPORTED_METRICS
    latency_priority = {}
    if profile == "sre":
        metrics |= SUPPLEMENTARY_METRICS
        latency_priority = LATENCY_SOURCE_PRIORITY
    selected = {}
    for name in fieldnames:
        service, _, source_metric = name.rpartition("_")
        if not service.endswith("-service"):
            continue
        metric = "latency" if source_metric in latency_priority else source_metric
        if metric not in metrics:
            continue
        channel = service, metric
        priority = latency_priority.get(source_metric, 0)
        if channel not in selected or priority < selected[channel][0]:
            selected[channel] = priority, name
    return {channel: name for channel, (_, name) in selected.items()}


def read_telemetry(case: CaseRef, *, profile: str = "sre") -> Telemetry:
    """Load consistent metric sources per incident snapshot."""
    if profile not in ("legacy", "sre"):
        raise ValueError(f"Unknown RE1-TT telemetry profile: {profile!r}")
    conflicting = set()
    with (case.folder / "simple_data.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = _telemetry_columns(reader.fieldnames or (), profile)
        if "time" not in (reader.fieldnames or ()) or not columns:
            raise ValueError("Missing RE1-TT timestamps or supported metric columns")
        observations = {channel: {} for channel in columns}
        for row in reader:
            timestamp = _number(row.get("time"))
            if timestamp is None or not timestamp.is_integer():
                continue
            second = int(timestamp) - case.anchor
            if not -240 <= second < 300:
                continue
            for channel, column in columns.items():
                value = _number(row.get(column))
                if value is None:
                    continue
                values = observations[channel]
                if second in values and values[second] != value:
                    conflicting.add((channel, second))
                values[second] = value
    for channel, second in conflicting:
        observations[channel].pop(second, None)
    return Telemetry(
        case.case_id, case.anchor,
        {channel: tuple(sorted(values.items())) for channel, values in observations.items()},
        source_columns=columns,
    )


def benchmark_label(case: CaseRef) -> tuple[str, str]:
    """Call only from evaluation or archival replay after inference."""
    root, separator, fault = case.folder.parent.name.rpartition("_")
    if not separator or not root or not fault:
        raise ValueError("Expected a RE1-TT injection label")
    return root, fault
