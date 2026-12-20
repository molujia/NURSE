"""Common empty RCL profile for normalized benchmark observations."""

from collections import defaultdict
from dataclasses import dataclass
from math import ceil, isfinite
from statistics import median
from types import SimpleNamespace

import numpy as np
from .native.ranking import score as statistical_score
from .native.dynamic import Signal, signal_shift

from .residual import torcl
from .baseline_timing import LocalizationClock
from .fusion import combined_service_ranking


BIN_SECONDS = 15
MODALITIES = ("metrics", "logs", "traces")


@dataclass(frozen=True, order=True)
class Feature:
    modality: str
    name: str
    family: str
    unit: str
    direction: int
    role: str


@dataclass(frozen=True)
class Observations:
    candidates: tuple[str, ...]
    normal_start: float
    normal_end: float
    anchor: float
    end: float
    series: tuple[tuple[str, Feature, tuple[tuple[float, float], ...]], ...]


def bin_samples(case):
    names = case.candidates
    if not names or tuple(sorted(set(names))) != names or any(not name for name in names):
        raise ValueError("Expected a sorted unique candidate inventory")
    bounds = (case.normal_start, case.normal_end, case.anchor, case.end)
    if not all(isfinite(t) for t in bounds) or not bounds[0] < bounds[1] <= bounds[2] < bounds[3]:
        raise ValueError("Inconsistent normal and incident bounds")
    buckets = defaultdict(list)
    for owner, feature, points in case.series:
        if owner not in names or feature.modality not in MODALITIES or feature.direction not in (-1, 1):
            raise ValueError("Invalid series owner or descriptor")
        for instant, value in points:
            if not isfinite(instant) or not isfinite(value):
                raise ValueError("Missing observations must be represented by an absent sample")
            if bounds[0] <= instant < bounds[1]:
                start, phase = bounds[0], "normal"
            elif bounds[2] <= instant < bounds[3]:
                start, phase = bounds[2], "incident"
            else:
                continue
            offset = int((instant - start) // BIN_SECONDS)
            buckets[owner, feature, phase, offset].append(value)
    return {key: median(values) for key, values in buckets.items()}


def initial_ranking(case):
    """Use identical signal extraction, residual fusion, and ties for every entity."""
    cells = bin_samples(case)
    names = case.candidates
    by_phase = {"normal": case.normal_start, "incident": case.anchor}
    lengths = {"normal": ceil((case.normal_end - case.normal_start) / BIN_SECONDS),
               "incident": ceil((case.end - case.anchor) / BIN_SECONDS)}
    features = {mode: sorted({feature for _, feature, _, _ in cells if feature.modality == mode})
                for mode in MODALITIES}
    indices = {feature: index for group in features.values() for index, feature in enumerate(group)}
    by_owner = {owner: index for index, owner in enumerate(names)}
    frames = {phase: {mode: np.full((n, len(names), len(features[mode])), np.nan) for mode in MODALITIES}
              for phase, n in lengths.items()}
    signals = defaultdict(list)
    for (owner, feature, phase, offset), value in sorted(cells.items()):
        frames[phase][feature.modality][offset, by_owner[owner], indices[feature]] = value
        signals[owner, feature].append((by_phase[phase] + offset * BIN_SECONDS, value))

    measures = []
    for (owner, feature), points in signals.items():
        signal = Signal("candidate", owner, feature.family, feature.name, feature.unit, tuple(points),
                        feature.modality, feature.direction, feature.role)
        receipt = signal_shift(signal, case.anchor, reference_s=case.normal_end - case.normal_start,
                               reference_end=case.normal_end, observation_s=case.end - case.anchor)
        measures.append({"service": owner, **receipt})

    envelope = SimpleNamespace(start=case.normal_start, stop=case.end, anchor=case.anchor, step=BIN_SECONDS)
    scored = statistical_score(envelope, (measures, ()), attenuation=0.0,
                               dependency_weight=0.0, transition_weight=0.0)
    statistical = [row["service"] for row in scored["ranking"]]
    counts = {phase: {mode: int(np.isfinite(block).sum()) for mode, block in groups.items()}
              for phase, groups in frames.items()}

    # Use healthy scaling for comparable residuals. A feature absent in either
    # phase contributes no residual. Individual missing cells stay neutral.
    residual_frames = {phase: {mode: np.zeros_like(block) for mode, block in groups.items()}
                       for phase, groups in frames.items()}
    for receipt, (owner, feature) in zip(measures, signals, strict=True):
        center, spread = receipt["reference_median"], receipt["reference_scale"]
        if center is None or spread is None:
            continue
        row, col = by_owner[owner], indices[feature]
        for phase in frames:
            observed = frames[phase][feature.modality][:, row, col]
            residual_frames[phase][feature.modality][:, row, col] = np.divide(
                observed - center, spread, out=np.zeros_like(observed), where=np.isfinite(observed),
            )
    ranking_input = SimpleNamespace(services=names,
                                    X={p: tuple(groups[m] for m in MODALITIES)
                                       for p, groups in residual_frames.items()},
                                    metrics_observed={p: np.ones_like(groups["metrics"], dtype=bool)
                                                      for p, groups in residual_frames.items()})
    residual, _ = torcl(ranking_input, None, LocalizationClock())
    order = combined_service_ranking(statistical, [name for name, _ in residual], [])
    return {"ranking": order, "statistical_order": statistical, "coverage": counts,
            "bin_seconds": BIN_SECONDS, "provider_calls": 0}
