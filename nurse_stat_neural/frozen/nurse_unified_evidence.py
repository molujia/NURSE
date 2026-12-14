"""Shared decision-time evidence with explicit observation and attribution identities."""

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from math import isfinite


class Verdict(Enum):
    SUPPORTED = "supported"
    REFUTED = "refuted"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class Observation:
    reference: str
    case_id: str
    observer: str
    signal: str
    observed_at: float
    available_at: float
    subjects: tuple[str, ...]
    positive: bool = True

    def __post_init__(self):
        if not all((self.reference, self.case_id, self.observer, self.signal)):
            raise ValueError("Observation provenance is incomplete")
        if (not all(map(isfinite, (self.observed_at, self.available_at))) or self.available_at < self.observed_at
                or len(set(self.subjects)) != len(self.subjects) or type(self.positive) is not bool):
            raise ValueError("Invalid observation timing or subject identities")


class EvidenceIndex:
    def __init__(self, observations):
        self.by_case = defaultdict(list)
        references = {}
        for row in observations:
            previous = references.get(row.reference)
            if previous is not None and previous != row:
                raise ValueError("Conflicting provenance for one observation")
            if previous is None:
                references[row.reference] = row
                self.by_case[row.case_id].append(row)

    def available(self, case_id, start, cutoff):
        if start > cutoff:
            raise ValueError("Invalid evidence window")
        return tuple(sorted(
            (row for row in self.by_case.get(case_id, ())
             if start <= row.observed_at <= row.available_at <= cutoff),
            key=lambda row: (row.observed_at, row.reference),
        ))


@dataclass(frozen=True)
class Decision:
    verdict: Verdict
    candidate: str | None
    reason: str
    references: tuple[str, ...] = ()


@dataclass(frozen=True)
class AttributionRule:
    signal: str
    min_events: int
    min_observers: int
    qualification_refs: tuple[str, ...]
    min_events_per_observer: int = 1


@dataclass(frozen=True)
class IdentityControl:
    arm: str
    reference: str
    expected_subject: str
    actual_subjects: tuple[str, ...] | None


def qualify_attribution(signal, controls, *, min_events, min_observers, min_events_per_observer=1):
    """Compile identity resolution only after matched positive and negative controls."""
    if not signal or min_observers < 1 or min_events < 2 or min_events < min_observers or min_events_per_observer < 1:
        raise ValueError("Attribution must use repeated observations")
    by_arm = {control.arm: control for control in controls}
    if len(controls) != 3 or set(by_arm) != {"positive", "wrong_target", "masked"}:
        raise ValueError("Expected the three attribution controls")
    positive, wrong, masked = (by_arm[key] for key in ("positive", "wrong_target", "masked"))
    references = tuple(row.reference for row in (positive, wrong, masked))
    if not all(references) or len(set(references)) != len(references):
        raise ValueError("Independent control receipts are required")
    subject = positive.expected_subject
    if (not subject or positive.actual_subjects != (subject,) or wrong.expected_subject != subject
            or wrong.actual_subjects is None or subject in wrong.actual_subjects or masked.expected_subject != subject
            or masked.actual_subjects != ()):
        raise ValueError("Attribution failed its positive or counterfactual control")
    return AttributionRule(signal, min_events, min_observers, references, min_events_per_observer)


def attribute(rule, normal, incident, candidates, *, normal_reporters):
    """Resolve a new observed failure while retaining its actual emitter and references."""
    if not normal_reporters:
        return Decision(Verdict.INSUFFICIENT, None, "missing_normal_coverage")
    signals = [row for row in incident if row.signal == rule.signal and row.positive]
    if not signals:
        return Decision(Verdict.INSUFFICIENT, None, "no_available_signal")
    identities = {subject for row in signals for subject in row.subjects}
    if len(identities) != 1 or any(len(row.subjects) != 1 for row in signals):
        return Decision(Verdict.INSUFFICIENT, None, "unresolved_or_competing_identity")
    subject = next(iter(identities))
    if subject not in candidates:
        return Decision(Verdict.REFUTED, None, "wrong_target")
    if any(row.signal == rule.signal and row.positive and subject in row.subjects for row in normal):
        return Decision(Verdict.REFUTED, None, "already_present_in_normal_window")
    if any(row.signal == rule.signal and row.positive and len(row.subjects) != 1 for row in normal):
        return Decision(Verdict.INSUFFICIENT, None, "unresolved_normal_identity")
    linked = {row.reference: row for row in signals if row.observer != subject and row.observer in normal_reporters}
    observers = defaultdict(list)
    for row in linked.values():
        observers[row.observer].append(row.reference)
    supported = [refs for refs in observers.values() if len(refs) >= rule.min_events_per_observer]
    references = tuple(sorted(ref for refs in supported for ref in refs))
    if len(references) < rule.min_events or len(supported) < rule.min_observers:
        return Decision(Verdict.INSUFFICIENT, None, "not_enough_independent_observations")
    return Decision(Verdict.SUPPORTED, subject, "unique_new_dependency_failure", references)
