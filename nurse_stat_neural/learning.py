"""Publish diagnostic weights from separate healthy and paired fault histories.

Inputs are audited observations whose labels come from independent verification.
The healthy bound and the paired test assume independent incident-level units
within their respective cohorts. The error budget applies to one publication
of a prespecified test family. Repeated adaptive publications require a separate
error budget. A history-derived weight has units of a difference in observed
support rates and is used as a ranking contribution.
"""

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable


_DAY = 86_400
_VERDICTS = frozenset({"supported", "below_threshold", "unknown"})


def _validate_observation(case_id, event_time, verified_at, test_id, *references):
    names = (case_id, test_id, *references)
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("History records require nonempty provenance identifiers")
    if any(type(timestamp) is not int for timestamp in (event_time, verified_at)):
        raise ValueError("History timestamps must be integer epoch seconds")
    if event_time > verified_at:
        raise ValueError("Verification cannot precede the event")


@dataclass(frozen=True, slots=True)
class HealthyCheck:
    case_id: str
    event_time: int
    verified_at: int
    test_id: str
    service: str
    status: str
    receipt_id: str

    def __post_init__(self):
        _validate_observation(self.case_id, self.event_time, self.verified_at,
                              self.test_id, self.service, self.receipt_id)
        if self.status not in _VERDICTS:
            raise ValueError("Unknown healthy check verdict")


@dataclass(frozen=True, slots=True)
class FaultPair:
    case_id: str
    event_time: int
    verified_at: int
    test_id: str
    root_service: str
    control_service: str
    root_status: str
    control_status: str
    root_receipt_id: str
    control_receipt_id: str

    def __post_init__(self):
        _validate_observation(self.case_id, self.event_time, self.verified_at, self.test_id,
                              self.root_service, self.control_service,
                              self.root_receipt_id, self.control_receipt_id)
        if self.root_service == self.control_service or self.root_receipt_id == self.control_receipt_id:
            raise ValueError("A fault pair requires two distinct services and receipts")
        if not {self.root_status, self.control_status} <= _VERDICTS:
            raise ValueError("Unknown fault check verdict")


@dataclass(frozen=True, slots=True)
class PromotionPolicy:
    alpha: float = 0.05
    min_healthy_cases: int = 20
    min_fault_pairs: int = 12
    min_coverage: float = 0.8
    max_false_trigger_rate: float = 0.15
    min_discrimination: float = 0.2
    lookback_seconds: int = 180 * _DAY
    ttl_seconds: int = 30 * _DAY

    def __post_init__(self):
        if not 0 < self.alpha < 1:
            raise ValueError("Promotion alpha must be between zero and one")
        fractions = (self.min_coverage, self.max_false_trigger_rate, self.min_discrimination)
        if any(not 0 < value <= 1 for value in fractions):
            raise ValueError("Promotion fractions must be positive and at most one")
        counts = (self.min_healthy_cases, self.min_fault_pairs, self.lookback_seconds, self.ttl_seconds)
        if any(type(value) is not int or value < 1 for value in counts):
            raise ValueError("Promotion counts and durations must be positive integers")


@dataclass(frozen=True, slots=True)
class TestEvaluation:
    test_id: str
    alpha: float
    healthy_cases: int
    healthy_evaluable: int
    healthy_triggers: int
    false_trigger_upper: float | None
    fault_cases: int
    fault_evaluable: int
    root_only_supports: int
    control_only_supports: int
    discrimination_p: float | None
    discrimination_gain: float | None
    promoted: bool
    weight: float
    reasons: tuple[str, ...]


def _canonical_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class LearningSnapshot:
    cutoff: int
    expires_at: int
    policy: PromotionPolicy
    family: tuple[str, ...]
    healthy_checks: tuple[HealthyCheck, ...]
    fault_pairs: tuple[FaultPair, ...]
    evaluations: tuple[TestEvaluation, ...]

    def _payload(self):
        return {"schema": "nurse-history-v1", **asdict(self)}

    @property
    def version(self) -> str:
        return hashlib.sha256(_canonical_json(self._payload()).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return json.loads(_canonical_json({**self._payload(), "version": self.version}))

    @classmethod
    def from_dict(cls, value: dict) -> "LearningSnapshot":
        snapshot = build_snapshot(
            (HealthyCheck(**record) for record in value["healthy_checks"]),
            (FaultPair(**record) for record in value["fault_pairs"]),
            cutoff=value["cutoff"],
            policy=PromotionPolicy(**value["policy"]),
            test_ids=value["family"],
        )
        if snapshot.to_dict() != value:
            raise ValueError("Learning snapshot does not match its recomputed provenance")
        return snapshot

    def valid_for(self, event_time: int) -> bool:
        return self.cutoff < event_time < self.expires_at

    def weight(self, test_id: str, *, at: int | None = None) -> float:
        if at is not None and not self.valid_for(at):
            return 0.0
        return next((item.weight for item in self.evaluations if item.test_id == test_id), 0.0)


def _binomial_upper(successes, trials, alpha):
    """Invert the binomial lower tail to get a one-sided Clopper–Pearson bound."""
    if successes == trials:
        return 1.0
    if successes == 0:
        return -math.expm1(math.log(alpha) / trials)
    log_combinations = [math.log(math.comb(trials, count)) for count in range(successes + 1)]
    left, right = 0.0, 1.0
    for _ in range(60):
        point = (left + right) / 2
        if point == left or point == right:
            break
        log_p, log_q = math.log(point), math.log1p(-point)
        probability = math.fsum(
            math.exp(log_coefficient + count * log_p + (trials - count) * log_q)
            for count, log_coefficient in enumerate(log_combinations)
        )
        if probability > alpha:
            left = point
        else:
            right = point
    return right


def _evaluate(test_id, healthy, faults, policy, alpha):
    healthy_count = len(healthy)
    healthy_triggers = sum("supported" in verdicts for verdicts in healthy.values())
    healthy_evaluable = healthy_triggers + sum(
        verdicts == {"below_threshold"} for verdicts in healthy.values()
    )
    upper = _binomial_upper(healthy_triggers, healthy_evaluable, alpha) if healthy_evaluable else None
    paired = [(row.root_status, row.control_status) for row in faults
              if "unknown" not in (row.root_status, row.control_status)]
    wins = paired.count(("supported", "below_threshold"))
    losses = paired.count(("below_threshold", "supported"))
    discordant = wins + losses
    # The exact one-sided McNemar test conditions on the number of discordant cases.
    p_value = (sum(math.comb(discordant, count) for count in range(wins, discordant + 1))
               / (2 ** discordant)) if paired else None
    gain = (wins - losses) / len(paired) if paired else None
    gates = {
        "insufficient_healthy_cases": healthy_evaluable >= policy.min_healthy_cases,
        "insufficient_healthy_coverage": healthy_evaluable >= healthy_count * policy.min_coverage,
        "false_trigger_bound_exceeds_limit": upper is not None and upper <= policy.max_false_trigger_rate,
        "insufficient_paired_fault_cases": len(paired) >= policy.min_fault_pairs,
        "insufficient_fault_coverage": len(paired) >= len(faults) * policy.min_coverage,
        "insufficient_paired_discrimination": (p_value is not None and p_value <= alpha and
                                                gain >= policy.min_discrimination),
    }
    reasons = tuple(reason for reason, passed in gates.items() if not passed)
    return TestEvaluation(
        test_id, alpha, healthy_count, healthy_evaluable, healthy_triggers, upper,
        len(faults), len(paired), wins, losses, p_value, gain,
        promoted=not reasons, weight=0.0 if reasons else gain, reasons=reasons,
    )


def build_snapshot(
    healthy_checks: Iterable[HealthyCheck],
    fault_pairs: Iterable[FaultPair],
    *,
    cutoff: int,
    policy: PromotionPolicy = PromotionPolicy(),
    test_ids: Iterable[str] | None = None,
) -> LearningSnapshot:
    """Use only independently verified records available before publication.

    A healthy case contributes one outcome per test. Any trigger counts as a
    healthy false activation. A case with only negatives and unresolved checks
    remains unresolved. Each fault case contributes one matched comparison per
    test. Evaluate equivalent tests under the same versioned test identifier.
    Pass the prespecified test identifiers to include tests with no eligible rows
    in the family used for multiplicity adjustment.
    """
    if type(cutoff) is not int:
        raise ValueError("Snapshot cutoff must be integer epoch seconds")

    def eligible(record):
        return cutoff - policy.lookback_seconds <= record.event_time <= record.verified_at < cutoff

    healthy = tuple(sorted(set(filter(eligible, healthy_checks)),
                           key=lambda row: (row.event_time, row.case_id, row.test_id, row.service,
                                            row.receipt_id)))
    faults = tuple(sorted(set(filter(eligible, fault_pairs)),
                          key=lambda row: (row.event_time, row.case_id, row.test_id,
                                           row.root_receipt_id, row.control_receipt_id)))
    case_times = defaultdict(set)
    for row in (*healthy, *faults):
        case_times[row.case_id].add(row.event_time)
    if any(len(timestamps) > 1 for timestamps in case_times.values()):
        raise ValueError("A case must retain the same event timestamp across history records")
    receipt_ids = [row.receipt_id for row in healthy]
    for pair in faults:
        receipt_ids.extend((pair.root_receipt_id, pair.control_receipt_id))
    if len(receipt_ids) != len(set(receipt_ids)):
        raise ValueError("A receipt cannot contribute more than once to promotion")
    if {row.case_id for row in healthy} & {row.case_id for row in faults}:
        raise ValueError("Healthy validation and fault discrimination require disjoint cases")
    if len(faults) != len({(row.test_id, row.case_id) for row in faults}):
        raise ValueError("A fault case contributes at most one matched pair per test")
    by_healthy = defaultdict(lambda: defaultdict(set))
    by_fault = defaultdict(list)
    for row in healthy:
        by_healthy[row.test_id][row.case_id].add(row.status)
    for row in faults:
        by_fault[row.test_id].append(row)
    observed_tests = by_healthy.keys() | by_fault.keys()
    family = set(observed_tests if test_ids is None else test_ids)
    if not observed_tests <= family:
        raise ValueError("Historical rows must belong to the declared test family")
    if any(not isinstance(name, str) or not name.strip() for name in family):
        raise ValueError("Test identifiers in the family must be nonempty strings")
    ordered_family = tuple(sorted(family))
    evaluations = tuple(
        _evaluate(test_id, by_healthy[test_id], by_fault[test_id], policy, policy.alpha / len(family))
        for test_id in ordered_family
    )
    return LearningSnapshot(cutoff, cutoff + policy.ttl_seconds, policy, ordered_family,
                            healthy, faults, evaluations)
