"""Run the repair agent after localization, within an approved action set."""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Repair:
    identifier: str
    component: str
    field: str
    evidence: str


@dataclass(frozen=True)
class Verification:
    fault_removed: bool | None
    affected_healthy: bool | None
    control_healthy: bool | None
    seconds: float


class RemovalAgent:
    """Choose an authorized repair, then assess independently witnessed recovery."""

    def __init__(self, decide: Callable):
        self.decide = decide

    def select(self, ranking, repairs):
        ranking = tuple(ranking)
        listed = tuple(repairs)
        options = {repair.identifier: repair for repair in listed if repair.component in ranking}
        if len({repair.identifier for repair in listed}) != len(listed) or len(set(ranking)) != len(ranking):
            raise ValueError("Duplicate action or candidate in fault-removal input")
        if not options:
            return None
        fields = [{"id": item.identifier, "candidate_rank": ranking.index(item.component) + 1,
                   "component": item.component, "field": item.field, "evidence": item.evidence}
                  for item in options.values()]
        selected = self.decide("select", {"proposals": fields}, ("abstain", *options))
        if not isinstance(selected, str) or selected not in (*options, "abstain"):
            raise ValueError("Model returned an unregistered repair decision")
        return options.get(selected)

    def assess(self, evidence: Verification, minimum_seconds: int):
        if minimum_seconds <= 0:
            raise ValueError("Recovery requires a positive observation period")
        checks = (evidence.fault_removed, evidence.affected_healthy, evidence.control_healthy)
        if any(value is False for value in checks):
            independent = "failed"
        elif all(value is True for value in checks) and evidence.seconds >= minimum_seconds:
            independent = "recovered"
        else:
            independent = "inconclusive"
        report = {"fault_removed": checks[0], "affected_healthy": checks[1], "control_healthy": checks[2],
                  "seconds": evidence.seconds, "required_seconds": minimum_seconds}
        interpretation = self.decide("assess", report, ("recovered", "failed", "inconclusive"))
        if interpretation not in ("recovered", "failed", "inconclusive"):
            raise ValueError("Model returned an invalid recovery assessment")
        return {"model": interpretation, "verified": independent, "agree": interpretation == independent}
