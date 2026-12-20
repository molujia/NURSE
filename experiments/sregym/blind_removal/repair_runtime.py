"""Broker isolated model requests and apply only configuration-derived repairs."""

import json
from pathlib import Path
import subprocess
import sys
from time import sleep, time

from llm_replay_v2.baseline_llm_usage import BudgetLimit, ProviderFailure
from observed_config import capture, healthy_observation, proposals, restore


WORKER = Path(__file__).resolve().with_name("blind_worker.py")


def invoke_worker(payload=None, *, self_test=False):
    command = [sys.executable, "-I", "-S", "-B", str(WORKER)]
    if self_test:
        command.append("--verify-isolation")
    result = subprocess.run(command, input=json.dumps(payload, allow_nan=False), text=True,
                            cwd="/", env={"LANG": "C.UTF-8"}, capture_output=True, timeout=15, check=True)
    return json.loads(result.stdout)


class RepairRuntime:
    def __init__(self, provider, audit):
        self.provider = provider
        self.audit = audit

    def decide(self, stage, data, deadline=None):
        wire = invoke_worker({"stage": stage, "data": data})
        with self.audit.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"stage": stage, **wire}, allow_nan=False, sort_keys=True) + "\n")
        for retry in range(3):
            if deadline is not None and deadline - time() < 110:
                return None
            try:
                output = self.provider.json(wire["instruction"], wire["data"], wire["schema"])
                break
            except ProviderFailure as error:
                transient = str(error) == "OUTCOME_UNKNOWN" or error.http_status in (429, 502, 503, 504)
                if not transient or retry >= 2:
                    return None
                sleep(2 * (retry + 1))
            except BudgetLimit:
                raise
        choices = wire["schema"]["properties"]["decision"]["enum"]
        if set(output) != {"decision"} or output["decision"] not in choices:
            return None
        return output["decision"]

    def repair(self, baseline, ranking, deadline):
        options = {}
        for index, (position, component, before, live) in enumerate(proposals(baseline, capture(), ranking), 1):
            option = f"action-{index:03d}"
            evidence = "missing_from_live_configuration" if live.category == "env" and live.value is None else "observed_configuration_differs"
            options[option] = (before, live, {"id": option, "candidate_rank": position, "component": component,
                                            "field": live.label, "evidence": evidence})
        if not options:
            return {"decision": "no_observed_configuration_drift", "option_count": 0}, None
        decision = self.decide("select", {"proposals": [row[2] for row in options.values()]}, deadline)
        report = {"decision": decision, "option_count": len(options)}
        if decision is None or decision == "abstain" or time() >= deadline:
            return report, None
        before, live, card = options[decision]
        return report | {"selected": card, "action": restore(before, live)}, before

    def observe(self, target):
        return healthy_observation(target)

    def assess(self, observations):
        last = observations[-1]
        start = None
        previous = None
        checks = ("selected_field_verified", "business_probes_healthy", "deployments_ready")
        for item in observations:
            current = item["time"]
            if previous is not None and not previous < current:
                raise ValueError("Recovery observations are out of order")
            if not all(item[key] is True for key in checks):
                start = None
            elif start is None or previous is not None and current - previous > 15:
                start = current
            previous = current
        seconds = min(900, int(last["time"] - start)) if start is not None else 0
        evidence = {key: last[key] for key in checks} | {"healthy_seconds": seconds, "required_seconds": 300}
        verified = ("failed" if any(last[k] is False for k in checks) else "recovered"
                    if seconds >= 300 and all(last[k] is True for k in checks) else "inconclusive")
        return {"independent": verified, "model": self.decide("assess", evidence), "evidence": evidence}
