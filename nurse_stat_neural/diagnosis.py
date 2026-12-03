"""Implement the statistical-neural investigation and its audit trail."""

import hashlib
import json
import math
import statistics
from dataclasses import asdict, dataclass

from .dataset import CONFIRMATION, DISCOVERY, PRE_INJECTION_CONTROL, SUPPORTED_METRICS
from .testing import TestSpec, run_test


MAX_CHECKS_PER_ROUND = 2
CASE_ALPHA = 0.10
CHECK_ALPHA = CASE_ALPHA / (len(CONFIRMATION) * MAX_CHECKS_PER_ROUND)
SEED_WEIGHT = 0.35
DELTA_SCALES = (1, 2, 3)
SEED_TESTS = frozenset({("cpu", 1, 2), ("mem", 1, 2)})
RANKING_PROFILES = ("legacy", "sre")
SRE_REFERENCE_WINDOWS = ((-240, -150), (-90, -60))
SCOUT_BLOCK_SECONDS = 15
SCOUT_MIN_BLOCK_SAMPLES = 10


def identity(value):
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True)
class Check:
    service: str
    metric: str
    direction: int
    delta_scales: int

    @property
    def test_id(self):
        return f"shift-v1:{self.metric}:{self.direction}:{self.delta_scales}"

    @property
    def seed_test(self):
        return (self.metric, self.direction, self.delta_scales) in SEED_TESTS


def scale_for(reference):
    if len(reference) < 40:
        return None
    values = [value for _, value in reference]
    median = statistics.median(values)
    mad = statistics.median(abs(value - median) for value in values)
    return median, max(1.4826 * mad, 0.05 * abs(median), 1e-9)


def _scout_reference(telemetry, service, metric, profile):
    windows = SRE_REFERENCE_WINDOWS if profile == "sre" else (DISCOVERY[0],)
    return tuple(sample for bounds in windows for sample in telemetry.window(service, metric, bounds))


def _persistent_shift(telemetry, service, metric, center, scale):
    step = SCOUT_BLOCK_SECONDS
    start, stop = DISCOVERY[1]
    direction = -1 if metric == "workload" else 1
    shifts = []
    for begin in range(start, stop, step):
        block = telemetry.window(service, metric, (begin, begin + step))
        if len(block) < SCOUT_MIN_BLOCK_SAMPLES:
            shifts.append(None)
            continue
        median = statistics.median(value for _, value in block)
        shifts.append(direction * (median - center) / scale)
    consecutive = [min(left, right) for left, right in zip(shifts, shifts[1:])
                   if left is not None and right is not None]
    return shifts, max(0, max(consecutive)) if consecutive else None


def scout(telemetry, *, profile="legacy"):
    results = {}
    for service, metric in telemetry.series:
        reference = _scout_reference(telemetry, service, metric, profile)
        target = telemetry.window(service, metric, DISCOVERY[1])
        estimate = scale_for(reference)
        if estimate is None or len(target) < 40:
            continue
        center, scale = estimate
        shifted = statistics.median(value for _, value in target)
        results[service, metric] = {
            "service": service, "metric": metric, "reference_median": center,
            "target_median": shifted, "reference_scale": scale,
            "delta_scales": (shifted - center) / scale,
            "reference_window": DISCOVERY[0], "target_window": DISCOVERY[1],
            "reference_n": len(reference), "target_n": len(target),
        }
        if profile == "sre":
            blocks, measured = _persistent_shift(telemetry, service, metric, center, scale)
            row = results[service, metric]
            del row["reference_window"]
            row.update({
                "reference_windows": SRE_REFERENCE_WINDOWS,
                "source_column": telemetry.source_columns.get((service, metric), metric),
                "ranking_block_shifts": blocks,
                "ranking_persistent_shift": measured,
            })
    return results


def evaluate_check(telemetry, check, reference_window, target_window, reference_scale, *, alpha):
    # Without a scout scale, the empty reference yields an explicit unknown receipt.
    # A realized threshold always uses the source metric's units.
    reference = telemetry.window(check.service, check.metric, reference_window)
    target = telemetry.window(check.service, check.metric, target_window)
    local_spec = TestSpec(
        test_id=check.test_id, metric=check.metric,
        delta=check.delta_scales * (reference_scale if reference_scale is not None else 1.0),
        direction=check.direction,
    )
    if reference_scale is None:
        reference = ()
    receipt = run_test(
        local_spec, case_id=telemetry.case_id, service=check.service,
        reference=reference, target=target, reference_window=reference_window,
        target_window=target_window, alpha=alpha, expected_points=60,
    )
    return {**asdict(receipt), "reference_scale": reference_scale, "delta_scales": check.delta_scales}


def replay_reference(telemetry, check, healthy_control, *, profile="legacy"):
    if healthy_control:
        normal_scale = scale_for(telemetry.window(check.service, check.metric, PRE_INJECTION_CONTROL[0]))
        windows = PRE_INJECTION_CONTROL
    else:
        normal_scale = scale_for(_scout_reference(telemetry, check.service, check.metric, profile))
        windows = CONFIRMATION[0]
    return evaluate_check(
        telemetry, check, *windows,
        None if normal_scale is None else normal_scale[1], alpha=CHECK_ALPHA,
    )


def _sre_base_scores(summaries):
    by_metric = {}
    for row in summaries:
        shift = row["ranking_persistent_shift"]
        if shift is not None:
            by_metric.setdefault(row["metric"], []).append((row["service"], shift))
    by_service = {}
    for metric, observations in by_metric.items():
        shifts = [shift for _, shift in observations]
        quartile = statistics.quantiles(shifts, method="inclusive")[2] if len(shifts) > 1 else shifts[0]
        scale = max(1.0, quartile)
        for service, shift in observations:
            by_service.setdefault(service, []).append((math.log1p(shift / scale), metric))
    base = {}
    for service, evidence in by_service.items():
        strongest = sorted(evidence, key=lambda item: (-item[0], item[1]))[:2]
        base[service] = math.fsum(score for score, _ in strongest), strongest[0][1]
    return base


def rank(services, summaries, checked, history, *, profile="legacy"):
    if profile not in RANKING_PROFILES:
        raise ValueError(f"Unknown ranking profile: {profile!r}")
    if profile == "sre":
        summaries = tuple(summaries)
    base = {}
    observed = {}
    for row in summaries:
        service = row["service"]
        observed[service, row["metric"]] = row["delta_scales"]
        if profile == "legacy":
            score = min(8.0, abs(row["delta_scales"])) / 8
            current = base.get(service, (0.0, None))
            if score > current[0] or current[1] is None:
                base[service] = score, row["metric"]
    if profile == "sre":
        base = _sre_base_scores(summaries)
    additions = {}
    for entry in checked:
        receipt = entry["receipt"]
        if receipt["status"] != "supported":
            continue
        service, metric = receipt["service"], receipt["metric"]
        seed_weight = SEED_WEIGHT if entry["seed_test"] else 0.0
        direction = receipt["direction"]
        own = observed.get((service, metric))
        other = observed.get((entry["alternative"], metric))
        matched_context = (
            own is not None and other is not None
            and min(direction * own, direction * other) >= 1
        )
        learning_weight = history.weight(receipt["test_id"]) if history is not None and matched_context else 0.0
        weight = seed_weight + learning_weight
        if weight <= 0:
            continue
        key = service, metric
        candidate = (weight, receipt["receipt_id"], seed_weight, learning_weight)
        if key not in additions or weight > additions[key][0]:
            additions[key] = candidate
    rows = []
    for service in sorted(services):
        base_score, metric = base.get(service, (0.0, None))
        credited = [{
            "metric": family, "amount": data[0], "receipt_id": data[1],
            "seed_weight": data[2], "learned_weight": data[3],
        } for (name, family), data in sorted(additions.items()) if name == service]
        rows.append({
            "service": service, "base_score": base_score, "base_metric": metric,
            "score": math.fsum([base_score, *(part["amount"] for part in credited)]),
            "contributions": credited,
        })
    return sorted(rows, key=lambda row: (-row["score"], row["service"]))


def _propose(agents, ranks, measured, tested):
    candidates = []
    for row in ranks[:8]:
        name = row["service"]
        observations = [row for (service, _), row in measured.items() if service == name]
        observations.sort(key=lambda row: row["metric"])
        metrics = [row["metric"] for row in observations if row["metric"] in SUPPORTED_METRICS]
        if metrics:
            candidates.append({
                "service": name, "score": row["score"], "metrics": metrics,
                "observations": observations,
            })
    available = {row["service"]: set(row["metrics"]) for row in candidates}
    already_tested = {(item["service"], item["metric"]) for item in tested}
    payload = {
        "candidates": candidates, "tested": sorted(already_tested),
        "receipts": [item["receipt"] for item in tested],
        "limit": MAX_CHECKS_PER_ROUND,
    }
    response = agents.reply("investigator", payload)
    proposals = response.get("checks")
    if not isinstance(proposals, list):
        return [], [{"reason": "invalid_check_list"}]
    valid = []
    rejected = []
    for item in proposals[:MAX_CHECKS_PER_ROUND]:
        if not isinstance(item, dict):
            rejected.append({"reason": "invalid_check"})
            continue
        service, metric = item.get("service"), item.get("metric")
        alternative, direction = item.get("alternative_service"), item.get("direction")
        delta = item.get("delta_scales")
        if not all(isinstance(value, str) for value in (service, metric, alternative)):
            rejected.append({"reason": "invalid_entity"})
            continue
        if (service not in available or metric not in available[service]
                or metric not in SUPPORTED_METRICS or alternative not in available
                or service == alternative):
            rejected.append({"reason": "unavailable_or_indistinct_comparison"})
            continue
        if type(direction) is not int or direction not in (-1, 1) or type(delta) is not int or delta not in DELTA_SCALES:
            rejected.append({"reason": "unregistered_test_parameters"})
            continue
        if (service, metric) in already_tested:
            rejected.append({"reason": "repeated_signal"})
            continue
        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            rejected.append({"reason": "missing_diagnostic_question"})
            continue
        check = Check(service, metric, direction, delta)
        valid.append((check, alternative, question.strip()[:240]))
        already_tested.add((service, metric))
    if len(proposals) > MAX_CHECKS_PER_ROUND:
        rejected.append({"reason": "over_budget", "count": len(proposals) - MAX_CHECKS_PER_ROUND})
    return valid, rejected


def make_report(agents, checked, ranks, case_id):
    findings = {}
    nodes = {}
    edges = []
    words = {
        "supported": "the increase or decrease met the registered minimum",
        "below_threshold": "the change fell below the registered minimum",
        "unknown": "whether the change met the registered minimum remains unresolved",
    }
    for entry in checked:
        receipt = entry["receipt"]
        finding_id = "claim:" + receipt["receipt_id"]
        required = []
        source = {
            "kind": "source", "case_id": case_id, "field": f"{receipt['service']}_{receipt['metric']}",
            "origin": "current case telemetry",
        }
        context = {
            "kind": "context", "service": receipt["service"], "metric": receipt["metric"],
            "reference_window": receipt["reference_window"], "target_window": receipt["target_window"],
            "time_unit": "seconds relative to supplied alert",
            "value_unit": "source metric units",
        }
        permission = {
            "kind": "permission", "status": receipt["status"],
            "scope": "measured change or unresolved condition",
        }
        field = {"kind": "field", "receipt": receipt}
        for record in (source, context, permission, field):
            node_id = record["kind"] + ":" + identity(record)
            nodes[node_id] = record
            edges.append([finding_id, node_id])
            required.append(node_id)
        text = f"On {receipt['service']}, {words[receipt['status']]} for {receipt['metric']}."
        if receipt["effect"] is not None:
            direction = "increase" if receipt["direction"] == 1 else "decrease"
            text += f" The estimated change in the tested {direction} direction was {receipt['effect']:.4g}."
        findings[finding_id] = {"id": finding_id, "required": required, "text": text}
        nodes[finding_id] = {"kind": "leaf", "text": text}
    outcome = agents.reply("reporter", {
        "findings": list(findings.values()), "ranking": ranks[:5],
    })
    supplied = outcome.get("selected")
    selected = [] if not isinstance(supplied, list) else [
        item for item in supplied if isinstance(item, str) and item in findings
    ]
    # Ensure an unresolved result remains visible even when omitted by synthesis.
    unresolved = ["claim:" + entry["receipt"]["receipt_id"] for entry in checked
                  if entry["receipt"]["status"] == "unknown"]
    unique = list(dict.fromkeys((selected or list(findings)) + unresolved))
    return {
        "claims": [findings[item] for item in unique], "ranking": ranks[:5],
        "graph": {"nodes": nodes, "required_edges": edges},
        "propagation_paths_status": "unavailable_from_metric_only_input",
    }


def investigate(telemetry, agents, history=None, *, profile="legacy"):
    if history is not None and history.cutoff >= telemetry.anchor:
        raise ValueError("Learning snapshot must precede the current event")
    applied_history = history if history is not None and history.valid_for(telemetry.anchor) else None
    measured = scout(telemetry, profile=profile)
    summaries = list(measured.values())
    services = sorted({service for service, _ in telemetry.series})
    initial = rank(services, summaries, (), applied_history, profile=profile)
    current = initial
    tested = []
    rounds = []
    for index, windows in enumerate(CONFIRMATION, 1):
        proposals, rejected = _propose(agents, current, measured, tested)
        # Seal the entire batch before evaluating any of its confirmation windows.
        sealed = [{"check": asdict(check), "alternative": alternate, "question": question}
                  for check, alternate, question in proposals]
        record = {
            "round": index, "proposal_digest": identity({"checks": sealed, "windows": windows}),
            "checks": sealed, "confirmation_windows": windows, "rejected": rejected,
        }
        received = []
        for check, alternative, question in proposals:
            scale = measured[check.service, check.metric]["reference_scale"]
            receipt = evaluate_check(telemetry, check, *windows, scale, alpha=CHECK_ALPHA)
            received.append({
                "receipt": receipt, "service": check.service, "metric": check.metric,
                "seed_test": check.seed_test, "question": question, "alternative": alternative,
            })
        tested.extend(received)
        current = rank(services, summaries, tested, applied_history, profile=profile)
        rounds.append({**record, "receipts": received, "ranking": current})
        if not proposals:
            break
    report = make_report(agents, tested, current, telemetry.case_id)
    allowed_ids = sorted({entry["receipt"]["test_id"] for entry in tested})
    archive_response = agents.reply("archivist", {"test_ids": allowed_ids, "report": report["claims"]})
    suggested = archive_response.get("suggestions")
    archive = sorted({item for item in suggested if isinstance(item, str) and item in allowed_ids}) if isinstance(suggested, list) else []
    replay = rank(services, summaries, tested, applied_history, profile=profile)
    if replay != current:
        raise RuntimeError("Recorded evidence must reproduce the final ranking")
    return {
        "case_id": telemetry.case_id, "anchor": telemetry.anchor, "case_alpha": CASE_ALPHA,
        "ranking_profile": profile,
        "testing": {"alpha_per_check": CHECK_ALPHA, "round_count": len(CONFIRMATION),
                    "checks_per_round": MAX_CHECKS_PER_ROUND},
        "history_version": None if history is None else history.version,
        "history_status": "none" if history is None else ("active" if applied_history else "expired"),
        "history": None if history is None else history.to_dict(),
        "scout": summaries, "services": services, "initial": initial, "rounds": rounds,
        "final": current, "report": report,
        "archive": {"test_ids": archive, "verified": False},
        "agent_calls": list(agents.calls),
        "ranking_replay_digest": identity(replay),
    }
