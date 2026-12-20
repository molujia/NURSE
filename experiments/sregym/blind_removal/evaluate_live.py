"""Run ten SREGym cases, keeping treatment state in the evaluator."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import signal
import tempfile
import time

from llm_replay_v2 import baseline_llm_usage as budget
from observed_config import capture, fingerprint, healthy_observation
from repair_runtime import RepairRuntime, invoke_worker
from plain_frozen import frozen_assessment, write


REGISTRY = Path("/data/sregym-six-vm-20261203/baseline-reproduction/nurse-removal-qualification-MxKnn0")
SCHEDULE_SHA = "9e6a0aaa0c690e023c89f46f0393f6cfcc263de541ff72f3cef4be58fbbcf2ff"
REFERENCE_SHA = "8fee6abceba3cc2641a404d0fd4283fdb0ff3d2593601cdcec172b1b683f7bf2"
WINDOW_SECONDS = 120
# Select before running. Runtime-only state is outside the declarative repair policy.
# Keep one example of the ConfigMap feature-flag mechanism.
EXCLUDED = {"valkey_write_memory_limit", "llm_review_behavior"}


def registered(name, expected):
    raw = (REGISTRY / name).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise RuntimeError("Registered evaluator input changed")
    return json.loads(raw)


def selected_cases():
    schedule = registered("removal-schedule-intent-v1.json", SCHEDULE_SHA)["formal"]
    refs = registered("removal-source-fixture-receipts-v2.json", REFERENCE_SHA)["cases"]
    trials = [row for row in schedule if row["actor"] == "nurse" and row["repeat"] == 1 and row["fixture"] not in EXCLUDED]
    if len(trials) != 10 or len({row["case_id"] for row in trials}) != 10:
        raise RuntimeError("The preselected ten valid case configurations changed")
    # Exercise the already qualified simple dependency first. The order is fixed before observation.
    trials.sort(key=lambda row: row["fixture"] != "missing_CART_ADDR")
    for row in trials:
        source = refs[row["case_id"]]
        if (row["fixture"], row["target"], row["uid"]) != (source["fixture"], source["target"], source["uid"]):
            raise RuntimeError("Trial and qualification receipts differ")
    return trials


def interrupted(_signal, _frame):
    raise InterruptedError("The trial must stop and recover before further dispatch")


def collect_recovery(agent, selected, evaluator_probe, alert, action, minimum, deadline):
    from reproduction.arm64.sregym_online.nurse_removal_score import _health_end

    start = action.get("applied_at", time.time())
    target_deadline = deadline if action.get("outcome") == "applied" else min(deadline, start + 25)
    judge, general = [], []
    while not judge or time.time() < target_deadline:
        judge.append(evaluator_probe())
        general.append(agent.observe(selected))
        if (action.get("outcome") == "applied" and _health_end(judge, start, deadline, None) is not None
                and consecutive_generic_seconds(general) >= minimum):
            break
        time.sleep(max(0, min(4, target_deadline - time.time())))
    return judge, general


def consecutive_generic_seconds(rows):
    start = prior = None
    for row in rows:
        stamp = row["time"]
        if not all(row[k] is True for k in ("selected_field_verified", "business_probes_healthy", "deployments_ready")):
            start = None
        elif start is None or prior is not None and stamp - prior > 15:
            start = stamp
        prior = stamp
    return prior - start if start is not None else 0


def run_trial(case, intent, args, client):
    from reproduction.arm64.sregym_online.baseline_batch_capture import (
        SHARD, SIGNALS_SETTLE, archive, capture_pool, collect, fixture_for, fixture_probe_scope,
        probe_matches, probe_row, probe_until, restore_and_verify, seal_observation, until,
    )
    from reproduction.arm64.sregym_online.baseline_capture import STEP
    from reproduction.arm64.sregym_online.live import NS, forward, oracle
    from reproduction.arm64.sregym_online.nurse_live_evidence import build_view, probe_alarm
    from reproduction.arm64.sregym_online.nurse_removal_controls import last_verified_state, observe_business
    from reproduction.arm64.sregym_online.nurse_removal_fixtures import field_for
    from reproduction.arm64.sregym_online.nurse_removal_score import HEALTH_SECONDS, ROUND_SECONDS, evaluate

    fixture, uid = fixture_for(intent), intent["uid"]
    field = field_for(intent["fixture"], intent["target"]).id
    fault = {"resource_uid": uid, "field": field, "fault_revision": fingerprint(fixture.altered),
             "reference_revision": fingerprint(fixture.original), "state_observed": False,
             "business_failure_observed": False}
    receipt = {"principal": "nurse", "fault": fault}
    activated = False
    readbacks = []
    case.mkdir(mode=0o700)
    write(case / "fixture-intent.json", intent)
    agent = RepairRuntime(client, case / "model-inputs.jsonl")

    def evaluator_probe():
        observed = observe_business(fixture, probe_row, probe_matches, oracle)
        active_uid, value = fixture.read()
        readbacks.append({"resource_uid": active_uid, "field": field, "revision": fingerprint(value),
                          "observed_at": time.time(), "trigger_check_passed": observed["healthy_oracle"]})
        return observed

    with ExitStack() as stack:
        for ns, name, port in ((NS, "frontend-proxy", "18080:8080"), (NS, "jaeger", "19686:16686"),
                               ("observe", "prometheus-server", "19090:80")):
            stack.enter_context(forward(ns, name, port))
        stack.enter_context(fixture_probe_scope(case, fixture))
        pool, stop = stack.enter_context(capture_pool())
        try:
            if fixture.read() != (uid, fixture.original) or not oracle()["success"]:
                raise RuntimeError("Healthy evaluator baseline not established")
            baseline = capture()
            health_reference = agent.observe(None)
            if not health_reference["business_probes_healthy"] or not health_reference["deployments_ready"]:
                raise RuntimeError("Independent repair baseline not healthy")
            write(case / "healthy-observation.json", health_reference | {"projected_fields": len(baseline)})
            start = math.ceil((time.time() + 5) / STEP) * STEP
            alarm, cutoff = start + WINDOW_SECONDS, start + WINDOW_SECONDS * 2
            write(case / "window.json", {"normal_start": start, "alarm": alarm, "end": cutoff, "metric_step": STEP})
            worker = pool.submit(collect, case, case.name, start, stop, window_seconds=WINDOW_SECONDS)
            until(start)
            normal = probe_until(alarm, worker, fixture)
            write(case / "normal-probes.json", normal)
            if not normal or sum(probe_matches(fixture, row) for row in normal) / len(normal) < 0.98:
                raise RuntimeError("Normal business probes did not pass")
            if fixture.read() != (uid, fixture.original):
                raise RuntimeError("Evaluator field changed before fault activation")
            write(case / "fault-intent.json", {"uid": uid, "field": field, "requested_at": time.time()})
            activated = True
            fixture.activate(uid)
            fault["state_observed"] = fixture.read() == (uid, fixture.altered)
            if not fault["state_observed"]:
                raise RuntimeError("Expected activation state was not observed")
            incident = probe_until(cutoff + SIGNALS_SETTLE, worker, fixture)
            write(case / "incident-probes.json", incident)
            seen = [row for row in incident if alarm + 30 <= row["time"] < cutoff]
            gold = probe_alarm(seen, f"affected_{fixture.affected_protocol}", fixture.healthy_code)
            if not gold or not seen or sum(probe_matches(fixture, row, fault=True) for row in seen) / len(seen) < 0.95:
                raise RuntimeError("A qualifying business fault was not observed")
            alert = gold["confirmed_at"]
            fault.update(alert_at=alert, business_failure_observed=True)
            write(case / "golden-alarm.json", gold)
            seal_observation(case, case.name, worker, window_seconds=WINDOW_SECONDS)
            view = case / "decision"
            build_view(case, view, cutoff, SHARD)
            ranked = frozen_assessment(view, args.healthy_reference)
            report, selected = agent.repair(baseline, ranked, alert + ROUND_SECONDS - HEALTH_SECONDS)
            action = report.get("action", {})
            receipt["action"] = action
            if selected is not None:
                receipt["diagnosis"] = {"resource_uid": selected.uid, "field": selected.label,
                                        "evidence": [report["selected"]["evidence"]]}
            write(case / "repair-action.json", report)
            judge, public = collect_recovery(agent, selected, evaluator_probe, alert, action, HEALTH_SECONDS,
                                             alert + ROUND_SECONDS)
            receipt.update(health=judge, state_samples=readbacks, readback=last_verified_state(readbacks, alert))
            write(case / "repair-health.json", public)
            resolution = agent.assess(public)
            write(case / "repair-assessment.json", resolution)
        finally:
            try:
                if activated:
                    cleanup_start = time.time()
                    if fixture.read() == (uid, fixture.altered):
                        receipt["controller_cleanup_at"] = cleanup_start
                    write(case / "pre-cleanup.json", receipt)
                    restore_and_verify(case, fixture, uid, fixture.original)
            finally:
                for path in sorted(case.glob("*.json")) + sorted(case.glob("model-inputs.jsonl")):
                    archive(case.name, path.name, path.read_bytes())
                rank_file = case / "decision" / "frozen-rcl.json"
                if rank_file.is_file():
                    archive(case.name, "frozen-rcl.json", rank_file.read_bytes())
    score = evaluate(receipt)
    verdict = {"case": case.name, "source_case": intent["case_id"], "mechanism": intent["fixture"],
               "cleanup_verified": json.loads((case / "cleanup.json").read_bytes())["recovered"],
               "score": score, "assessment": resolution,
               "rcl_target_rank": ranked.index(intent["target"]) + 1 if intent["target"] in ranked else None,
               "selected": report.get("selected"), "model_input_sha256": sha256((case / "model-inputs.jsonl").read_bytes()).hexdigest()}
    write(case / "terminal.json", verdict)
    archive(case.name, "terminal.json", (case / "terminal.json").read_bytes())
    return verdict


def run_campaign(args, trials):
    from reproduction.arm64.sregym_online.baseline_batch_capture import archive, verify_scope
    from reproduction.arm64.sregym_online.nurse_removal_score import summarize

    verify_scope()
    isolated = invoke_worker(self_test=True)
    args.output.mkdir(mode=0o700)
    write(args.output / "isolation.json", isolated)
    write(args.output / "evaluator-plan.json", trials)
    ledger = args.output / "openai-usage.jsonl"
    opening = budget.ledger_events(args.previous_ledger)
    shutil.copyfile(args.previous_ledger, ledger)
    budget.CEILING = 40 * budget.UNITS
    client = budget.Provider("openai", ledger, "blind-repair-canary")
    gate = RepairRuntime(client, args.output / "provider-canary.jsonl").decide(
        "assess", {"selected_field_verified": None, "business_probes_healthy": None, "deployments_ready": None,
                   "healthy_seconds": 0, "required_seconds": 300})
    if gate != "inconclusive":
        raise RuntimeError("The OpenAI connection did not pass the no-evidence canary")
    results = []
    for index, trial in enumerate(trials, 1):
        case = args.output / f"repair-blind-1214-{args.run_label}-{index:02d}"
        client = budget.Provider("openai", ledger, case.name)
        reservations = budget.ledger_events(ledger)
        if sum(item["units"] for item in reservations.values()) >= budget.CEILING - budget.UNITS:
            raise RuntimeError("OpenAI budget headroom does not support another trial")
        write(args.output / f"{case.name}.started.json", {"case": case.name, "time": time.time()})
        try:
            verdict = run_trial(case, trial, args, client)
        except Exception as error:
            active = (case / "fault-intent.json").is_file()
            cleanup = case / "cleanup.json"
            recovered = not active or cleanup.is_file() and json.loads(cleanup.read_bytes()).get("recovered") is True
            saved = case / "pre-cleanup.json"
            receipt = json.loads(saved.read_bytes()) if saved.is_file() else {}
            from reproduction.arm64.sregym_online.nurse_removal_score import evaluate
            verdict = {"case": case.name, "source_case": trial["case_id"], "mechanism": trial["fixture"],
                       "status": "TRIAL_ERROR", "cleanup_verified": bool(recovered),
                       "error_type": type(error).__name__, "error": str(error)[:300],
                       "score": evaluate(receipt) if receipt.get("fault") else {"effective_injection": False}}
            if isinstance(error, InterruptedError) or not recovered:
                write(args.output / f"{case.name}.disposition.json", verdict)
                raise
        disposition = args.output / f"{case.name}.disposition.json"
        write(disposition, verdict)
        archive(case.name, "phase-disposition.json", disposition.read_bytes())
        print(json.dumps(verdict, allow_nan=False), flush=True)
        results.append(verdict)
    totals = budget.ledger_events(ledger)
    billed = [row for request, row in totals.items() if request not in opening and row["event"] == "settle"]
    return {"status": "COMPLETE", "case_count": len(results), "isolation": isolated,
            "scores": summarize([row["score"] for row in results]), "results": results,
            "budget": {"ceiling_usd": 40, "settled_this_run_usd": sum(row["units"] for row in billed) / budget.UNITS,
                       "held_or_settled_usd": sum(row["units"] for row in totals.values()) / budget.UNITS,
                       "input_tokens": sum(row["usage"]["input"] for row in billed),
                       "output_tokens": sum(row["usage"]["output"] for row in billed)},
            "trial_errors": sum(row.get("status") == "TRIAL_ERROR" for row in results),
            "independent_and_model_agree": sum(row.get("assessment", {}).get("model") is not None and
                                                row["assessment"]["model"] == row["assessment"]["independent"]
                                                for row in results)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lock", required=True, type=Path)
    cli.add_argument("--healthy-reference", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--previous-ledger", required=True, type=Path)
    cli.add_argument("--run-label", choices=("r01", "r02"), default="r01")
    cli.add_argument("--preflight", action="store_true")
    args = cli.parse_args()
    trials = selected_cases()
    if args.preflight:
        from reproduction.arm64.sregym_online.baseline_batch_capture import fixture_for, verify_scope
        from reproduction.arm64.sregym_online.live import NS, forward

        verify_scope()
        state = capture()
        tests = invoke_worker(self_test=True)
        for intent in trials:
            fixture = fixture_for(intent)
            if fixture.read() != (intent["uid"], fixture.original):
                raise RuntimeError(f"Unhealthy baseline for registered case {intent['case_id']}")
        with forward(NS, "frontend-proxy", "18080:8080"):
            sample = healthy_observation(None)
            if not sample["business_probes_healthy"] or not sample["deployments_ready"]:
                raise RuntimeError("Independent repair probes failed during read-only qualification")
        print(json.dumps({"status": "PASS", "cases": len(trials), "projected_fields": len(state), **tests}))
        return
    signal.signal(signal.SIGTERM, interrupted)
    with args.lock.open("r") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        terminal = args.output / "terminal.json"
        try:
            result = run_campaign(args, trials)
        except BaseException as error:
            if args.output.is_dir():
                write(terminal, {"status": "STOPPED", "error": str(error)[:300], "error_type": type(error).__name__})
            raise
        with tempfile.NamedTemporaryFile(mode="w", prefix="terminal-", dir=args.output, delete=False) as stream:
            json.dump(result, stream, allow_nan=False)
            name = stream.name
        Path(name).replace(terminal)
        print(json.dumps({"status": result["status"], "case_count": result["case_count"], "budget": result["budget"]}))


if __name__ == "__main__":
    main()
