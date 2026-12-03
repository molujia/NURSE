"""Command-line entry point for RE1-TT investigation, learning and replay."""

import argparse
import json
import sys
from collections import Counter
from functools import partial
from pathlib import Path

from . import __version__
from .agents import AgentError, FixtureAgents, OpenAIAgents, check_openai
from .credentials import CredentialError, prompt_key_reader, read_json_key, read_key
from .dataset import SUPPORTED_METRICS, benchmark_label, inventory, read_telemetry
from .diagnosis import Check, RANKING_PROFILES, identity, investigate, rank, replay_reference, scout
from .learning import FaultPair, HealthyCheck, LearningSnapshot, build_snapshot


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, payload):
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _test_template(spec):
    parts = spec.split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Expected metric:direction:delta_scales")
    metric, direction, delta = parts
    if metric not in SUPPORTED_METRICS or direction not in ("1", "-1") or delta not in ("1", "2", "3"):
        raise argparse.ArgumentTypeError("Expected metric:direction:delta_scales")
    return metric, int(direction), int(delta)


def learn(args):
    cases = inventory(args.dataset)
    cutoff = args.cutoff
    tests = {template: None for template in args.test}
    for path in args.proposal_run:
        proposal = _read(path)
        verify(proposal)
        if proposal["anchor"] >= cutoff:
            raise ValueError("An archived proposal must precede its validation cutoff")
        for test_id in proposal["archive"]["test_ids"]:
            prefix, separator, spec = test_id.partition(":")
            if prefix != "shift-v1" or not separator:
                raise ValueError("Unknown proposed test schema")
            template = _test_template(spec)
            if template not in tests or tests[template] is not None:
                tests[template] = max(proposal["anchor"], tests.get(template) or proposal["anchor"])
    if not tests:
        raise ValueError("Supply a preregistered test family or a prior proposal run")
    attested = {}
    if args.healthy_attestations is not None:
        for row in _read(args.healthy_attestations):
            if (not isinstance(row.get("source"), str) or not row["source"].strip()
                    or type(row.get("verified_at")) is not int):
                raise ValueError("Health attestation requires a verifier source and integer time")
            if row["case_id"] in attested:
                raise ValueError("Duplicate health attestation")
            attested[row["case_id"]] = row
        if set(attested) - {case.case_id for case in cases}:
            raise ValueError("Health attestation references a case outside the dataset")
    healthy_checks = []
    fault_pairs = []
    for case in cases:
        if case.anchor + 300 >= cutoff:
            continue
        telemetry = read_telemetry(case, profile=args.ranking_profile)
        observed = scout(telemetry, profile=args.ranking_profile)
        if case.case_id in attested:
            attestation = attested[case.case_id]
            if not case.anchor <= attestation["verified_at"] < cutoff:
                continue
            for (metric, direction, delta), proposed_at in tests.items():
                if proposed_at is not None and case.anchor - 240 <= proposed_at:
                    continue
                for service, known_metric in telemetry.series:
                    if known_metric != metric:
                        continue
                    check = Check(service, metric, direction, delta)
                    receipt = replay_reference(telemetry, check, healthy_control=True)
                    healthy_checks.append(HealthyCheck(
                        case.case_id, case.anchor, attestation["verified_at"], check.test_id,
                        service, receipt["status"], receipt["receipt_id"],
                    ))
            continue
        root, _ = benchmark_label(case)
        for (metric, direction, delta), proposed_at in tests.items():
            if proposed_at is not None and case.anchor - 240 <= proposed_at:
                continue
            target = observed.get((root, metric))
            if target is None or direction * target["delta_scales"] < 1:
                continue
            controls = [
                row for (service, channel), row in observed.items()
                if service != root and channel == metric and direction * row["delta_scales"] >= 1
            ]
            if not controls:
                continue
            control = min(controls, key=lambda row: (
                abs(row["delta_scales"] - target["delta_scales"]), row["service"]
            ))["service"]
            positive_check = Check(root, metric, direction, delta)
            negative_check = Check(control, metric, direction, delta)
            positive = replay_reference(telemetry, positive_check, healthy_control=False, profile=args.ranking_profile)
            negative = replay_reference(telemetry, negative_check, healthy_control=False, profile=args.ranking_profile)
            fault_pairs.append(FaultPair(
                case.case_id, case.anchor, case.anchor + 300, positive_check.test_id,
                root, control, positive["status"], negative["status"],
                positive["receipt_id"], negative["receipt_id"],
            ))
    test_ids = tuple(sorted(Check("", *template).test_id for template in tests))
    snapshot = build_snapshot(healthy_checks, fault_pairs, cutoff=cutoff, test_ids=test_ids)
    _write(args.out, snapshot.to_dict())
    return {
        "history_version": snapshot.version,
        "healthy_comparisons": len(healthy_checks), "fault_pairs": len(fault_pairs),
        "promoted": sum(entry.promoted for entry in snapshot.evaluations),
    }


def _agent_factory(args):
    if args.provider == "fixture":
        if (args.prompt_key or args.credential is not None
                or args.credential_json is not None or args.openai_relay is not None):
            raise CredentialError("Credential and relay options require --provider openai.")
        return FixtureAgents
    if args.prompt_key:
        key_reader = prompt_key_reader()
    elif args.credential is not None:
        key_reader = partial(read_key, args.credential)
    elif args.credential_json is not None:
        key_reader = partial(read_json_key, args.credential_json)
    else:
        raise CredentialError("OpenAI mode requires --prompt-key, --credential, or --credential-json.")
    return partial(OpenAIAgents, key_reader, args.model, relay_path=args.openai_relay)


def _add_runtime_options(subparser):
    subparser.add_argument("--provider", choices=("fixture", "openai"), required=True)
    credentials = subparser.add_mutually_exclusive_group()
    credentials.add_argument("--credential", type=Path, help="Use an encrypted systemd credential file.")
    credentials.add_argument("--credential-json", type=Path, help="Read an existing server-side JSON credential.")
    credentials.add_argument("--prompt-key", action="store_true", help="Read the key once with hidden terminal input.")
    subparser.add_argument("--openai-relay", type=Path, help="Dial a private SSH socket with OpenAI TLS verification.")
    subparser.add_argument("--model", default="gpt-4o-mini")
    subparser.add_argument("--history", type=Path)
    subparser.add_argument("--ranking-profile", choices=RANKING_PROFILES, default="sre")


def _load_history(path):
    return None if path is None else LearningSnapshot.from_dict(_read(path))


def run(args):
    cases = {case.case_id: case for case in inventory(args.dataset)}
    if args.case not in cases:
        raise ValueError("Unknown opaque case ID. Use the inventory command.")
    history = _load_history(args.history)
    agent_factory = _agent_factory(args)
    telemetry = read_telemetry(cases[args.case], profile=args.ranking_profile)
    outcome = investigate(telemetry, agent_factory(), history, profile=args.ranking_profile)
    _write(args.out, outcome)
    return {"case_id": args.case, "ranking_replay_digest": verify(outcome)}


def trial(args):
    cases = inventory(args.dataset)
    split = len(cases) // 2
    # Select by predefined quotas and chronological order, using truth only for evaluation design.
    quotas = {"cpu": 3, "mem": 1, "disk": 1, "delay": 1}
    selected = []
    for case in cases[split:]:
        _, fault = benchmark_label(case)
        if quotas.get(fault, 0):
            selected.append(case)
            quotas[fault] -= 1
    if any(quotas.values()):
        raise ValueError("RE1-TT holdout does not cover the predefined trial quotas")
    history = _load_history(args.history)
    agent_factory = _agent_factory(args)
    args.out.mkdir()
    _write(args.out / "manifest.json", {
        "dataset": "RCAEval RE1-TT", "model": args.model, "provider": args.provider,
        "implementation": __version__, "cutoff": cases[split].anchor,
        "ranking_profile": args.ranking_profile,
        "case_ids": [case.case_id for case in selected],
    })
    evaluation = []
    for position, case in enumerate(selected, 1):
        try:
            telemetry = read_telemetry(case, profile=args.ranking_profile)
            outcome = investigate(telemetry, agent_factory(), history, profile=args.ranking_profile)
        except (AgentError, CredentialError) as error:
            raise AgentError(f"Case {position}/{len(selected)} ({case.case_id}): {error}") from None
        verification_digest = verify(outcome)
        _write(args.out / (case.case_id + ".json"), outcome)
        root, fault = benchmark_label(case)
        initial = [row["service"] for row in outcome["initial"]]
        final = [row["service"] for row in outcome["final"]]
        counts = Counter(
            entry["receipt"]["status"] for round_record in outcome["rounds"]
            for entry in round_record["receipts"]
        )
        evaluation.append({
            "case_id": case.case_id, "fault": fault, "reference_root": root,
            "initial_rank": initial.index(root) + 1 if root in initial else None,
            "final_rank": final.index(root) + 1 if root in final else None,
            "status_counts": dict(counts), "verified_ranking_digest": verification_digest,
        })
        print(f"Completed case {position}/{len(selected)} ({case.case_id})", file=sys.stderr, flush=True)
    _write(args.out / "evaluation.json", evaluation)
    return {
        "provider": args.provider,
        "case_count": len(evaluation),
        "initial_hits": [sum(row["initial_rank"] is not None and row["initial_rank"] <= k
                             for row in evaluation) for k in (1, 3, 5)],
        "final_hits": [sum(row["final_rank"] is not None and row["final_rank"] <= k
                           for row in evaluation) for k in (1, 3, 5)],
        "status_counts": dict(sum((Counter(row["status_counts"]) for row in evaluation), Counter())),
    }


def verify(outcome):
    history = None if outcome["history"] is None else LearningSnapshot.from_dict(outcome["history"])
    if history is not None and history.cutoff >= outcome["anchor"]:
        raise ValueError("Recorded history has an invalid time scope")
    if history is not None and not history.valid_for(outcome["anchor"]):
        history = None
    checked = []
    profile = outcome.get("ranking_profile", "legacy")
    initial = rank(outcome["services"], outcome["scout"], checked, history, profile=profile)
    if initial != outcome["initial"]:
        raise ValueError("Initial ranking does not replay")
    final = initial
    seen = set()
    for round_record in outcome["rounds"]:
        expected = identity({"checks": round_record["checks"], "windows": round_record["confirmation_windows"]})
        if round_record["proposal_digest"] != expected:
            raise ValueError("Recorded test plan is inconsistent")
        for entry in round_record["receipts"]:
            key = entry["service"], entry["metric"]
            if key in seen:
                raise ValueError("Repeated signal in investigation receipt")
            seen.add(key)
            checked.append(entry)
        final = rank(outcome["services"], outcome["scout"], checked, history, profile=profile)
        if final != round_record["ranking"]:
            raise ValueError("Investigation ranking does not replay")
    if final != outcome["final"] or identity(final) != outcome["ranking_replay_digest"]:
        raise ValueError("Final ranking does not replay")
    graph = outcome["report"]["graph"]
    edges = {tuple(edge) for edge in graph["required_edges"]}
    for claim in outcome["report"]["claims"]:
        nodes = [graph["nodes"].get(dependency) for dependency in claim["required"]]
        kinds = {record["kind"] for record in nodes if record is not None}
        if (kinds != {"source", "context", "field", "permission"}
                or any((claim["id"], dependency) not in edges for dependency in claim["required"])
                or graph["nodes"].get(claim["id"]) != {"kind": "leaf", "text": claim["text"]}):
            raise ValueError("Report claim has an invalid evidence closure")
    return identity(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("inventory")
    listing.add_argument("--dataset", type=Path, required=True)
    training = commands.add_parser("learn")
    training.add_argument("--dataset", type=Path, required=True)
    training.add_argument("--cutoff", type=int, required=True)
    training.add_argument("--test", action="append", type=_test_template, default=[])
    training.add_argument("--proposal-run", action="append", type=Path, default=[])
    training.add_argument("--healthy-attestations", type=Path)
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--ranking-profile", choices=RANKING_PROFILES, default="sre")
    single = commands.add_parser("run")
    single.add_argument("--dataset", type=Path, required=True)
    single.add_argument("--case", required=True)
    single.add_argument("--out", type=Path, required=True)
    _add_runtime_options(single)
    pilot = commands.add_parser("trial")
    pilot.add_argument("--dataset", type=Path, required=True)
    pilot.add_argument("--out", type=Path, required=True)
    _add_runtime_options(pilot)
    audit = commands.add_parser("replay")
    audit.add_argument("--run", type=Path, required=True)
    probe = commands.add_parser("check-openai", help="Check OpenAI HTTPS reachability without a key.")
    probe.add_argument("--openai-relay", type=Path)
    args = parser.parse_args()
    if args.command == "inventory":
        result = [{"case_id": case.case_id, "anchor": case.anchor} for case in inventory(args.dataset)]
    elif args.command == "learn":
        result = learn(args)
    elif args.command == "check-openai":
        try:
            result = {"openai_http_status": check_openai(args.openai_relay)}
        except AgentError as error:
            parser.exit(1, f"{error}\n")
    elif args.command in ("run", "trial"):
        try:
            result = run(args) if args.command == "run" else trial(args)
        except (CredentialError, AgentError) as error:
            parser.exit(1, f"{error}\n")
        except KeyboardInterrupt:
            parser.exit(130, "Run cancelled.\n")
    else:
        result = {"ranking_replay_digest": verify(_read(args.run))}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
