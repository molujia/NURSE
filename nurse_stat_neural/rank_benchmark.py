"""Measure root-service ranking on a chronological RE1-TT split."""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import __version__
from .__main__ import verify
from .agents import AgentError, FixtureAgents, OpenAIAgents
from .credentials import CredentialError, read_json_key
from .dataset import benchmark_label, inventory, read_telemetry
from .diagnosis import identity, investigate, rank, scout


K_VALUES = (1, 3, 5)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path, value):
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _benchmark_cases(args):
    cases = inventory(args.dataset)
    cut = len(cases) // 2
    split = cases[:cut] if args.split == "development" else cases[cut:]
    excluded_ids = set()
    if args.exclude_manifest is not None:
        exclusions = _read(args.exclude_manifest).get("case_ids")
        if not isinstance(exclusions, list) or any(not isinstance(case_id, str) for case_id in exclusions):
            raise ValueError("The exclusion manifest must contain a case_ids list of strings.")
        excluded_ids.update(exclusions)
    selected = [case for case in split if case.case_id not in excluded_ids][:args.limit]
    if not selected:
        raise ValueError("No cases remain in the requested split.")
    return selected, cases[cut].anchor, sorted(excluded_ids)


def _rank_only(telemetry, profile):
    services = sorted({service for service, _ in telemetry.series})
    summaries = list(scout(telemetry, profile=profile).values())
    ordered = rank(services, summaries, (), None, profile=profile)
    return {
        "case_id": telemetry.case_id,
        "anchor": telemetry.anchor,
        "ranking_profile": profile,
        "services": services,
        "scout": summaries,
        "initial": ordered,
        "final": ordered,
        "ranking_replay_digest": identity(ordered),
    }


def _verified(outcome, case, profile, provider):
    if (outcome.get("case_id") != case.case_id or outcome.get("anchor") != case.anchor
            or outcome.get("ranking_profile", "legacy") != profile):
        raise ValueError(f"Saved ranking for case {case.case_id} has a different identity or profile.")
    if provider == "rank-only":
        ranking = rank(outcome["services"], outcome["scout"], (), None, profile=profile)
        digest = identity(ranking)
        if outcome["initial"] != ranking or outcome["final"] != ranking:
            raise ValueError(f"Initial and final ranks do not replay for {case.case_id}.")
    else:
        if not outcome.get("agent_calls") or any(
                call.get("provider") != provider for call in outcome["agent_calls"]):
            raise ValueError(f"Saved investigation for case {case.case_id} has a different provider.")
        digest = verify(outcome)
    if outcome["ranking_replay_digest"] != digest:
        raise ValueError(f"Saved case {case.case_id} does not match the ranking digest.")
    return digest


def _run_case(args, case, agent_factory, *, saved):
    path = args.out / f"{case.case_id}.json"
    if saved:
        outcome = _read(path)
    else:
        telemetry = read_telemetry(case, profile=args.profile)
        if args.provider == "rank-only":
            outcome = _rank_only(telemetry, args.profile)
        else:
            outcome = investigate(telemetry, agent_factory(), None, profile=args.profile)
    digest = _verified(outcome, case, args.profile, args.provider)
    if not saved:
        _save(path, outcome)

    reference, fault = benchmark_label(case)
    row = {"case_id": case.case_id, "reference_root": reference, "fault": fault}
    for phase in ("initial", "final"):
        services = [item["service"] for item in outcome[phase]]
        row[f"{phase}_rank"] = services.index(reference) + 1 if reference in services else None
    row["verified_ranking_digest"] = digest
    row["agent_calls"] = dict(Counter(call["role"] for call in outcome.get("agent_calls", [])))
    row["status_counts"] = dict(Counter(
        item["receipt"]["status"]
        for batch in outcome.get("rounds", [])
        for item in batch["receipts"]
    ))
    return row


def _metrics(rows):
    result = {"count": len(rows)}
    for phase in ("initial", "final"):
        result[f"{phase}_hits"] = [
            sum(row[f"{phase}_rank"] is not None and row[f"{phase}_rank"] <= k for row in rows)
            for k in K_VALUES
        ]
    return result


def _run(args):
    cases, cutoff, excluded = _benchmark_cases(args)
    manifest = {
        "dataset": "RCAEval RE1-TT",
        "dataset_path": str(args.dataset.resolve()),
        "split": args.split,
        "cutoff": cutoff,
        "case_ids": [case.case_id for case in cases],
        "excluded_case_ids": excluded,
        "ranking_profile": args.profile,
        "provider": args.provider,
        "model": args.model if args.provider == "openai" else None,
        "implementation": __version__,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists():
        if _read(manifest_path) != manifest:
            raise ValueError("Existing manifest does not match this benchmark configuration.")
    elif any(args.out.iterdir()):
        raise ValueError("Use an empty output directory or resume with a matching manifest.")
    else:
        _save(manifest_path, manifest)

    existing = {case.case_id for case in cases if (args.out / f"{case.case_id}.json").is_file()}
    if args.max_pending is not None and len(cases) - len(existing) > args.max_pending:
        raise ValueError("The number of missing cases exceeds --max-pending.")

    agent_factory = FixtureAgents
    if args.provider == "openai":
        agent_factory = partial(
            OpenAIAgents, partial(read_json_key, args.credential_json), args.model,
            relay_path=args.openai_relay,
        )
    rows = {}
    failures = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_run_case, args, case, agent_factory, saved=case.case_id in existing): case.case_id
            for case in cases
        }
        for future in as_completed(futures):
            case_id = futures[future]
            try:
                rows[case_id] = future.result()
            except AgentError as error:
                failures[case_id] = str(error)
                print(f"Case {case_id} could not complete ({error})", file=sys.stderr, flush=True)
            else:
                print(f"Verified {len(rows)}/{len(cases)} cases ({case_id})", file=sys.stderr, flush=True)

    evaluation = [rows[case.case_id] for case in cases if case.case_id in rows]
    summary = {
        "split": args.split,
        "provider": args.provider,
        "ranking_profile": args.profile,
        "case_count": len(cases),
        "cutoffs": K_VALUES,
        **_metrics(evaluation),
        "by_fault": {
            fault: _metrics([row for row in evaluation if row["fault"] == fault])
            for fault in sorted({row["fault"] for row in evaluation})
        },
        "failed": {case.case_id: failures[case.case_id] for case in cases if case.case_id in failures},
    }
    _save(args.out / "evaluation.json", evaluation)
    _save(args.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    if failures:
        print("Repeat this command with the same output directory to resume.", file=sys.stderr)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "holdout"), default="holdout")
    parser.add_argument("--exclude-manifest", type=Path)
    parser.add_argument("--profile", choices=("legacy", "sre"), default="sre")
    parser.add_argument("--provider", choices=("rank-only", "fixture", "openai"), default="rank-only")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--max-pending", type=int, help="Abort before calling agents if more cases would need inference.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--credential-json", type=Path)
    parser.add_argument("--openai-relay", type=Path)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.max_pending is not None and args.max_pending < 0:
        parser.error("--max-pending must be nonnegative")
    if args.provider == "openai" and args.credential_json is None:
        parser.error("--provider openai requires --credential-json")
    if args.provider != "openai" and (args.credential_json is not None or args.openai_relay is not None):
        parser.error("Credential and relay options require --provider openai")
    try:
        return _run(args)
    except (CredentialError, OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())
