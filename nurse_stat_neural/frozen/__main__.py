"""Run frozen NURSE on one decision-time snapshot."""

from argparse import ArgumentParser
import json
from pathlib import Path

from . import decode_profile, load_profile
from .composition import apply_reference_rankings
from .protocol_evidence import load
from .runtime import rank, read_pair


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--scope", choices=("service", "node"), required=True)
    parser.add_argument("--candidates", required=True, type=Path, help="JSON array of eligible names")
    parser.add_argument("--initial-order", type=Path, help="Reuse an already computed statistical ranking")
    parser.add_argument("--prior", type=Path, help="Qualified decisions from the reference evidence branches")
    parser.add_argument("--legacy-arms", type=Path, help="Integrated SREGym reference decisions by ablation")
    parser.add_argument("--preparation", type=Path, help="Use the profiles qualified by the offline preparation report")
    parser.add_argument("--startup-profile", type=Path, help="Use a published cold-start profile")
    parser.add_argument("--observations", type=Path, help="Normalized deployment-scoped evidence for a startup profile")
    args = parser.parse_args()
    if args.startup_profile and (args.preparation or args.prior or args.legacy_arms):
        parser.error("Select either the startup profile or the reference evidence inputs")
    if args.observations and not args.startup_profile:
        parser.error("--observations requires --startup-profile")

    candidates = load(args.candidates)
    if (not isinstance(candidates, list) or not candidates
            or not all(isinstance(name, str) and name for name in candidates)
            or len(set(candidates)) != len(candidates)):
        parser.error("Candidates must be a nonempty array of unique names")
    if args.initial_order:
        initial = load(args.initial_order)
        if (not isinstance(initial, list) or len(initial) != len(candidates)
                or not all(isinstance(name, str) for name in initial)
                or set(initial) != set(candidates)):
            parser.error("Initial order must be a permutation of candidates")
    else:
        from .initial import calibrated_initial

        initial = calibrated_initial(args.snapshot, args.scope, candidates)

    if args.startup_profile:
        from .startup_runtime import startup_rank

        result = startup_rank(load(args.startup_profile), args.case_id, initial,
                              load(args.observations) if args.observations else None)
        print(json.dumps(result | {"scope": args.scope}, allow_nan=False))
        return

    prior = load(args.prior) if args.prior else None
    if prior and (prior.get("scope", args.scope) != args.scope
                  or prior.get("rankings", {}).get("empty", initial) != initial):
        parser.error("Reference decisions must use the same scope and initial order")
    if args.preparation:
        from .prepare import load_preparation

        profiles = load_preparation(args.preparation)["profiles"]
        if args.legacy_arms and "sregym" not in profiles:
            parser.error("The preparation has no registered SREGym reference")
        if prior and not ({"sregym", "aiopslab"} & profiles.keys()):
            parser.error("The preparation has no registered reference profile for prior decisions")
        rule, causal = decode_profile(profiles["protocol"]) if "protocol" in profiles else (None, None)
    else:
        rule, causal = load_profile()
    reference, incident = read_pair(args.snapshot) if args.scope == "service" else (None, None)
    result = rank(args.case_id, initial, reference, incident, rule, causal, prior)
    if args.legacy_arms:
        result = apply_reference_rankings(result, load(args.legacy_arms), initial)
    print(json.dumps(result | {"scope": args.scope, "provider_calls": 0}, allow_nan=False))


if __name__ == "__main__":
    main()
