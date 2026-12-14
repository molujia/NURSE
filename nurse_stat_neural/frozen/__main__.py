"""Run frozen NURSE on one decision-time snapshot."""

from argparse import ArgumentParser
import json
from pathlib import Path

from . import PROFILE_PATH, load_profile
from .composition import choose_evidenced_order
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
    args = parser.parse_args()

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

    prior = load(args.prior) if args.prior else None
    if prior and (prior.get("scope", args.scope) != args.scope
                  or prior.get("rankings", {}).get("empty", initial) != initial):
        parser.error("Reference decisions must use the same scope and initial order")
    rule, causal = load_profile(PROFILE_PATH)
    reference, incident = read_pair(args.snapshot) if args.scope == "service" else (None, None)
    result = rank(args.case_id, initial, reference, incident, rule, causal, prior)
    if args.legacy_arms:
        legacy = load(args.legacy_arms)
        result["rankings"] = {arm: choose_evidenced_order(legacy[arm], order, initial)[0]
                              for arm, order in result["rankings"].items()}
    print(json.dumps(result | {"scope": args.scope, "provider_calls": 0}, allow_nan=False))


if __name__ == "__main__":
    main()
