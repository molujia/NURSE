"""Plan, screen and publish cold-start investigation controls."""

from argparse import ArgumentParser
from functools import partial
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .protocol_evidence import load
from .startup_plan import control_requests, make_plan, pack, verify
from .startup_qualification import qualify


def _save(path, value):
    """Publish a whole artifact once, leaving existing artifacts intact."""
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    handle = NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8", newline="\n")
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(data)
        if os.name == "nt":
            temporary.rename(path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def published_profile(result):
    verify(result, "startup-qualification")
    profile, review = result["profile"], result["review"]
    verify(profile, "startup-profile")
    verify(review, "startup-review")
    if any(profile[key] != review[key] for key in ("scope", "plan_sha256", "receipts_sha256")) or (
            result["scope"] != profile["scope"]):
        raise ValueError("Profile and review do not belong to the same qualification")
    for branch in ("attribution", "propagation"):
        if review["qualified"][branch] != len(profile[branch]):
            raise ValueError("Published profile disagrees with qualification counts")
    return profile


def main():
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    plan = stages.add_parser("plan", help="Seal the batch before any controls run")
    plan.add_argument("--scope", required=True)
    plan.add_argument("--healthy", required=True, type=Path)
    plan.add_argument("--inventory", required=True, type=Path)
    plan.add_argument("--trace-manifest", type=Path, help="Discover calls directly from complete healthy trace captures")
    plan.add_argument("--guidance", type=Path)
    requests = stages.add_parser("requests", help="Export typed control requests for the deployment adapter")
    requests.add_argument("--plan", required=True, type=Path)
    screen = stages.add_parser("qualify", help="Screen returned receipts and fit independently confirmed configurations")
    screen.add_argument("--plan", required=True, type=Path)
    screen.add_argument("--receipts", required=True, type=Path)
    publish = stages.add_parser("publish", help="Export a qualified ranking profile")
    publish.add_argument("--qualification", required=True, type=Path)
    for stage in (plan, requests, screen, publish):
        stage.add_argument("--out", required=True, type=Path)
    for stage in (plan, screen):
        stage.add_argument("--policy", type=Path, help="JSON with stage-specific policy overrides")
        stage.add_argument("--credential-json", type=Path, help="Opt in to batched model notes")
        stage.add_argument("--model", default="gpt-4o-mini")
        stage.add_argument("--relay-socket", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output path already exists")
    client = None
    if getattr(args, "credential_json", None):
        from ..agents import OpenAIAgents
        from ..credentials import read_json_key

        client = OpenAIAgents(partial(read_json_key, args.credential_json), args.model, relay_path=args.relay_socket)
    reply = client.reply if client else None
    policy = load(args.policy) if getattr(args, "policy", None) else {}
    try:
        if args.stage == "plan":
            inventory = load(args.inventory)
            if args.trace_manifest:
                from .observation_statistics import call_inventory

                if "calls" in inventory:
                    parser.error("Choose either normalized inventory calls or a trace manifest")
                inventory["calls"] = call_inventory(args.trace_manifest)["calls"]
            result = make_plan(args.scope, load(args.healthy), inventory, reply=reply,
                               guidance=load(args.guidance) if args.guidance else [], **policy)
            if client:
                content = {key: value for key, value in result.items() if key not in ("schema", "kind", "scope", "sha256")}
                result = pack("startup-plan", args.scope, **content, provider_usage=client.calls)
        elif args.stage == "requests":
            result = list(control_requests(load(args.plan)))
        elif args.stage == "qualify":
            profile, review = qualify(load(args.plan), load(args.receipts), reply=reply, **policy)
            result = pack("startup-qualification", profile["scope"], profile=profile, review=review,
                          provider_usage=client.calls if client else [])
        else:
            result = published_profile(load(args.qualification))
        _save(args.out, result)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(2, f"{args.stage}: {error}\n")


if __name__ == "__main__":
    main()
