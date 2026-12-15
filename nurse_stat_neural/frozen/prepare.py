"""Prepare candidate investigations and prefer independently qualified defaults."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from . import PROFILE_PATH
from .nurse_vaccine_bn import loggable_tables
from .observation_statistics import TopicPolicy, call_inventory, select_topics
from .protocol_evidence import load, rpc_evidence, window
from .runtime import compatible_window, qualification


REFERENCE_PATH = Path(__file__).with_name("sregym-reference.json")
# Fingerprints bind previously checked development artifacts, independently of
# filenames or benchmark labels in their enclosing directory.
REGISTERED_PROOFS = {
    "protocol": {
        "qualified-profile.json": "32ed8300540dfe8dbb5dea46450158468afc9538be94c0b642b4dacc5f60f06c",
        "predictions.controls.json": "b33359a2610bcddaecbffd7bb6fbed27e1245d684375d412f2b254f0ca9f4585",
    },
    "sregym": {
        "sregym-qualified-reference-profile.json": "02bbb43a58ea96f9bc1313a8b7d4260af5f2db3569a7a4c0f32defd9a8c31505",
        "sregym-symptom-02-bundle.json": "b8945cf69bad655443d71706dc6ff1376f65e9d86b79be70df127904b01319be",
    },
    "aiopslab": {
        "calibration-05-qualified.json": "6b9215ecc150a24194d974e8bbe904b64c9b75ecae1108dba4aabc3319b70168",
    },
}


def _observation_hash(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def registered_defaults(directory):
    """Restore only reference presets with their full original qualification receipts."""
    if directory is None:
        return {}, {}
    defaults, provenance = {}, {}
    core = load(PROFILE_PATH)
    for component, expected in REGISTERED_PROOFS.items():
        observed = {}
        for name, digest in expected.items():
            path = directory / name
            if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
                observed[name] = digest
        if observed != expected:
            continue
        if component == "protocol":
            if core["protocol_source_profile_sha256"] != observed["qualified-profile.json"]:
                raise ValueError("The shipped protocol defaults differ from their source receipt")
            defaults[component] = core
        elif component == "sregym":
            reference = load(REFERENCE_PATH)
            if (reference["reference_sha256"] != observed["sregym-qualified-reference-profile.json"]
                    or reference["rule_bundle_sha256"] != observed["sregym-symptom-02-bundle.json"]):
                raise ValueError("The shipped SREGym defaults differ from their source receipts")
            defaults[component] = reference
        else:
            accepted = load(directory / "calibration-05-qualified.json")["accepted"]
            options = core["aiopslab_reference_options"]
            for row in options.values():
                saved = accepted[row["choice"]]["parameters"]
                active = {name: value for name, value in saved.items() if name != "log_margin"}
                if active != row["parameters"]:
                    raise ValueError("The shipped AIOpsLab defaults differ from their source receipt")
            defaults[component] = options
        provenance[component] = {"origin": "registered_qualification", "receipts": observed,
                                 "profile_sha256": _observation_hash(defaults[component])}
    return defaults, provenance


def _qualified_protocol_edge(directory):
    """Derive one repeated caller/peer/operation from the matched development arms."""
    observed = set()
    for block in ("block-1", "block-2"):
        for arm in ("caller", "callee"):
            folder = directory / block / arm
            normal = window(folder, "healthy", live=True)
            active = window(folder, "active", live=True)
            if normal is None or active is None:
                raise ValueError("Missing observation windows for a protocol contrast")
            eligible = set(compatible_window(normal)) & set(compatible_window(active))
            found = rpc_evidence(normal, active, eligible)
            if len(found) != 1:
                raise ValueError("A protocol contrast does not resolve to one observed call")
            item, = found
            observed.add((item.caller, item.peer, *item.operation))
    if len(observed) != 1:
        raise ValueError("The held-back protocol block did not repeat the development edge")
    return observed.pop()


def _requalify_protocol(directory, edge):
    caller, peer, *operation = edge
    attr, causal, heldback = qualification(directory, {"caller": caller, "peer": peer})
    return {
        "attribution": asdict(attr),
        "propagation": {"effects": causal.effects, "references": causal.references,
                        "sources": causal.sources, "tables": loggable_tables(causal.graph, causal.tables)},
    }, {"origin": "requalified_controls", "call": [caller, peer, "grpc", *operation],
        "held_back_controls": heldback}


def prepare(inventory, healthy_report, *, receipts=None, protocol_controls=None, policy=TopicPolicy()):
    plan = select_topics(inventory, healthy_report, policy)
    defaults, provenance = registered_defaults(receipts)
    if protocol_controls is None and receipts is not None and (receipts / "protocol-controls").is_dir():
        protocol_controls = receipts / "protocol-controls"
    if protocol_controls is not None:
        edge = _qualified_protocol_edge(protocol_controls)
        call = [edge[0], edge[1], "grpc", *edge[2:]]
        matched = next((topic for topic in plan["planned"] if topic.get("path") == call), None)
        if "protocol" in defaults or matched is not None:
            profile, proof = _requalify_protocol(protocol_controls, edge)
            proof["profile_sha256"] = _observation_hash(profile)
            if "protocol" in defaults:
                compiled = {key: defaults["protocol"][key] for key in ("attribution", "propagation")}
                if _observation_hash(compiled) != proof["profile_sha256"]:
                    raise ValueError("Requalified controls differ from the registered protocol defaults")
                provenance["protocol"]["independent_requalification"] = proof
            else:
                defaults["protocol"], provenance["protocol"] = profile, proof
            if matched is not None:
                matched["state"] = "qualified_from_matched_controls"
                matched["qualification_profile_sha256"] = proof["profile_sha256"]
        else:
            plan["unselected_control_call"] = call
    plan["remaining_control_arms"] = sum(topic["max_control_arms"] for topic in plan["planned"]
                                         if topic["state"] == "requires_qualified_controls")
    return {
        "schema": 1, "topic_plan": plan, "profiles": defaults, "provenance": provenance,
        "input_sha256": {"calls": _observation_hash(inventory), "statistics": _observation_hash(healthy_report)},
        "provider_calls": 0,
    }


def load_preparation(path):
    prepared = load(path)
    if prepared.get("schema") != 1 or prepared["profiles"].keys() != prepared["provenance"].keys():
        raise ValueError("Unknown or inconsistent preparation receipt")
    for name, profile in prepared["profiles"].items():
        if _observation_hash(profile) != prepared["provenance"][name]["profile_sha256"]:
            raise ValueError(f"The prepared {name} profile differs from its seal")
    return prepared


def main():
    parser = ArgumentParser(description=__doc__)
    calls = parser.add_mutually_exclusive_group(required=True)
    calls.add_argument("--trace-manifest", type=Path)
    calls.add_argument("--call-inventory", type=Path, help="Reuse a normalized capture inventory")
    parser.add_argument("--healthy-report", type=Path, help="Defaults to healthy-statistics.json in the capture directory")
    parser.add_argument("--receipts", type=Path, help="Defaults to qualification/ in the capture directory")
    parser.add_argument("--protocol-controls", type=Path, help="Requalify from completed matched controls")
    parser.add_argument("--policy", type=Path, help="Override the defaults for an isolated experiment")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    policy = TopicPolicy(**load(args.policy)) if args.policy else TopicPolicy()
    inventory = call_inventory(args.trace_manifest) if args.trace_manifest else load(args.call_inventory)
    capture = (args.trace_manifest or args.call_inventory).parent
    healthy_report = args.healthy_report or capture / "healthy-statistics.json"
    receipts = args.receipts or capture / "qualification"
    output = prepare(inventory, load(healthy_report), receipts=receipts,
                     protocol_controls=args.protocol_controls, policy=policy)
    with args.out.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(output, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
