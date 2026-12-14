"""Add two protocol-derived decisions to the existing frozen NURSE ranker."""

from dataclasses import asdict, replace
from pathlib import Path

from .protocol_evidence import MIN_LOGS, load, rpc_evidence, storage_evidence, window
from .nurse_unified_cbn import Trial, assemble_ranking, explain, qualify_cbn
from .nurse_unified_evidence import (
    Decision, IdentityControl, Observation, Verdict, attribute, qualify_attribution,
)


SIGNAL = "typed_store_rejection"
TREATMENTS = {"D_caller": ("caller",), "D_peer": ("peer",)}
GRAPH = {**dict.fromkeys(TREATMENTS, ()), **dict.fromkeys(("Y_failure", "Y_drift", "Y_terminal"), tuple(TREATMENTS))}
EFFECTS = {"D_caller": ("Y_failure", "Y_drift"), "D_peer": ("Y_failure", "Y_terminal")}
LOG_MARGIN = 0.1


def insufficient(reason):
    return Decision(Verdict.INSUFFICIENT, None, reason)


def storage_decision(case, reference, active, candidates, rule, *, masked=False):
    if rule is None:
        return insufficient("no_qualified_attribution_profile")
    if reference is None or active is None:
        return insufficient("missing_storage_windows")
    old, new, covered = storage_evidence(reference, active, candidates, masked=masked)

    def evidence(rows):
        return tuple(Observation(row.reference, case, row.observer, SIGNAL, row.time, row.time, (row.peer,)) for row in rows)

    return attribute(rule, evidence(old), evidence(new), candidates, normal_reporters=covered)


def observations_for_rpc(items):
    return {"Y_failure": bool(items), "Y_drift": any(row.transport_port_drift for row in items),
            "Y_terminal": any(row.peer_terminal_error for row in items)}


def causal_decision(reference, active, candidates, causal):
    if causal is None:
        return insufficient("no_qualified_causal_profile")
    if reference is None or active is None:
        return insufficient("missing_rpc_windows")
    items = rpc_evidence(reference, active, candidates)
    decisions = []
    for row in items:
        result = explain(causal, observations_for_rpc((row,)), ("caller", "peer"), log_margin=LOG_MARGIN,
                         references=row.references)
        if result.verdict == Verdict.SUPPORTED:
            decisions.append(replace(result, candidate={"caller": row.caller, "peer": row.peer}[result.candidate]))
    names = {decision.candidate for decision in decisions}
    if len(names) != 1:
        return insufficient("unresolved_or_competing_qualified_rpc_edges")
    references = tuple(sorted({ref for row in decisions for ref in row.references}))
    return Decision(Verdict.SUPPORTED, names.pop(), "qualified_cbn_transport_or_peer", references)


def compatible_window(frame):
    if frame is None:
        return ()
    return tuple(sorted({p["service"] for p in frame.pods.values() if p.get("service")}))


def qualification(directory, endpoints):
    terminal = load(directory / "terminal.json")
    if terminal["status"] != "PASS":
        raise ValueError("Development controls did not finish with recovery")
    if endpoints["caller"] == endpoints["peer"]:
        raise ValueError("Competing controls must use different registered endpoints")

    def read(block, arm):
        trial = directory / block / arm
        receipt = load(trial / "closed.json")
        if receipt["arm"] != arm or receipt["restoration"] is not True:
            raise ValueError("Intervention receipt is unresolved")
        phases = [window(trial, p, live=True) for p in ("healthy", "active", "recovery")]
        candidates = tuple(sorted(set.intersection(*(set(compatible_window(p)) for p in phases))))
        if not candidates:
            raise ValueError("Missing current eligible membership")
        return receipt, phases, candidates

    def unpack(block, arm):
        receipt, (normal, active, recovery), candidates = read(block, arm)
        initial = observations_for_rpc(rpc_evidence(normal, normal, candidates))
        effects = rpc_evidence(normal, active, candidates)
        if arm in {"caller", "callee"} and (len(effects) != 1 or
                (effects[0].caller, effects[0].peer) != (endpoints["caller"], endpoints["peer"])):
            raise ValueError(f"Unexpected development edge in {arm}")
        effect = observations_for_rpc(effects)
        reset = observations_for_rpc(rpc_evidence(normal, recovery, candidates))
        treatment = {"caller": "D_caller", "callee": "D_peer"}.get(arm)
        known = dict.fromkeys(TREATMENTS, False)
        return Trial(block, active.reference, "rpc-endpoint-control", treatment, TREATMENTS.get(treatment, ()),
                     receipt["started"], receipt["first_effect"], receipt["recovered_at"], initial | known,
                     effect | (known | ({treatment: True} if treatment else {})), reset | known)

    cbn = qualify_cbn(GRAPH, TREATMENTS, EFFECTS, [unpack("block-1", arm) for arm in ("sham", "caller", "callee")])

    def tags(block, arm, masked=False):
        receipt, (normal, active, _), candidates = read(block, arm)
        _, evidence, _ = storage_evidence(normal, active, candidates, masked=masked)
        targets = tuple(sorted({item.peer for item in evidence}))
        subject = {pod["service"] for pod in active.pods.values() if pod["uid"] == receipt.get("uid")}
        return receipt, active.reference, targets, subject

    receipt, positive, actual, subject = tags("block-1", "memory")
    if len(subject) != 1 or set(actual) != subject or receipt.get("counter_delta", 0) <= 0:
        raise ValueError("No unique qualified store rejection")
    expected, = subject
    _, wrong, alternate, _ = tags("block-1", "callee")
    _, masked, masked_targets, _ = tags("block-1", "memory", masked=True)
    rule = qualify_attribution(SIGNAL, (
        IdentityControl("positive", positive, expected, actual),
        IdentityControl("wrong_target", wrong, expected, alternate),
        IdentityControl("masked", masked + "#identity-fields-removed", expected, masked_targets),
    ), min_events=MIN_LOGS, min_observers=1)

    holdback = {}
    for arm in ("sham", "caller", "callee", "memory", "replica-guard"):
        receipt, (normal, active, recovery), candidates = read("block-2", arm)
        proposed = rpc_evidence(normal, active, candidates)
        attribution = storage_decision(arm, normal, active, candidates, rule)
        propagation = causal_decision(normal, active, candidates, cbn)
        if arm in {"caller", "callee"}:
            if len(proposed) != 1 or propagation.verdict != Verdict.SUPPORTED:
                raise ValueError(f"Independent CBN control did not resolve {arm}")
            edge, = proposed
            expected_role = "caller" if arm == "caller" else "peer"
            if ((edge.caller, edge.peer) != (endpoints["caller"], endpoints["peer"])
                    or propagation.candidate != endpoints[expected_role]):
                raise ValueError("Independent CBN selected the wrong endpoint")
        elif propagation.verdict == Verdict.SUPPORTED:
            raise ValueError(f"Unexpected propagation decision during {arm}")
        if arm in {"memory", "replica-guard"}:
            tested = {pod["service"] for pod in active.pods.values() if pod["uid"] == receipt["uid"]}
            if tested != {attribution.candidate} or receipt.get("counter_delta", 0) <= 0:
                raise ValueError(f"Independent store control did not resolve {arm}")
        elif attribution.verdict == Verdict.SUPPORTED:
            raise ValueError(f"Unexpected storage decision during {arm}")
        if (storage_decision(arm, normal, recovery, candidates, rule).verdict == Verdict.SUPPORTED
                or causal_decision(normal, recovery, candidates, cbn).verdict == Verdict.SUPPORTED):
            raise ValueError(f"Signals remained active after restoration for {arm}")
        holdback[arm] = {"attribution": serialize(attribution), "propagation": serialize(propagation),
                         "independent_receipt": active.reference, "restored": True}
    return rule, cbn, holdback


def serialize(answer):
    return asdict(answer) | {"verdict": answer.verdict.value}


def deserialize(row):
    return Decision(Verdict(row["verdict"]), row["candidate"], row["reason"], tuple(row["references"]))


def read_pair(directory):
    return window(directory, "normal"), window(directory, "incident")


def rank(case_id, initial, reference, active, rule, cbn, prior=None):
    """Apply new evidence only where the corresponding frozen branch abstains."""
    prior = prior or {}
    extra = {"attribution": storage_decision(case_id, reference, active, initial, rule),
             "propagation": causal_decision(reference, active, initial, cbn)}
    decisions = {}
    for label, proposed in extra.items():
        previous = deserialize(prior[label]) if label in prior else None
        decisions[label] = previous if previous and previous.verdict == Verdict.SUPPORTED else proposed
    return assemble_ranking(initial, decisions["attribution"], decisions["propagation"]) | {
        **{label: serialize(decision) for label, decision in decisions.items()},
        "new_decisions": {label: serialize(decision) for label, decision in extra.items()},
    }
