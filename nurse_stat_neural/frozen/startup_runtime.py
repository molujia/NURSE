"""Apply deployment-scoped rules without calling a model or an executor."""

from .nurse_unified_cbn import CausalProfile, assemble_ranking
from .nurse_unified_evidence import AttributionRule, Decision, EvidenceIndex, Observation, Verdict, attribute
from .nurse_unified_runtime import RuntimePlan, SignalBinding, propagation_decision
from .runtime import serialize
from .startup_plan import bounds, verify


def read_observations(rows, case):
    return EvidenceIndex(Observation(case_id=case, **(row | {"subjects": tuple(row["subjects"])}))
                         for row in rows)


def runtime_plan(profile):
    graph = {row["variable"]: tuple(row["parents"]) for row in profile["graph"]}
    tables = {name: {tuple(row["parent_values"]): row for row in rows["states"]}
              for name, rows in profile["tables"].items()}
    causal = CausalProfile(graph, tables, profile["sources"], profile["effects"], tuple(profile["references"]))
    return RuntimePlan(causal=causal, bindings=tuple(SignalBinding(**row) for row in profile["bindings"]))


def attribution_for(profile, normal, active, initial, covered, *, masked=False):
    rule = AttributionRule(**profile["rule"])
    reporters = set(profile["reporters"])
    normal = [row for row in normal if row.observer in reporters]
    active = [row for row in active if row.observer in reporters]
    if masked:
        from dataclasses import replace

        active = [replace(row, subjects=()) for row in active]
    decision = attribute(rule, normal, active, initial, normal_reporters=reporters & set(covered.get(rule.signal, [])))
    if decision.verdict == Verdict.SUPPORTED and decision.candidate != profile["target"]:
        return Decision(Verdict.REFUTED, None, "outside_qualified_identity", decision.references)
    return decision


def combine(decisions, branch):
    supported = [row for row in decisions if row.verdict == Verdict.SUPPORTED]
    names = {row.candidate for row in supported}
    if len(names) == 1:
        return Decision(Verdict.SUPPORTED, names.pop(), f"qualified_{branch}",
                        tuple(sorted({ref for row in supported for ref in row.references})))
    if len(names) > 1:
        return Decision(Verdict.INSUFFICIENT, None, f"competing_{branch}_profiles",
                        tuple(sorted({ref for row in supported for ref in row.references})))
    return Decision(Verdict.INSUFFICIENT, None, f"no_qualified_{branch}_evidence")


def startup_rank(profile, case_id, initial, capture=None):
    verify(profile, "startup-profile")
    attr, prop = [], []
    if capture is not None:
        if (capture["scope"], capture["case_id"]) != (profile["scope"], case_id):
            raise ValueError("Runtime evidence must match the frozen deployment scope and case")
        reference, incident = bounds(capture["reference"]), bounds(capture["incident"])
        if reference[1] > incident[0]:
            raise ValueError("Reference and incident windows must be disjoint")
        index = read_observations(capture["observations"], case_id)
        normal = [row for row in index.available(case_id, *reference) if row.available_at < reference[1]]
        active = [row for row in index.available(case_id, *incident) if row.available_at < incident[1]]
        attr = [attribution_for(row, normal, active, initial, capture["normal_covered"])
                for row in profile["attribution"]]
        prop = [propagation_decision(runtime_plan(row), active, initial) for row in profile["propagation"]]
    attribution = combine(attr, "attribution")
    propagation = combine(prop, "propagation")
    return assemble_ranking(initial, attribution, propagation) | {
        "attribution": serialize(attribution), "propagation": serialize(propagation),
        "profile_sha256": profile["sha256"], "provider_calls": 0,
    }
