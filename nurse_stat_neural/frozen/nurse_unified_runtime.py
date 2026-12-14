"""Run both evidence branches using the shared decision-time observation index."""

from dataclasses import dataclass

from .nurse_unified_cbn import CausalProfile, assemble_ranking, explain
from .nurse_unified_evidence import AttributionRule, Decision, Verdict, attribute


@dataclass(frozen=True)
class SignalBinding:
    variable: str
    observer: str
    signal: str


@dataclass(frozen=True)
class RuntimePlan:
    attribution: tuple[AttributionRule, ...] = ()
    causal: CausalProfile | None = None
    bindings: tuple[SignalBinding, ...] = ()
    log_margin: float = 0.1


def attribution_decision(rules, normal, incident, candidates, covered):
    results = [attribute(rule, normal, incident, candidates, normal_reporters=covered.get(rule.signal, ())) for rule in rules]
    supported = [decision for decision in results if decision.verdict == Verdict.SUPPORTED]
    if len({decision.candidate for decision in supported}) > 1:
        return Decision(Verdict.INSUFFICIENT, None, "competing_identity_rules")
    if supported:
        references = tuple(sorted({ref for decision in supported for ref in decision.references}))
        return Decision(Verdict.SUPPORTED, supported[0].candidate, "qualified_identity_rules", references)
    if results and all(decision.verdict == Verdict.REFUTED for decision in results):
        return Decision(Verdict.REFUTED, None, "all_identity_rules_refuted")
    return Decision(Verdict.INSUFFICIENT, None, "no_qualified_attribution_evidence")


def propagation_decision(plan, incident, candidates):
    if plan.causal is None:
        return Decision(Verdict.INSUFFICIENT, None, "no_causal_profile")
    if len({binding.variable for binding in plan.bindings}) != len(plan.bindings):
        raise ValueError("Each causal variable requires one signal binding")
    context = {}
    references = set()
    for binding in plan.bindings:
        matches = [row for row in incident if row.observer == binding.observer and row.signal == binding.signal]
        values = {row.positive for row in matches}
        if len(values) == 1:
            context[binding.variable] = next(iter(values))
            references.update(row.reference for row in matches)
    return explain(plan.causal, context, candidates, log_margin=plan.log_margin, references=tuple(sorted(references)))


def rank_evidence(case_id, initial, index, plan, *, reference, incident, normal_covered):
    """Evaluate qualified evidence against an already computed common initial order."""
    normal = tuple(row for row in index.available(case_id, *reference) if row.available_at < reference[1])
    active = tuple(row for row in index.available(case_id, *incident) if row.available_at < incident[1])
    attribution = attribution_decision(plan.attribution, normal, active, initial, normal_covered)
    propagation = propagation_decision(plan, active, initial)
    return assemble_ranking(initial, attribution, propagation) | {
        "attribution": attribution, "propagation": propagation,
    }


def evaluate_case(case_id, case, index, plan, *, normal_covered):
    """Score all arms with one eligible set and one authoritative cutoff."""
    from .nurse_unified_initial import initial_ranking

    initial = initial_ranking(case)
    return {"initial": initial} | rank_evidence(case_id, initial["ranking"], index, plan,
                                                 reference=(case.normal_start, case.normal_end),
                                                 incident=(case.anchor, case.end), normal_covered=normal_covered)
