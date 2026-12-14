"""Fit causal profiles from verified controls and rank competing root explanations."""

from dataclasses import dataclass
from math import isfinite, log, prod

from .nurse_unified_evidence import Decision, Verdict
from .nurse_vaccine_bn import WindowObservation, fit, validate_graph


@dataclass(frozen=True)
class Trial:
    block: str
    reference: str
    scope: str
    assignment: str | None
    members: tuple[str, ...]
    treatment_at: float
    first_effect_at: float | None
    recovered_at: float
    healthy: dict[str, bool]
    active: dict[str, bool]
    recovery: dict[str, bool]


@dataclass(frozen=True)
class CausalProfile:
    graph: dict
    tables: dict
    sources: dict[str, str]
    effects: dict[str, tuple[str, ...]]
    references: tuple[str, ...]


def _descendants(graph, source):
    downstream = {source}
    for target, parents in graph.items():
        if downstream.intersection(parents):
            downstream.add(target)
    return downstream - {source}


def qualify_cbn(graph, treatments, effects, trials):
    """Compile a local causal model only from qualified treatment and sham blocks."""
    validate_graph(graph)
    if len(graph) > 8 or not treatments or set(effects) != set(treatments):
        raise ValueError("Expected a bounded graph and a response contract per treatment")
    for variable, members in treatments.items():
        if (variable not in graph or not members or len(set(members)) != len(members)
                or not effects[variable] or not set(effects[variable]) <= _descendants(graph, variable)
                or set(effects[variable]).intersection(treatments)):
            raise ValueError("A treatment has no valid prospective effect")
        if len(members) > 1 and (variable in members or set(members).intersection(graph)):
            raise ValueError("Represent a compound treatment as a distinct variable")

    by_scope = {}
    references = set()
    blocks = set()
    for trial in trials:
        if not all((trial.block, trial.reference, trial.scope)) or trial.reference in references:
            raise ValueError("Trial identity is missing or duplicated")
        block_arm = (trial.scope, trial.block, trial.assignment)
        if block_arm in blocks:
            raise ValueError("A matched block must contribute once per arm")
        blocks.add(block_arm)
        if (any(set(frame) != set(graph) for frame in (trial.healthy, trial.active))
                or not set(trial.recovery) <= set(graph)
                or any(type(value) is not bool for frame in (trial.healthy, trial.active, trial.recovery)
                       for value in frame.values())):
            raise ValueError("Incomplete or invalid trial observations")
        assignment = trial.assignment
        if (assignment is not None and assignment not in treatments) or trial.members != treatments.get(assignment, ()):
            raise ValueError("Treatment was not verified as registered")
        if (not all(isfinite(value) for value in (trial.treatment_at, trial.recovered_at))
                or trial.treatment_at >= trial.recovered_at
                or (assignment is not None and (trial.first_effect_at is None
                    or not trial.treatment_at < trial.first_effect_at < trial.recovered_at))
                or any(trial.healthy[name] or trial.recovery.get(name) is not False for name in treatments)
                or any(trial.active[name] != (name == assignment) for name in treatments)):
            raise ValueError("Invalid treatment direction, recovery or assignment")
        for name in {item for response in effects.values() for item in response}:
            if trial.recovery.get(name) != trial.healthy[name]:
                raise ValueError("Reference response did not recover")
        by_scope.setdefault(trial.scope, {}).setdefault(assignment, []).append(trial)
        references.add(trial.reference)

    qualified = {}
    matched = {}
    for scope, arms in by_scope.items():
        shams = arms.get(None, ())
        for source, response in effects.items():
            for trial in arms.get(source, ()):
                matching = [sham for sham in shams if sham.block == trial.block and sham.healthy == trial.healthy]
                if (matching and any(not trial.healthy[name] and trial.active[name]
                                     and all(not sham.active[name] for sham in matching) for name in response)):
                    qualified.setdefault(source, set()).add((scope, trial.block))
                    matched[(scope, trial.block, source)] = trial
                    matched[(scope, trial.block, None)] = matching[0]
    if any(not qualified.get(source) for source in treatments):
        raise ValueError("A treatment lacks an independent matched sham and new effect")
    single = {members[0]: source for source, members in treatments.items() if len(members) == 1}
    if len(single) != sum(len(members) == 1 for members in treatments.values()):
        raise ValueError("A candidate has competing intervention definitions")
    windows = []
    for (scope, block, assignment), trial in matched.items():
        group = f"{scope}/{block}"
        # Treatment uses the same pre-treatment baseline as its sham. The sham
        # contributes that baseline once. Recovery qualifies the receipt.
        if assignment is None:
            windows.append(WindowObservation(group, "healthy", None, trial.healthy))
        windows.append(WindowObservation(group, "response", assignment, trial.active))
    return CausalProfile(dict(graph), fit(graph, windows, preserve_interventions=True), single,
                         {name: tuple(response) for name, response in effects.items()},
                         tuple(sorted(row.reference for row in matched.values())))


def _intervention_likelihood(profile, values):
    terms = []
    for node, parents in profile.graph.items():
        if node in profile.effects:
            continue
        cell = profile.tables[node].get(tuple(values[parent] for parent in parents))
        if cell is None:
            return None
        terms.append(cell["p"] if values[node] else 1 - cell["p"])
    return prod(terms)


def explain(profile, context, candidates, *, log_margin, references):
    """Score fixed, evidenced alternatives under the same context. Abstain on unknown rows."""
    if log_margin <= 0:
        raise ValueError("A positive margin is required")
    sources = set(profile.effects)
    if set(context) != set(profile.graph) - sources or any(type(value) is not bool for value in context.values()):
        return Decision(Verdict.INSUFFICIENT, None, "missing_decision_time_context")
    if not references or len(set(references)) != len(references):
        return Decision(Verdict.INSUFFICIENT, None, "missing_independent_effect_provenance")
    untreated = context | dict.fromkeys(sources, False)
    # All alternatives use the same assignment scope, including the sham.
    # No treatment can benefit merely from dropping its own propensity term.
    alternatives = [(None, _intervention_likelihood(profile, untreated))]
    for candidate, source in profile.sources.items():
        if candidate not in candidates:
            continue
        if not any(context[name] for name in profile.effects[source]):
            continue
        joint = _intervention_likelihood(profile, untreated | {source: True})
        alternatives.append((candidate, joint))
    if len(alternatives) < 2:
        return Decision(Verdict.INSUFFICIENT, None, "no_eligible_tested_candidate")
    if any(joint is None or joint <= 0 for _, joint in alternatives):
        return Decision(Verdict.INSUFFICIENT, None, "unqualified_parent_context")
    ordered = sorted(alternatives, key=lambda item: item[1], reverse=True)
    (candidate, best), (_, runner_up) = ordered[:2]
    if candidate is None:
        return Decision(Verdict.REFUTED, None, "untreated_explanation_preferred")
    if log(best) - log(runner_up) < log_margin:
        return Decision(Verdict.INSUFFICIENT, None, "competing_explanations")
    return Decision(Verdict.SUPPORTED, candidate, "unique_supported_intervention_explanation", tuple(sorted(references)))


def _competing_support(attribution, propagation):
    return (attribution.verdict == propagation.verdict == Verdict.SUPPORTED
            and attribution.candidate != propagation.candidate)


def ablations(initial, attribution, propagation):
    """Use identical eligible candidates and never accumulate credit for the same observation."""
    def promoted(decision):
        if decision.verdict != Verdict.SUPPORTED or decision.candidate not in initial:
            return tuple(initial)
        return (decision.candidate, *(candidate for candidate in initial if candidate != decision.candidate))

    initial = tuple(initial)
    attr = promoted(attribution)
    causal = promoted(propagation)
    if _competing_support(attribution, propagation):
        combined = initial
    else:
        combined = attr if attribution.verdict == Verdict.SUPPORTED else causal
    return {"empty": initial, "attribution": attr, "propagation": causal, "both": combined}


def assemble_ranking(initial, attribution, propagation):
    """Return the frozen rankings and record any unresolved inter-branch conflict."""
    result = {"rankings": ablations(initial, attribution, propagation)}
    if _competing_support(attribution, propagation):
        result["explanation"] = {
            "status": "conflicting_branch_support",
            "resolution": "retain_initial_order",
            "summary": (
                f"Evidence attribution supports {attribution.candidate!r} and propagation supports "
                f"{propagation.candidate!r}. The combined ranking retains the statistical order."
            ),
            "competing_support": {
                branch: {"candidate": decision.candidate, "reason": decision.reason,
                         "references": list(decision.references)}
                for branch, decision in (("attribution", attribution), ("propagation", propagation))
            },
        }
    return result
