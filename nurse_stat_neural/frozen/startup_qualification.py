"""Screen executed controls and qualify each branch on independent observations."""

from dataclasses import asdict, dataclass

from .nurse_unified_cbn import Trial, qualify_cbn
from .nurse_unified_evidence import IdentityControl, Verdict, qualify_attribution
from .nurse_unified_runtime import propagation_decision
from .nurse_vaccine_bn import loggable_tables
from .startup_plan import BLOCKS, _notes, bounds, control_requests, pack, seal, verify
from .startup_runtime import attribution_for, read_observations, runtime_plan, startup_rank


@dataclass(frozen=True)
class Frame:
    window: tuple
    covered: dict
    observations: tuple

    @staticmethod
    def read(row, reference):
        window = bounds(row["window"])
        index = read_observations(row["observations"], reference)
        observations = tuple(r for r in index.available(reference, *window) if r.available_at < window[1])
        return Frame(window, row["covered"], observations)

    def reading(self, binding):
        observer, signal = binding["observer"], binding["signal"]
        if observer not in self.covered.get(signal, ()):
            raise ValueError(f"Coverage missing for {observer}/{signal}")
        values = {row.positive for row in self.observations if row.observer == observer and row.signal == signal}
        if len(values) != 1:
            raise ValueError(f"Missing or conflicting readings for {observer}/{signal}")
        return values.pop()


@dataclass(frozen=True)
class Control:
    reference: str
    target: str | None
    started: float
    restored: float
    normal: Frame
    active: Frame
    recovery: Frame
    initial: tuple


def _control(expected, row):
    if any(row[key] != expected[key] for key in ("scope", "plan_sha256", "template", "block", "action", "target")):
        raise ValueError("Receipt disagrees with the sealed action")
    if (row["executed"] is not True or row["restored"] is not True or row["golden_before"] != "healthy"
            or row["golden_after"] != "healthy" or (row["target"] is not None and not row["target_identity"])
            or not row["action_reference"] or not row["reference"]):
        raise ValueError("Missing verified action, identity, or recovery")
    reference = row["reference"]
    frames = [Frame.read(row[phase], reference) for phase in ("normal", "active", "recovery")]
    started, restored = bounds((row["started_at"], row["restored_at"]))
    normal, active, recovery = frames
    if not normal.window[1] <= started <= active.window[0] < active.window[1] <= restored <= recovery.window[0]:
        raise ValueError("Control observations are outside the action or recovery phase")
    initial = tuple(row["initial"])
    if not initial or len(set(initial)) != len(initial) or (row["target"] is not None and row["target"] not in initial):
        raise ValueError("Verified cause is absent from the statistical order")
    return Control(reference, row["target"], started, restored, normal, active, recovery, initial)


def _controls(plan, receipts):
    expected = {(row["template"], row["block"], row["target"]): row for row in control_requests(plan)}
    received, good, unresolved, unsafe = {}, {}, {}, []
    references, actions, observations = set(), set(), set()
    for row in receipts:
        key = (row["template"], row["block"], row["target"])
        if key not in expected or key in received:
            raise ValueError("Unexpected or duplicate control receipt")
        action_reference = row.get("action_reference")
        if row["reference"] in references or (action_reference and action_reference in actions):
            raise ValueError("A control receipt or action cannot serve as independent evidence twice")
        references.add(row["reference"])
        if action_reference:
            actions.add(action_reference)
        if row.get("executed") is not False and row.get("restored") is not True:
            unsafe.append(key)
        received[key] = row
    exposures = []
    for key, request in expected.items():
        if key not in received:
            unresolved[key] = "missing_receipt"
            continue
        try:
            control = _control(request, received[key])
            if control.normal.window[0] < plan["baseline_end"]:
                raise ValueError("A control reuses pre-plan healthy observation time")
        except (KeyError, TypeError, ValueError) as error:
            unresolved[key] = str(error)
            continue
        good[key] = control
        available = {row.reference for frame in (control.normal, control.active, control.recovery)
                     for row in frame.observations}
        if available & observations:
            raise ValueError("A captured observation is reused in a different control")
        observations.update(available)
        exposures.append((control.normal.window[0], control.recovery.window[1]))
    # A valid capture cannot depend on a simultaneous treatment in this batch.
    exposures.sort()
    if any(right[0] < left[1] for left, right in zip(exposures, exposures[1:])):
        raise ValueError("Control capture windows overlap")
    return good, unresolved, unsafe


def _attr_decision(rule, trial, *, masked=False, recovery=False):
    active = trial.recovery if recovery else trial.active
    return attribution_for(rule, trial.normal.observations, active.observations, trial.initial,
                           trial.normal.covered, masked=masked)


def _attribution(item, arms, signal, target, min_events, min_observers):
    reporters = sorted({row["observer"] for row in item["bindings"]
                        if row["signal"] == signal and target in row["sources"] and row["observer"] != target})
    if not reporters or len(item["actions"]) < 2:
        raise ValueError("No observed caller or independent alternative assignment")
    positive = arms["development", target]
    wrong = next(arms["development", name] for name in item["actions"] if name != target)

    def identities(trial):
        return tuple(sorted({name for row in trial.active.observations
                             if row.signal == signal and row.observer in reporters and row.positive
                             for name in row.subjects}))

    qualified = qualify_attribution(signal, (
        IdentityControl("positive", positive.reference, target, identities(positive)),
        IdentityControl("wrong_target", wrong.reference, target, identities(wrong)),
        IdentityControl("masked", positive.reference + "#masked", target, ()),
    ), min_events=min_events, min_observers=min_observers)
    rule = {"template": item["id"], "target": target, "reporters": reporters, "rule": asdict(qualified)}
    for block in BLOCKS:
        for assignment in [None, *item["actions"]]:
            trial = arms[block, assignment]
            for frame in (trial.normal, trial.active, trial.recovery):
                if not set(reporters) <= set(frame.covered.get(signal, [])):
                    raise ValueError(f"Incomplete {block} identity coverage")
            decision = _attr_decision(rule, trial)
            supported = decision.verdict == Verdict.SUPPORTED
            if supported != (assignment == target):
                raise ValueError(f"Unexpected {block} identity result: {decision.reason}")
            if (_attr_decision(rule, trial, masked=True).verdict == Verdict.SUPPORTED
                    or _attr_decision(rule, trial, recovery=True).verdict == Verdict.SUPPORTED):
                raise ValueError(f"{block} masked or recovery arm incorrectly supports target")
    return rule | {"confirmation_refs": [arms["confirmation", name].reference for name in [None, *item["actions"]]]}


def _propagation(item, arms):
    treatments = {f"cause_{i}": (name,) for i, name in enumerate(item["actions"])}
    sources = {members[0]: key for key, members in treatments.items()}
    bindings = {f"effect_{i}": row for i, row in enumerate(item["bindings"]) if set(row["sources"]) & sources.keys()}
    graph = dict.fromkeys(treatments, ())
    graph.update({key: tuple(sorted(sources[name] for name in set(row["sources"]) & sources.keys()))
                  for key, row in bindings.items()})
    effects = {source: tuple(key for key in bindings if source in graph[key]) for source in treatments}
    if len(graph) > 8:
        raise ValueError("Observed context exceeds the bounded CBN graph; partition its observable context")

    def trial(block, target):
        control = arms[block, target]
        assignment = sources.get(target)
        states = [
            dict.fromkeys(treatments, False) | {name: frame.reading(row) for name, row in bindings.items()}
            for frame in (control.normal, control.active, control.recovery)
        ]
        if assignment:
            states[1][assignment] = True
        observed = {(bindings[name]["observer"], bindings[name]["signal"]) for name in effects.get(assignment, ())
                    if not states[0][name] and states[1][name]}
        first_effect = min((row.observed_at for row in control.active.observations if row.positive
                            and (row.observer, row.signal) in observed), default=None)
        return Trial(block, control.reference, item["id"], assignment, treatments.get(assignment, ()),
                     control.started, first_effect, control.restored, *states)

    assignments = [None, *item["actions"]]
    fitted = qualify_cbn(graph, treatments, effects, [trial("development", name) for name in assignments])
    profile = {"template": item["id"], "inputs": list(item["actions"]),
               "sources": fitted.sources, "effects": fitted.effects, "references": fitted.references,
               "graph": [{"variable": name, "parents": parents} for name, parents in graph.items()],
               "tables": loggable_tables(graph, fitted.tables),
               "bindings": [{"variable": name, "observer": row["observer"], "signal": row["signal"]}
                            for name, row in bindings.items()]}
    compiled = runtime_plan(profile)
    # Check whether confirmation independently supports the assigned cause and rejects
    # the sham, with the same online evidence interface used for an incident.
    for target in assignments:
        control = arms["confirmation", target]
        held = trial("confirmation", target)
        sham = trial("confirmation", None)
        if (held.healthy != sham.healthy or held.recovery != held.healthy
                or (target is not None and (held.first_effect_at is None or not any(
                    held.active[name] and not sham.active[name] for name in effects[held.assignment])))):
            raise ValueError("Independent propagation response or recovery did not match")
        decision = propagation_decision(compiled, control.active.observations, control.initial)
        if ((target is None and decision.verdict == Verdict.SUPPORTED)
                or (target is not None and (decision.verdict != Verdict.SUPPORTED or decision.candidate != target))
                or propagation_decision(compiled, control.recovery.observations, control.initial).verdict == Verdict.SUPPORTED):
            raise ValueError(f"Independent propagation rejected: {decision.reason}")
    return profile | {"confirmation_refs": [arms["confirmation", name].reference for name in assignments]}


def _screen(item, arms, profile, add):
    for target in [None, *item["actions"]]:
        trial = arms["development", target]
        capture = {"scope": profile["scope"], "case_id": trial.reference,
                   "reference": trial.normal.window, "incident": trial.active.window,
                   "normal_covered": trial.normal.covered,
                   "observations": [{key: value for key, value in asdict(row).items() if key != "case_id"}
                                    for frame in (trial.normal, trial.active) for row in frame.observations]}
        result = startup_rank(profile, trial.reference, trial.initial, capture)
        combined = result["rankings"]["both"]
        detail = {"control": trial.reference, "assigned": target, "initial": trial.initial[:5],
                  "support": {name: result[name] for name in ("attribution", "propagation")},
                  "positive_observations": [
                      {"observer": row.observer, "subjects": row.subjects, "signal": row.signal,
                       "reference": row.reference}
                      for row in trial.active.observations if row.positive
                  ][:8]}
        if target is not None and trial.initial[0] != target:
            add(item, "shared", "statistical_rank_missed_assigned_cause", detail)
        if target is not None and combined.index(target) > trial.initial.index(target):
            add(item, "shared", "combined_rank_regression", detail)
        if "explanation" in result:
            add(item, "shared", "conflicting_attribution_and_propagation", detail)
        if target is not None and any(
                row.positive and row.observer != target and row.subjects == (target,) for row in trial.active.observations):
            add(item, "attribution", "symptom_observed_at_another_component", detail)
        if any(row["candidate"] not in (None, target) for row in detail["support"].values()):
            add(item, "shared", "support_for_wrong_assignment_or_sham", detail)


def qualify(plan, receipts, *, reply=None, min_events=2, min_observers=1):
    """Publish independently supported profile pieces and send only screened groups to review."""
    verify(plan, "startup-plan")
    if (type(min_events) is not int or min_events < 2 or type(min_observers) is not int
            or not 1 <= min_observers <= min_events):
        raise ValueError("Invalid qualification thresholds")
    if (receipts["closed"] is not True
            or (receipts["scope"], receipts["plan_sha256"]) != (plan["scope"], plan["sha256"])):
        raise ValueError("Receipts must come from the completed deployment-scoped control batch")
    good, unresolved, unsafe = _controls(plan, receipts["controls"])
    unsafe_templates = {key[0] for key in unsafe}
    groups = {}

    def add(item, branch, issue, detail):
        key = (item["mechanism"], branch, issue)
        group = groups.setdefault(key, {"mechanism": key[0], "branch": branch, "issue": issue,
                                        "count": 0, "templates": set(), "examples": []})
        group["count"] += 1
        group["templates"].add(item["id"])
        if len(group["examples"]) < 3:
            group["examples"].append({"template": item["id"], "detail": detail})

    bank = {"attribution": [], "propagation": []}
    eligible = []
    for item in plan["planned"]:
        if unsafe:
            reason = "unconfirmed_action_recovery" if item["id"] in unsafe_templates else "batch_recovery_unconfirmed"
            add(item, "shared", reason, "Restore the deployment before qualifying controls from this batch.")
            continue
        keys = [(item["id"], block, target) for block in BLOCKS for target in [None, *item["actions"]]]
        missing = [key for key in keys if key in unresolved]
        if missing:
            for key in missing:
                add(item, "shared", "unresolved_control",
                    {"block": key[1], "target": key[2], "reason": unresolved[key]})
            continue
        arms = {(key[1], key[2]): good[key] for key in keys}
        eligible.append((item, arms))
        if "attribution" in item["branches"]:
            pairs = sorted({(row["signal"], target) for row in item["bindings"]
                            for target in row["sources"] if target in item["actions"]})
            for signal, target in pairs:
                try:
                    bank["attribution"].append(_attribution(item, arms, signal, target, min_events, min_observers))
                except ValueError as error:
                    add(item, "attribution", "identity_or_negative_control_unqualified",
                        {"signal": signal, "target": target, "reason": str(error)})
        if "propagation" in item["branches"]:
            try:
                bank["propagation"].append(_propagation(item, arms))
            except ValueError as error:
                add(item, "propagation", "propagation_control_unqualified", str(error))

    profile = pack("startup-profile", plan["scope"], **bank, plan_sha256=plan["sha256"],
                   receipts_sha256=seal(receipts), mode="qualified_branches" if any(bank.values()) else "statistical_only")
    for item, arms in eligible:
        _screen(item, arms, profile, add)
    screened = {"/".join(key): row | {"templates": sorted(row["templates"])} for key, row in sorted(groups.items())}
    review = {}
    if reply and screened:
        # The model receives grouped development evidence and qualification outcomes.
        # It has no say in which configurations qualify.
        shortlist = dict(list(screened.items())[:30])
        review = _notes(reply("startup_review", {"groups": shortlist, "total_groups": len(screened)}), set(shortlist))
    return profile, pack("startup-review", plan["scope"], plan_sha256=plan["sha256"],
                         receipts_sha256=profile["receipts_sha256"], screened=screened, notes=review,
                         planned_controls=plan["reserved_arms"], verified_controls=len(good), unresolved_controls=len(unresolved),
                         unconfirmed_recovery=len(unsafe),
                         qualified={key: len(items) for key, items in bank.items()})
