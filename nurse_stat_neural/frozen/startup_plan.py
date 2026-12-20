"""Prepare independent controls from a healthy deployment and its capability catalog."""

from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from json import dumps
from math import isfinite

from .observation_statistics import TopicPolicy


BRANCHES = ("attribution", "propagation")
BLOCKS = ("development", "confirmation")


def seal(value):
    return sha256(dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def pack(kind, scope, **fields):
    body = {"schema": 1, "kind": kind, "scope": scope, **fields}
    return body | {"sha256": seal(body)}


def verify(value, kind):
    if (value["schema"] != 1 or value["kind"] != kind or not value["scope"]
            or value["sha256"] != seal({key: row for key, row in value.items() if key != "sha256"})):
        raise ValueError(f"Invalid or modified {kind} artifact")


def bounds(value):
    start, end = value
    if not (isfinite(start) and isfinite(end) and start < end):
        raise ValueError("Expected a finite and increasing observation window")
    return start, end


def indexed(rows, field):
    result = {row[field]: row for row in rows}
    if len(result) != len(rows) or not all(isinstance(key, str) and key for key in result):
        raise ValueError(f"Expected unique, nonempty {field} values")
    return result


def healthy_statistics(healthy, policy):
    checks = indexed(healthy.get("checks", []), "id")
    windows = indexed(healthy.get("windows", []), "id").values()
    kept = {phase: [] for phase in BLOCKS}
    last_end = None
    for row in sorted(windows, key=lambda item: item["window"][0]):
        start, end = bounds(row["window"])
        if row["split"] not in kept or (last_end is not None and start < last_end):
            raise ValueError("Healthy development and confirmation windows must be disjoint")
        last_end = end
        if row["golden"] == "healthy" and row["complete"] is True:
            kept[row["split"]].append(row)
    result = {}
    for name in checks:
        phases = {}
        for phase, rows in kept.items():
            states = Counter(row["states"].get(name, "unknown") for row in rows)
            if set(states) - {"active", "inactive", "unknown"}:
                raise ValueError("Invalid healthy-window diagnostic state")
            active = states["active"]
            measured = active + states["inactive"]
            coverage = measured / len(rows) if rows else 0.0
            rate = active / measured if measured else None
            qualified = measured >= policy.min_measured_healthy_windows and coverage >= policy.min_healthy_coverage
            phases[phase] = {"eligible": len(rows), "measured": measured, "coverage": coverage,
                             "false_activation": rate, "qualified": qualified}
        result[name] = {"phases": phases, "qualified": all(row["qualified"] for row in phases.values())}
    return result, {phase: [row["id"] for row in rows] for phase, rows in kept.items()}, last_end


def _template(context, mechanism):
    sources = sorted({source for binding in context["bindings"] for source in binding["sources"]})
    actions = {source: mechanism["actions"][source] for source in sources if source in mechanism["actions"]}
    branches = [branch for branch in BRANCHES if branch in mechanism["branches"]]
    bindings = sorted(context["bindings"], key=lambda row: (row["observer"], row["signal"]))
    if len({(row["observer"], row["signal"]) for row in bindings}) != len(bindings):
        raise ValueError("Context bindings must uniquely identify an observed signal")
    for row in bindings:
        if not all(isinstance(key, str) and key for key in (row["observer"], row["signal"], *row["sources"])):
            raise ValueError("Invalid observed context identity")
    contract = {
        "context": context["id"], "mechanism": mechanism["id"], "branches": branches,
        "bindings": bindings, "actions": actions, "unsupported_sources": sorted(set(sources) - actions.keys()),
        "sham": mechanism["sham"], "calls_per_second": context.get("calls_per_second"),
        "statistics": sorted(set(context.get("statistics", []))),
    }
    validate_actions = list(actions.values()) + [contract["sham"]]
    if not all(isinstance(key, str) and key for key in validate_actions):
        raise ValueError("Use registered action IDs")
    return contract | {"id": seal([contract["context"], contract["mechanism"]])[:20]}


def _groups(planned, branch):
    groups = {}
    for item in planned:
        if branch in item["branches"]:
            group = groups.setdefault(item["mechanism"], {"contexts": 0, "examples": []})
            group["contexts"] += 1
            if len(group["examples"]) < 3:
                group["examples"].append({
                    "context": item["context"], "bindings": item["bindings"][:8],
                    "sources": list(item["actions"])[:8], "guidance": item.get("guidance"),
                })
    return groups


def discover_contexts(inventory):
    """Join observed client/server paths to typed telemetry bindings."""
    paths = {}
    neighbors = defaultdict(set)
    for row in inventory.get("calls", []):
        path = tuple(row["path"])
        count = row["observed_calls"]
        exposure = Fraction(row["exposure_seconds"])
        sampling = Fraction(row["sampling_probability"])
        if (len(path) < 3 or path in paths or path[0] == path[1] or type(count) is not int
                or count < 0 or exposure <= 0 or not 0 < sampling <= 1):
            raise ValueError("Invalid or duplicate observed path")
        paths[path] = count / (exposure * sampling)
        if count:
            neighbors[path[0], "dependency"].add(path)
            neighbors[path[1], "caller"].add(path)

    contexts, unbound = {}, []
    for row in inventory.get("signals", []):
        observer, direction = row["observer"], row["direction"]
        if direction not in ("dependency", "caller"):
            raise ValueError("Signal direction must describe a caller or dependency")
        matches = neighbors[observer, direction]
        operation = tuple(row.get("operation", ()))
        if operation:
            matches = {path for path in matches if path[2:] == operation}
        if not matches:
            unbound.append({"observer": observer, "signal": row["signal"], "reason": "no_observed_path"})
            continue
        key = f"{observer}/{row.get('family', 'observed')}"
        context = contexts.setdefault(key, {"id": key, "bindings": [], "statistics": set(), "paths": set()})
        peer = 1 if direction == "dependency" else 0
        context["bindings"].append({"observer": observer, "signal": row["signal"],
                                    "sources": sorted({path[peer] for path in matches})})
        context["statistics"].update(row.get("statistics", ()))
        context["paths"].update(matches)

    return [
        {"id": row["id"], "bindings": row["bindings"], "statistics": sorted(row["statistics"]),
         "calls_per_second": float(sum(paths[path] for path in row["paths"]))}
        for row in contexts.values()
    ], unbound


def make_plan(scope, healthy, inventory, *, guidance=(), max_arms=None, min_healthy_windows=18,
              min_healthy_coverage=0.95, reply=None):
    """Seal a full eligible control batch before any outcome is observed."""
    if not scope or (max_arms is not None and (type(max_arms) is not int or max_arms < 0)):
        raise ValueError("Expected a deployment scope and an optional nonnegative control cap")
    statistics, windows, baseline_end = healthy_statistics(
        healthy, TopicPolicy(min_measured_healthy_windows=min_healthy_windows,
                             min_healthy_coverage=min_healthy_coverage),
    )
    ready = all(len(rows) >= min_healthy_windows for rows in windows.values())
    discovered, unbound = discover_contexts(inventory)
    contexts = indexed(inventory.get("contexts", []) + discovered, "id")
    mechanisms = indexed(inventory.get("mechanisms", []), "id")
    priorities = {(row["context"], row["mechanism"]): (i, row.get("note", ""))
                  for i, row in enumerate(guidance)}
    if (len(priorities) != len(guidance) or any(context not in contexts or mechanism not in mechanisms
                                              for context, mechanism in priorities)):
        raise ValueError("Guidance must identify distinct observed contexts and registered mechanisms")

    contracts = []
    for mechanism in mechanisms.values():
        visible = mechanism.get("contexts", list(contexts))
        if set(visible) - contexts.keys() or not set(mechanism["branches"]) <= set(BRANCHES):
            raise ValueError("Capability references an unknown context or branch")
        for name in sorted(set(visible)):
            context = contexts[name]
            # A mechanism with no authority over any observed source is recorded only if explicit.
            if ("contexts" in mechanism or (name, mechanism["id"]) in priorities
                    or any(set(binding["sources"]) & mechanism["actions"].keys()
                           for binding in context["bindings"])):
                contracts.append(_template(context, mechanism))
    contracts.sort(key=lambda row: (priorities.get((row["context"], row["mechanism"]), (len(priorities),))[0],
                                    row["context"], row["mechanism"]))
    planned, uncovered, covered = [], [], set()
    reserved = 0
    for contract in contracts:
        covered.add(contract["context"])
        key = (contract["context"], contract["mechanism"])
        if key in priorities:
            contract["guidance"] = priorities[key][1]
        cost = len(BLOCKS) * (len(contract["actions"]) + 1)
        missing_stats = sorted(set(contract["statistics"]) - statistics.keys())
        contract["false_activation"] = {name: statistics[name]["phases"]["development"]["false_activation"]
                                        for name in contract["statistics"] if name in statistics}
        contract["unmeasured_statistics"] = missing_stats
        if not ready:
            uncovered.append(contract | {"reason": "awaiting_healthy_baseline"})
        elif not contract["actions"] or not contract["branches"]:
            uncovered.append(contract | {"reason": "no_registered_controls"})
        elif max_arms is not None and reserved + cost > max_arms:
            uncovered.append(contract | {"reason": "control_cap"})
        else:
            contract["expected"] = {
                "treatment": "new typed response follows the verified assignment",
                "alternatives": "a different assignment has distinguishing identity or effect",
                "sham": "no new target support under matched conditions",
                "recovery": "the observed response returns to its reference state",
            }
            planned.append(contract)
            reserved += cost
    uncovered.extend({"context": key, "reason": "no_registered_controls"} for key in sorted(contexts.keys() - covered))

    notes = {}
    if reply and ready:
        measurements = sorted(statistics.items())
        if measurements:
            notes["statistics"] = _notes(reply("startup_statistics", {
                "eligible": len(measurements),
                "checks": dict(measurements[:30]),
            }), {key for key, _ in measurements[:30]})
        for branch in BRANCHES:
            groups = _groups(planned, branch)
            if groups:
                sent = dict(list(groups.items())[:30])
                notes[branch] = _notes(reply(f"startup_{branch}", {"mechanisms": sent}), set(sent))
                for row in planned:
                    if branch in row["branches"] and row["mechanism"] in notes[branch]:
                        row.setdefault("hypotheses", {})[branch] = notes[branch][row["mechanism"]]
    return pack("startup-plan", scope, status="ready" if ready else "awaiting_healthy_baseline",
                statistics=statistics, healthy_windows=windows, baseline_end=baseline_end, inventory_sha256=seal(inventory),
                healthy_sha256=seal(healthy), blocks=list(BLOCKS), planned=planned, uncovered=uncovered,
                unbound_signals=unbound,
                reserved_arms=reserved, notes=notes,
                policy={"max_arms": max_arms, "min_healthy_windows": min_healthy_windows,
                        "min_healthy_coverage": min_healthy_coverage})


def _notes(result, eligible):
    notes = result.get("notes", {})
    if (not isinstance(notes, dict) or not notes.keys() <= eligible
            or any(not isinstance(note, str) or len(note) > 500 for note in notes.values())):
        raise ValueError("Model notes must use supplied IDs and at most 500 characters per entry")
    return notes


def control_requests(plan):
    """Expand the sealed batch into opaque action requests for a deployment-owned executor."""
    verify(plan, "startup-plan")
    for item in plan["planned"]:
        for block in BLOCKS:
            for target, action in [(None, item["sham"]), *item["actions"].items()]:
                yield {"scope": plan["scope"], "plan_sha256": plan["sha256"], "template": item["id"],
                       "block": block, "target": target, "action": action, "bindings": item["bindings"]}
