"""Compile and replay the previously qualified AIOpsLab route bindings."""

import hashlib
import json
from urllib.parse import urlsplit

from .nurse_unified_cbn import Trial, qualify_cbn
from .nurse_unified_evidence import EvidenceIndex, IdentityControl, Observation, qualify_attribution
from .nurse_unified_runtime import RuntimePlan, SignalBinding, rank_evidence


OBSERVER = "frontend"
SIGNAL = "frontend_scoped_dependency_rpc_failure"
ROUTE = {"catalog": "/api/products", "cart": "/api/cart"}
SERVICES = {"catalog": "product-catalog", "cart": "cart"}
RPC = {"catalog": "oteldemo.ProductCatalogService", "cart": "oteldemo.CartService"}
TREATMENTS = {f"D_{k}": (v,) for k, v in SERVICES.items()}
EFFECTS = {name: (name.replace("D_", "Y_", 1),) for name in TREATMENTS}
GRAPH = {**{name: () for name in TREATMENTS}, **{f"Y_{k}": tuple(TREATMENTS) for k in ROUTE}}


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tags(values):
    return {row["key"]: row["value"] for row in values}


def attrs(values):
    return {row["key"]: next(iter(row["value"].values()), None) for row in values}


def historical_spans(path):
    for block in load(path):
        r = attrs(block["resource"]["attributes"])
        if r.get("service.name") != OBSERVER:
            continue
        for scope in block["scopeSpans"]:
            for span in scope["spans"]:
                a = attrs(span.get("attributes", []))
                a["trace_status"] = span["status"].get("code")
                yield (span["traceId"], span["spanId"], span["name"], span.get("kind"),
                       int(span["startTimeUnixNano"]) / 1e9, int(span["endTimeUnixNano"]) / 1e9, a)


def live_spans(path):
    for trace in load(path)["data"]:
        for span in trace["spans"]:
            if trace["processes"][span["processID"]]["serviceName"] != OBSERVER:
                continue
            a = tags(span.get("tags", []))
            kind = {"server": 2, "client": 3}.get(a.get("span.kind"))
            yield (span["traceID"], span["spanID"], span["operationName"], kind, span["startTime"] / 1e6,
                   (span["startTime"] + span["duration"]) / 1e6, a)


def upper_error(a):
    status = a.get("http.response.status_code", a.get("http.status_code"))
    grpc = a.get("rpc.grpc.status_code")
    return (str(status).isdigit() and int(status) >= 500 or
            str(grpc).isdigit() and int(grpc) > 0 or
            a.get("trace_status") in (2, "2") or
            a.get("error") in (True, "true") or
            a.get("otel.status_code") in ("ERROR", "STATUS_CODE_ERROR"))


def route_of(name, a):
    path = a.get("http.route") or a.get("url.path") or a.get("http.target") or name.removeprefix("GET ")
    return next((k for k, v in ROUTE.items() if urlsplit(str(path)).path == v), None)


def counts(iterator, start, end):
    queries = {k: {} for k in ROUTE}
    dependencies = {k: {} for k in ROUTE}
    def observed(bucket, trace, reference, timestamp, failed):
        earlier = bucket.get(trace)
        if earlier is None or (failed, timestamp, reference) > (earlier[2], earlier[1], earlier[0]):
            bucket[trace] = (reference, timestamp, failed)

    for trace, span, name, kind, lo, hi, a in iterator:
        if not start <= lo <= hi < end:
            continue
        identity = f"{trace}/{span}"
        if kind == 2 and (key := route_of(name, a)):
            # Query status is explicit for HTTP, even on the healthy arm.
            code = a.get("http.response.status_code", a.get("http.status_code"))
            if str(code).isdigit():
                observed(queries[key], trace, identity, hi, int(code) >= 500)
        if kind != 3 or not a.get("rpc.service"):
            continue
        for key, rpc in RPC.items():
            target = a.get("server.address") or a.get("net.peer.name") or ""
            if a["rpc.service"] == rpc and str(target).split(":")[0].split(".")[0] == SERVICES[key]:
                observed(dependencies[key], trace, identity, hi, bool(upper_error(a)))
    packed = lambda source: {k: {ref: (when, failed) for ref, when, failed in per_trace.values()}
                             for k, per_trace in source.items()}
    return packed(queries), packed(dependencies)


def phase_summary(probes, traces, *, live, mask_identity=False):
    start, end = probes["start"], probes["end"]
    source = (live_spans if live else historical_spans)(traces)
    if mask_identity:
        source = ((*row[:-1], {k: v for k, v in row[-1].items()
                               if k not in {"server.address", "net.peer.name"}}) for row in source)
    a, b = counts(source, start, end)
    return {"start": start, "end": end, "sha": sha(traces), "routes": a, "dependencies": b}


def robust_binary(rows, params):
    if len(rows) < max(5, params["min_events"]):
        return None
    errors = sum(b for _, b in rows.values())
    return errors >= params["min_events"] and errors / len(rows) >= params["rate"]


def typed_values(phase, params, assigned=None):
    values = {k: k == f"D_{assigned}" for k in TREATMENTS}
    for key, rows in phase["routes"].items():
        value = robust_binary(rows, params)
        if value is None:
            raise ValueError(f"No adequate qualified route telemetry for {key}")
        values[f"Y_{key}"] = value
    return values


def block_data(folders):
    result = {}
    for block in folders:
        block_name = block.name
        for label in ("sham", *ROUTE):
            out = block / label
            intent = load(out / "intent.json")
            treatment = load(out / "treatment.json")
            rollback = load(out / "rollback.json")
            assigned = None if label == "sham" else label
            assert treatment["assigned"] == assigned and treatment["recovery_confirmed"]
            assert rollback["returned"] == intent["original"] and rollback["uid"] == intent["uid"]
            phases = {}
            for name in ("healthy", "active", "recovery"):
                probes = load(out / f"{name}-http.json")
                traces = out / f"{name}-jaeger.json"
                phases[name] = phase_summary(probes, traces, live=True)
                if name == "active":
                    phases[name]["masked_dependencies"] = phase_summary(
                        probes, traces, live=True, mask_identity=True)["dependencies"]
                if name == "active" and assigned:
                    first = min(row["end"] for row in probes["requests"]
                                if row["route"] == assigned and row["status"] is not None and row["status"] >= 500)
                    assignment_times = treatment["treatment_at"], first, treatment["recovered_at"]
            if not assigned:
                assignment_times = treatment["treatment_at"], None, treatment["recovered_at"]
            result[block_name, label] = (phases, assignment_times)
    return result


def positive_subjects(phase, params):
    return tuple(sorted(SERVICES[k] for k, rows in phase["dependencies"].items()
                        if robust_binary(rows, params) is True))


def profiles(blocks, params, *, development):
    trials = []
    for (block, label), (phases, times) in blocks.items():
        if block not in development:
            continue
        target = None if label == "sham" else label
        assignment = f"D_{target}" if target else None
        trial = Trial(block, f"{block}/{label}/{phases['active']['sha']}", "astronomy-shop", assignment,
                      TREATMENTS.get(assignment, ()), *times, typed_values(phases["healthy"], params),
                      typed_values(phases["active"], params, target), typed_values(phases["recovery"], params))
        trials.append(trial)
    trained = qualify_cbn(GRAPH, TREATMENTS, EFFECTS, trials)
    calibration = sorted(development)[0]
    catalog = blocks[calibration, "catalog"][0]["active"]
    cart = blocks[calibration, "cart"][0]["active"]
    controls = [
        IdentityControl("positive", catalog["sha"] + "#rpc", SERVICES["catalog"], positive_subjects(catalog, params)),
        IdentityControl("wrong_target", cart["sha"] + "#rpc", SERVICES["catalog"], positive_subjects(cart, params)),
        IdentityControl("masked", catalog["sha"] + "#identity-mask", SERVICES["catalog"],
                        positive_subjects({"dependencies": catalog["masked_dependencies"]}, params)),
    ]
    attr = qualify_attribution(SIGNAL, controls, min_events=params["min_events"], min_observers=1)
    plan = RuntimePlan((attr,), trained, tuple(SignalBinding(f"Y_{k}", OBSERVER, f"http_route_{k}") for k in ROUTE),
                       params["log_margin"])
    return plan


def outcome(case, initial, plan, parameters, normal, active):
    source = active["sha"]
    evidence = []
    good_normal = set()
    for key in ROUTE:
        error_baseline = robust_binary(normal["routes"][key], parameters)
        route_result = robust_binary(active["routes"][key], parameters)
        if error_baseline is False and route_result is not None:
            when = max(t for t, _ in active["routes"][key].values())
            evidence.append(Observation(f"{source}#route/{key}", case, OBSERVER,
                                        f"http_route_{key}", when, when, (), bool(route_result)))
        if robust_binary(normal["dependencies"][key], parameters) is not False:
            continue
        good_normal.add(key)
        for reference, (when, failed) in normal["dependencies"][key].items():
            if failed:
                evidence.append(Observation(f"{normal['sha']}#{reference}", case, OBSERVER, SIGNAL, when, when,
                                            (SERVICES[key],), True))
        if robust_binary(active["dependencies"][key], parameters) is not True:
            continue
        for reference, (when, failed) in active["dependencies"][key].items():
            if failed:
                evidence.append(Observation(f"{source}#{reference}", case, OBSERVER, SIGNAL, when, when,
                                            (SERVICES[key],), True))
    return rank_evidence(case, initial, EvidenceIndex(evidence), plan,
                         reference=(normal["start"], normal["end"]),
                         incident=(active["start"], active["end"]),
                         normal_covered={SIGNAL: (OBSERVER,) if good_normal else ()})
