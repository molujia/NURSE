"""Project ordinary OTLP/Jaeger observations into protocol-level RCL evidence."""

from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime
import hashlib
import ipaddress
import json
from pathlib import Path
import re


STORE_REJECTION = re.compile(r"\b(?:NOREPLICAS\b|OOM\b[^\n]{0,220}\bmaxmemory\b)", re.I)
FAILED_DIAL = re.compile(r"\bdial tcp (\[[0-9a-fA-F:]+\]|[0-9.]+):([0-9]{1,5}): "
                         r"(?:connect: connection refused|i/o timeout)\b")
MIN_TRACES = 2
MIN_LOGS = 3


@dataclass(frozen=True)
class Span:
    trace: str
    span: str
    parent: str | None
    start: float
    end: float
    service: str
    pod_uid: str | None
    kind: int
    attrs: dict
    failed: bool

    @property
    def ref(self):
        return f"{self.trace}/{self.span}"

    @property
    def operation(self):
        service = self.attrs.get("rpc.service")
        method = self.attrs.get("rpc.method")
        return (service, method) if self.attrs.get("rpc.system") == "grpc" and service and method else None


@dataclass(frozen=True)
class Window:
    start: float
    end: float
    spans: tuple[Span, ...]
    logs: tuple[dict, ...]
    pods: dict
    reference: str


@dataclass(frozen=True)
class StoreEvidence:
    observer: str
    peer: str
    time: float
    reference: str


@dataclass(frozen=True)
class RpcEvidence:
    caller: str
    peer: str
    operation: tuple[str, str]
    transport_port_drift: bool
    peer_terminal_error: bool
    time: float
    references: tuple[str, ...]


def load(path):
    return json.loads(path.read_bytes())


def attrs(rows, *, live=False):
    return {row["key"]: row["value"] if live else next(iter(row["value"].values()), None) for row in rows}


def failed(values, code=None):
    return (code in (2, "2") or values.get("error") in (True, "true")
            or values.get("otel.status_code") in ("ERROR", "STATUS_CODE_ERROR")
            or str(values.get("rpc.grpc.status_code", "0")).isdigit()
            and int(values.get("rpc.grpc.status_code", 0)) > 0)


def read_spans(value, pods):
    def identity(attributes):
        direct = attributes.get("k8s.pod.uid")
        entry = pods.get(attributes.get("k8s.pod.name"), {})
        if direct and entry.get("uid") and direct != entry["uid"]:
            raise ValueError("Trace resource and Pod inventory disagree")
        return direct or entry.get("uid")

    if isinstance(value, dict):
        for trace in value["data"]:
            for row in trace["spans"]:
                process = trace["processes"][row["processID"]]
                resource = attrs(process.get("tags", []), live=True)
                a = attrs(row.get("tags", []), live=True)
                parents = {r["spanID"] for r in row.get("references", []) if r["refType"] == "CHILD_OF"
                           and r["traceID"] == row["traceID"]}
                kind = {"internal": 1, "server": 2, "client": 3}.get(a.get("span.kind"), 0)
                yield Span(row["traceID"], row["spanID"], next(iter(parents)) if len(parents) == 1 else None,
                           row["startTime"] / 1e6, (row["startTime"] + row["duration"]) / 1e6,
                           process["serviceName"], identity(resource), kind, a, failed(a))
        return
    for block in value:
        resource = attrs(block["resource"]["attributes"])
        for scope in block["scopeSpans"]:
            for row in scope["spans"]:
                a = attrs(row.get("attributes", []))
                status = row.get("status", {})
                if status.get("message"):
                    a.setdefault("otel.status_description", status["message"])
                yield Span(row["traceId"], row["spanId"], row.get("parentSpanId") or None,
                           int(row["startTimeUnixNano"]) / 1e9, int(row["endTimeUnixNano"]) / 1e9,
                           resource["service.name"], identity(resource), int(row.get("kind", 0)),
                           a, failed(a, status.get("code")))


def window(folder, phase, *, live=False):
    trace_path = folder / f"{phase}-jaeger.json"
    pods_path = folder / f"{phase}-pods.json"
    log_path = folder / f"{phase}-logs.{'json' if live else 'jsonl'}"
    http_path = folder / f"{phase}-http.json"
    if not all(path.is_file() for path in (trace_path, pods_path, log_path, http_path)):
        return None
    with trace_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = load(http_path)
    lo, hi = manifest["start"], manifest["end"]
    pods = load(pods_path)
    if not isinstance(pods, dict) or not lo < hi:
        raise ValueError("Invalid temporal coverage or membership")
    indexed = {}
    for row in read_spans(load(trace_path), pods):
        if lo <= row.start <= row.end < hi:
            previous = indexed.setdefault((row.trace, row.span), row)
            if previous != row:
                raise ValueError("Multiple records conflict for the same span")
    logs = load(log_path) if live else [json.loads(line) for line in log_path.read_bytes().splitlines() if line]
    return Window(lo, hi, tuple(indexed.values()),
                  tuple(row for row in logs if lo <= row["time"] < hi), pods, digest)


def peer_name(span, candidates, namespaces):
    name = span.attrs.get("server.address") or span.attrs.get("net.peer.name")
    if not isinstance(name, str):
        return None
    parts = name.rstrip(".").split(".")
    peer = parts[0]
    places = namespaces[peer]
    if peer not in candidates or len(places) != 1:
        return None
    namespace, = places
    same_namespace = namespaces[span.service] == {namespace}
    qualified = len(parts) >= 3 and parts[1:3] == [namespace, "svc"]
    return peer if (len(parts) == 1 and same_namespace) or qualified else None


def storage_evidence(reference, active, candidates, *, masked=False):
    if reference is None or active is None:
        return (), (), ()
    if masked:
        # Negative control removes the fields needed to resolve a storage peer.
        active = replace(active, spans=tuple(replace(span, attrs={key: value for key, value in span.attrs.items()
                          if key not in {"server.address", "net.peer.name"}}) for span in active.spans))

    def groups(frame):
        aliases = defaultdict(set)
        member_ids = defaultdict(set)
        by_service = defaultdict(set)
        namespaces = defaultdict(set)
        for pod in frame.pods.values():
            if pod.get("uid") and pod.get("service"):
                by_service[pod["service"]].add(pod["uid"])
                if pod.get("namespace"):
                    namespaces[pod["service"]].add(pod["namespace"])
        for span in frame.spans:
            protocol = span.attrs.get("db.system.name") or span.attrs.get("db.system")
            if span.kind != 3 or protocol not in {"redis", "valkey"}:
                continue
            uid = span.pod_uid
            if uid is None and len(by_service[span.service]) == 1:
                uid, = by_service[span.service]
            if uid:
                aliases[span.service, uid].add(peer_name(span, candidates, namespaces))
                member_ids[span.service, uid].add(span.trace)
        return {key: next(iter(peers)) for key, peers in aliases.items()
                if len(peers) == 1 and None not in peers and len(member_ids[key]) >= MIN_TRACES}

    old, new = groups(reference), groups(active)
    agreed = {key: peer for key, peer in old.items() if new.get(key) == peer}
    normal_reporters = {row["service"] for row in reference.logs if (row["service"], row.get("uid")) in agreed}

    def matching(frame):
        observed = {}
        for row in frame.logs:
            emitter = row["service"]
            target = agreed.get((emitter, row.get("uid")))
            if emitter not in normal_reporters or not target or not STORE_REJECTION.search(row.get("message") or ""):
                continue
            # Same source, timestamp and body is one event even after retries by a collector.
            token = json.dumps([row.get("uid"), row["time"], row.get("message")], separators=(",", ":"))
            key = f"{frame.reference}#log/{hashlib.sha256(token.encode()).hexdigest()}"
            observed[key] = StoreEvidence(emitter, target, row["time"], key)
        return tuple(observed.values())

    return matching(reference), matching(active), tuple(sorted(normal_reporters))


def socket_port(span):
    for key in ("server.port", "net.peer.port", "net.sock.peer.port", "network.peer.port"):
        value = span.attrs.get(key)
        if isinstance(value, (str, int)) and str(value).isdigit() and 0 < int(value) <= 65535:
            return int(value)
    return None


def failed_dial_port(span):
    text = span.attrs.get("otel.status_description") or ""
    match = FAILED_DIAL.search(text)
    if not match:
        return None
    try:
        ipaddress.ip_address(match[1].strip("[]"))
    except ValueError:
        return None
    value = int(match[2])
    return value if 0 < value <= 65535 else None


def rpc_evidence(reference, active, candidates):
    if reference is None or active is None:
        return ()

    def index(frame):
        children = defaultdict(list)
        groups = defaultdict(list)
        for span in frame.spans:
            if span.parent:
                children[span.trace, span.parent].append(span)
            if span.kind == 3 and span.operation and span.service in candidates:
                groups[span.service, span.operation].append(span)
        return children, groups

    def server_replies(span, children):
        return [item for item in children[span.trace, span.span]
                if item.kind == 2 and item.service in candidates and item.service != span.service
                and item.operation == span.operation]

    def upstream_failed_clients(span, children):
        visited = {span.span}
        pending = list(children[span.trace, span.span])
        while pending:
            child = pending.pop()
            if child.span in visited:
                continue
            visited.add(child.span)
            if child.service != span.service:
                continue
            if child.kind == 3 and child.failed:
                return True
            pending.extend(children[child.trace, child.span])
        return False

    old_children, old = index(reference)
    new_children, new = index(active)
    result = []
    for key, successes in old.items():
        rows = [(span, server_replies(span, old_children)) for span in successes if not span.failed]
        healthy = [(span, matching[0]) for span, matching in rows if len(matching) == 1 and not matching[0].failed]
        peers = {server.service for _, server in healthy}
        ports = {socket_port(span) for span, _ in healthy}
        if len({span.trace for span, _ in healthy}) < MIN_TRACES or len(peers) != 1:
            continue
        peer, = peers
        old_failures = {row.trace for row in successes if row.failed}
        if old_failures:
            continue
        called = new.get(key, ())
        failure_count = len({span.trace for span in called if span.failed})
        if failure_count < MIN_TRACES or failure_count * 2 < len({span.trace for span in called}):
            continue
        drifted = {}
        terminal = {}
        for span in (entry for entry in called if entry.failed):
            matches = server_replies(span, new_children)
            attempted = failed_dial_port(span)
            if not matches and len(ports) == 1 and None not in ports and attempted and attempted not in ports:
                drifted[span.trace] = (span,)
            elif (len(matches) == 1 and matches[0].service == peer and matches[0].failed
                  and not upstream_failed_clients(matches[0], new_children)):
                terminal[span.trace] = (span, matches[0])
        drift = len(drifted) >= MIN_TRACES and len(drifted) * 2 >= failure_count
        settled = len(terminal) >= MIN_TRACES and len(terminal) * 2 >= failure_count
        if drift == settled:
            continue
        proof = [event for span_set in (drifted if drift else terminal).values() for event in span_set]
        stamp = max(item.end for item in proof)
        references = {f"{active.reference}#span/{item.ref}" for item in proof}
        references.update(f"{reference.reference}#span/{item.ref}" for pair in healthy for item in pair)
        result.append(RpcEvidence(key[0], peer, key[1], drift, settled, stamp, tuple(sorted(references))))
    return tuple(result)
