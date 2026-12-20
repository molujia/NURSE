"""Discover repairs from ordinary namespace configuration, independent of fault definitions."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import re
import subprocess
from time import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


NAMESPACE = "astronomy-shop"
SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
SENSITIVE = re.compile(r"(?i)secret|token|pass(word|phrase|wd)?|credential|(?:^|_)key(?:$|_)|private|authorization")
KINDS = {"Deployment": "deployment", "Service": "service", "ConfigMap": "configmap"}
HTTP = build_opener(ProxyHandler({}))
PUBLIC_PATHS = ("/api/products", "/api/cart?userId=sregym-routine-check")


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def path_part(value):
    return value.replace("~", "~0").replace("/", "~1")


def command(*args, patch=None):
    return subprocess.run(("kubectl", "--request-timeout=15s", "-n", NAMESPACE, *args),
                          input=json.dumps(patch) if patch is not None else None,
                          capture_output=True, text=True, timeout=25, check=True).stdout


@dataclass(frozen=True)
class Field:
    kind: str
    name: str
    uid: str
    version: str
    owners: tuple
    category: str
    key: tuple
    value: object
    path: str
    context: object = None

    @property
    def identity(self):
        return self.uid, self.category, self.key

    @property
    def label(self):
        property_ = {"env": f"container.env.{self.key[-1]}", "target_port": "ports.targetPort",
                     "readinessProbe": "container.readinessProbe", "resources": "container.resources.limits.memory",
                     "flag": f"flags.{self.key[-1]}.defaultVariant"}[self.category]
        return f"{self.kind}/{self.name}:{property_}"


def configmap_owners(objects):
    owners = defaultdict(set)
    for obj in objects:
        if obj["kind"] != "Deployment":
            continue
        name = obj["metadata"]["name"]
        pod = obj["spec"]["template"]["spec"]
        for volume in pod.get("volumes", []):
            if "configMap" in volume:
                owners[volume["configMap"]["name"]].add(name)
        for container in pod.get("containers", []):
            for source in container.get("envFrom", []):
                if "configMapRef" in source:
                    owners[source["configMapRef"]["name"]].add(name)
    return owners


def capture(objects=None):
    if objects is None:
        objects = json.loads(command("get", "deployments,services,configmaps", "-o", "json"))["items"]
    consumers = configmap_owners(objects)
    found = {}
    for obj in sorted(objects, key=lambda item: (item["kind"], item["metadata"]["name"])):
        kind, meta = obj["kind"], obj["metadata"]
        name = meta["name"]
        if kind not in KINDS or meta.get("namespace") != NAMESPACE or not SAFE_NAME.fullmatch(name):
            continue
        owners = tuple(sorted(consumers[name])) if kind == "ConfigMap" else (name,)
        common = kind, name, meta["uid"], meta["resourceVersion"], owners

        def add(category, key, value, path, context=None):
            row = Field(*common, category, key, value, path, context)
            if row.identity in found:
                raise RuntimeError("Ambiguous live configuration field")
            found[row.identity] = row

        if kind == "Deployment":
            spec = obj["spec"]
            for index, container in enumerate(spec["template"]["spec"].get("containers", [])):
                cn = container["name"]
                if cn != name:
                    continue
                prefix = f"/spec/template/spec/containers/{index}"
                whole_env = container.get("env", [])
                for entry in whole_env:
                    key = entry["name"]
                    if SAFE_NAME.fullmatch(key) and not SENSITIVE.search(key):
                        add("env", (cn, key), entry.get("value") if set(entry) <= {"name", "value"} else None,
                            f"{prefix}/env", whole_env)
                add("env-layout", (cn,), None, f"{prefix}/env", whole_env)
                for leaf in ("readinessProbe", "resources"):
                    state = {"strategy": spec["strategy"], leaf: container.get(leaf)}
                    add(leaf, (cn,), state, f"{prefix}/{leaf}", leaf in container)
        elif kind == "Service":
            for i, port in enumerate(obj["spec"].get("ports", [])):
                if "targetPort" in port:
                    key = (port.get("name", ""), port.get("protocol", "TCP"), port["port"])
                    add("target_port", key, port["targetPort"], f"/spec/ports/{i}/targetPort")
        elif owners:
            for key, text in obj.get("data", {}).items():
                if not SAFE_NAME.fullmatch(key) or SENSITIVE.search(key) or len(text) > 131072:
                    continue
                try:
                    doc = json.loads(text)
                    flags = doc.get("flags", {}) if isinstance(doc, dict) else {}
                except ValueError:
                    continue
                if not isinstance(flags, dict):
                    continue
                for flag, spec in flags.items():
                    if (SAFE_NAME.fullmatch(flag) and isinstance(spec, dict) and spec.get("state") == "ENABLED"
                            and isinstance(spec.get("variants"), dict) and isinstance(spec.get("defaultVariant"), str)
                            and spec["defaultVariant"] in spec["variants"]):
                        add("flag", (key, flag), spec["defaultVariant"], f"/data/{path_part(key)}", text)
    return found


def current_field(reference, live):
    observed = live.get(reference.identity)
    if observed is None and reference.category == "env":
        layout = live.get((reference.uid, "env-layout", reference.key[:1]))
        if layout and not any(row["name"] == reference.key[-1] for row in layout.context):
            observed = Field(layout.kind, layout.name, layout.uid, layout.version, layout.owners, "env",
                             reference.key, None, layout.path, layout.context)
    return observed


def proposals(baseline, live, order):
    positions = dict(zip(order, range(1, len(order) + 1), strict=True))
    options = []
    for reference in baseline.values():
        if reference.category == "env-layout" or reference.category == "env" and reference.value is None:
            continue
        observed = current_field(reference, live)
        if observed is None or observed.value == reference.value:
            continue
        if reference.category in ("readinessProbe", "resources"):
            before, after = (row.value[reference.category] for row in (reference, observed))
            if before == after or reference.category == "resources" and without_memory_limit(before) != without_memory_limit(after):
                continue
        if reference.category == "env" and any(item["name"] == reference.key[-1] and "valueFrom" in item
                                                for item in observed.context):
            continue
        components = sorted(set(observed.owners) & positions.keys(), key=positions.get)
        if components:
            options.append((positions[components[0]], components[0], reference, observed))
    return sorted(options, key=lambda row: (row[0], row[2].label, row[2].key))


def without_memory_limit(resources):
    values = dict(resources or {})
    limits = dict(values.pop("limits", {}))
    limits.pop("memory", None)
    if limits:
        values["limits"] = limits
    return values


def patch_for(reference, observed):
    fields = [{"op": "test", "path": "/metadata/uid", "value": observed.uid},
              {"op": "test", "path": "/metadata/resourceVersion", "value": observed.version}]
    path = observed.path
    if observed.category == "env":
        key = observed.key[-1]
        env = list(observed.context)
        entry = {"name": key, "value": reference.value}
        for i, current in enumerate(env):
            if current["name"] == key:
                path = f"{path}/{i}"
                break
        else:
            if not env:
                return fields + [{"op": "add", "path": path, "value": [entry]}]
            return fields + [{"op": "add", "path": f"{path}/-", "value": entry}]
        return fields + [{"op": "replace", "path": path, "value": entry}]
    if observed.category in ("readinessProbe", "resources"):
        category = observed.category
        if observed.value["strategy"] != reference.value["strategy"]:
            fields.append({"op": "replace", "path": "/spec/strategy", "value": reference.value["strategy"]})
        if observed.value[category] != reference.value[category]:
            value = reference.value[category]
            fields.append({"op": "remove", "path": path} if value is None and observed.context else
                          {"op": "add", "path": path, "value": value})
        return fields
    if observed.category == "flag":
        flag = observed.key[-1]
        doc = json.loads(observed.context)
        doc["flags"][flag]["defaultVariant"] = reference.value
        content = reference.context if doc == json.loads(reference.context) else json.dumps(doc, ensure_ascii=False)
        return fields + [{"op": "replace", "path": path, "value": content}]
    return fields + [{"op": "replace", "path": path, "value": reference.value}]


def restore(reference, initial):
    record = {"principal": "nurse", "resource_uid": initial.uid, "field": initial.label,
              "from_revision": fingerprint(initial.value), "to_revision": fingerprint(reference.value)}
    for _ in range(3):
        live = current_field(reference, capture())
        if live is None or live.value != initial.value:
            return record | {"outcome": "precondition_failed"}
        try:
            command("patch", KINDS[live.kind], live.name, "--type=json", "--patch-file=/dev/stdin",
                    patch=patch_for(reference, live))
            break
        except subprocess.CalledProcessError as error:
            if "resourceVersion" not in error.stderr and "Conflict" not in error.stderr:
                return record | {"outcome": "action_rejected"}
    else:
        return record | {"outcome": "precondition_failed"}
    confirmed = current_field(reference, capture())
    if confirmed is None or confirmed.value != reference.value:
        return record | {"outcome": "readback_mismatch"}
    evidence = record | {"applied_at": time(), "outcome": "applied"}
    if live.category == "flag":
        command("rollout", "restart", *(f"deployment/{name}" for name in live.owners))
    return evidence


def healthy_observation(reference):
    services = json.loads(command("get", "deployments", "-o", "json"))["items"]
    ready = bool(services) and all(row.get("status", {}).get("readyReplicas", 0) >= row["spec"].get("replicas", 1)
                                   for row in services)
    responses = []
    for path in PUBLIC_PATHS:
        try:
            with HTTP.open("http://127.0.0.1:18080" + path, timeout=3) as response:
                responses.append(response.status == 200)
        except (URLError, TimeoutError):
            responses.append(False)
    current = current_field(reference, capture()) if reference else None
    return {"time": time(), "selected_field_verified": (current.value == reference.value) if current else None,
            "business_probes_healthy": all(responses), "deployments_ready": ready}
