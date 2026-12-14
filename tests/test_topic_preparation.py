import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from nurse_stat_neural.frozen import PROFILE_PATH, decode_profile
from nurse_stat_neural.frozen.observation_statistics import TopicPolicy, call_inventory, select_topics
from nurse_stat_neural.frozen.prepare import load_preparation, prepare
from nurse_stat_neural.frozen.protocol_evidence import Span, load
from nurse_stat_neural.frozen.runtime import rank
from test_protocol_evidence import frame, rpc_events


def measured_calls():
    return {"calls": [
        {"path": ["purchase", "ledger", "grpc", "sales.PlaceOrder", "Write"],
         "observed_calls": 120, "exposure_seconds": "60", "sampling_probability": "1"},
        {"path": ["lookup", "catalog", "http", "GET", "/unit"],
         "observed_calls": 4, "exposure_seconds": "60", "sampling_probability": "1"},
        {"path": ["lookup", "inventory", "http", "GET", "/unit"],
         "observed_calls": 0, "exposure_seconds": "60", "sampling_probability": "1"},
    ]}


def healthy_report():
    checks = {
        "burst": {"active": 5, "inactive": 15, "unknown": 0, "eligible": 20},
        "stable": {"active": 0, "inactive": 20, "unknown": 0, "eligible": 20},
        "missing": {"active": 0, "inactive": 3, "unknown": 17, "eligible": 20},
    }
    windows = {str(i): {"burst": "active" if i < 5 else "inactive", "stable": "inactive",
                        "missing": "inactive" if i < 3 else "unknown"} for i in range(20)}
    return {"checks": checks, "windows": windows, "catalog_sha256": "unit-catalog"}


class TopicPlannerTests(unittest.TestCase):
    def test_default_uses_both_extremes_and_excludes_missing_observation(self):
        plan = select_topics(measured_calls(), healthy_report())
        self.assertEqual([r["strata"] for r in plan["planned"]],
                         [["call_high"], ["call_low"], ["false_activation_high"], ["false_activation_low"]])
        self.assertEqual(plan["planned"][0]["estimated_calls_per_second"], "2")
        self.assertEqual(plan["planned"][1]["estimated_calls_per_second"], "1/15")
        self.assertEqual(plan["planned"][2]["false_activation_rate"], "1/4")
        self.assertEqual(plan["planned"][3]["false_activation_rate"], "0")
        self.assertEqual(plan["reserved_control_arms"], 24)
        self.assertEqual({r["reason"] for r in plan["excluded"]},
                         {"insufficient_observed_calls", "insufficient_healthy_coverage"})

    def test_tight_budget_reuses_single_call_for_both_tails(self):
        only_high = {"calls": measured_calls()["calls"][:1]}
        plan = select_topics(only_high, healthy_report(), TopicPolicy(max_control_arms=6))
        self.assertEqual(len(plan["planned"]), 1)
        self.assertEqual(plan["planned"][0]["strata"], ["call_high", "call_low"])
        self.assertEqual(plan["reserved_control_arms"], 6)
        self.assertEqual(plan["strata"]["false_activation_high"]["state"], "budget_exhausted")

    def test_trace_counts_deduplicate_span_and_exclude_unhealthy_windows(self):
        caller = {"key": "service.name", "value": {"stringValue": "purchase"}}
        peer = {"key": "service.name", "value": {"stringValue": "ledger"}}
        rpc = [{"key": k, "value": {"stringValue": v}} for k, v in
               (("rpc.system", "grpc"), ("rpc.service", "sales.PlaceOrder"), ("rpc.method", "Write"))]
        start, end = str(10 ** 9), str(2 * 10 ** 9)
        client_span = {"traceId": "t", "spanId": "c", "kind": 3, "startTimeUnixNano": start,
                       "endTimeUnixNano": end, "attributes": rpc}
        server_span = client_span | {"spanId": "s", "parentSpanId": "c", "kind": 2}
        blocks = [{"resource": {"attributes": [service]}, "scopeSpans": [{"spans": spans}]}
                  for service, spans in ((caller, [client_span, client_span]), (peer, [server_span]))]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pods.json").write_text("{}", encoding="utf-8")
            (root / "traces.json").write_text(json.dumps(blocks), encoding="utf-8")
            row = {"id": "h", "start": 0, "end": 3, "golden": "healthy", "complete": True,
                   "sampling_probability": 1, "pods": "pods.json", "traces": "traces.json"}
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"windows": [row, row | {"id": "u", "golden": "alert"}]}),
                                encoding="utf-8")
            counts = call_inventory(manifest)
        self.assertEqual(counts["excluded_windows"], 1)
        self.assertEqual(counts["calls"][0]["observed_calls"], 1)
        self.assertEqual(counts["calls"][0]["exposure_seconds"], "3")


class PreparationTests(unittest.TestCase):
    def test_unknown_evidence_does_not_install_reference_profiles(self):
        prepared = prepare(measured_calls(), healthy_report())
        self.assertEqual(prepared["profiles"], {})
        self.assertEqual(prepared["topic_plan"]["remaining_control_arms"], 24)
        initial = ["first", "second"]
        self.assertEqual(rank("fallback", initial, None, None, None, None)["rankings"]["both"], tuple(initial))

    def test_verified_saved_receipt_selects_both_defaults_automatically(self):
        with TemporaryDirectory() as tmp:
            names = load(PROFILE_PATH)["aiopslab_reference_options"]
            contents = {"accepted": {v["choice"]: {"parameters": v["parameters"]} for v in names.values()}}
            root = Path(tmp)
            receipt = root / "calibration-05-qualified.json"
            receipt.write_text(json.dumps(contents), encoding="utf-8")
            hashes = {"aiopslab": {receipt.name: sha256(receipt.read_bytes()).hexdigest()}}
            with patch("nurse_stat_neural.frozen.prepare.REGISTERED_PROOFS", hashes):
                result = prepare(measured_calls(), healthy_report(), receipts=root)
                self.assertEqual(result["profiles"]["aiopslab"], names)
                path = root / "prepared.json"
                path.write_text(json.dumps(result), encoding="utf-8")
                self.assertEqual(load_preparation(path)["profiles"]["aiopslab"], names)
                result["profiles"]["aiopslab"]["openai"]["parameters"]["min_events"] = 9
                path.write_text(json.dumps(result), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "differs from its seal"):
                    load_preparation(path)
                receipt.write_text("{}", encoding="utf-8")
                self.assertEqual(prepare(measured_calls(), healthy_report(), receipts=root)["profiles"], {})

    def test_requalifies_selected_call_from_controls_without_declared_endpoint(self):
        store_calls = [Span(f"store-{i}", "client", None, 1, 3, "purchase", "pod-a", 3,
                            {"db.system.name": "redis", "server.address": "ledger.test.svc.cluster.local"},
                            False) for i in range(4)]
        frames = {}
        with TemporaryDirectory() as tmp:
            receipts = Path(tmp)
            controls = receipts / "protocol-controls"
            controls.mkdir()
            (controls / "terminal.json").write_text('{"status":"PASS"}', encoding="utf-8")
            for block in ("block-1", "block-2"):
                for arm, mode in (("caller", "different-port"), ("callee", "peer-error"), ("sham", "healthy"),
                                  ("memory", "healthy"), ("replica-guard", "healthy")):
                    folder = controls / block / arm
                    folder.mkdir(parents=True)
                    closed = {"arm": arm, "started": 11, "first_effect": None if arm == "sham" else 12,
                              "recovered_at": 15, "restoration": True, "uid": "pod-b",
                              "counter_delta": int(arm in {"memory", "replica-guard"})}
                    (folder / "closed.json").write_text(json.dumps(closed), encoding="utf-8")
                    for phase in ("healthy", "active", "recovery"):
                        events = list(rpc_events(mode if phase == "active" else "healthy"))
                        logs = [{"service": "purchase", "uid": "pod-a", "time": 2, "message": "ready"}]
                        if phase == "active" and arm in {"memory", "replica-guard"}:
                            logs += [{"service": "purchase", "uid": "pod-a", "time": i + 4,
                                      "message": "store said NOREPLICAS"} for i in range(3)]
                        frames[folder, phase] = frame(events + store_calls, logs=logs, ref=f"{block}/{arm}/{phase}")

            def read(folder, phase, *, live):
                return frames[folder, phase]

            with (patch("nurse_stat_neural.frozen.prepare.window", side_effect=read),
                  patch("nurse_stat_neural.frozen.runtime.window", side_effect=read)):
                result = prepare(measured_calls(), healthy_report(), receipts=receipts)
                self.assertEqual(result["provenance"]["protocol"]["call"],
                                 ["purchase", "ledger", "grpc", "sales.PlaceOrder", "Write"])
                self.assertEqual(result["topic_plan"]["planned"][0]["state"], "qualified_from_matched_controls")
                self.assertEqual(result["topic_plan"]["remaining_control_arms"], 18)
                attr, causal = decode_profile(json.loads(json.dumps(result["profiles"]["protocol"])))
                self.assertEqual(attr.min_events, 3)
                final = rank("call", ["ledger", "purchase"], frames[controls / "block-1/caller", "healthy"],
                             frames[controls / "block-1/caller", "active"], attr, causal)
                self.assertEqual(final["rankings"]["both"], ("purchase", "ledger"))
                unselected = prepare(measured_calls(), healthy_report(), receipts=receipts,
                                     policy=TopicPolicy(max_control_arms=0))
                self.assertEqual(unselected["profiles"], {})
                self.assertEqual(unselected["topic_plan"]["unselected_control_call"],
                                 result["provenance"]["protocol"]["call"])

                failure = controls / "block-2/callee/closed.json"
                invalid = load(failure) | {"restoration": False}
                failure.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "unresolved"):
                    prepare(measured_calls(), healthy_report(), receipts=receipts)
