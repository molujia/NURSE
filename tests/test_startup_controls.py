"""Regression coverage for sealed plans and qualification receipts."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from nurse_stat_neural.frozen.__main__ import main as rank_main
from nurse_stat_neural.frozen.startup import main, published_profile
from nurse_stat_neural.frozen.startup_plan import control_requests, make_plan, pack
from nurse_stat_neural.frozen.startup_qualification import qualify
from nurse_stat_neural.frozen.startup_runtime import startup_rank


INITIAL = ["api", "queue", "store"]


def inputs():
    healthy = {"checks": [{"id": "check"}], "windows": [
        {"id": f"healthy-{index}", "window": [index * 10, index * 10 + 9],
         "split": "development" if index < 18 else "confirmation", "states": {"check": "inactive"},
         "golden": "healthy", "complete": True}
        for index in range(36)
    ]}
    inventory = {
        "contexts": [{"id": "checkout", "calls_per_second": 5, "statistics": ["check"], "bindings": [
            {"observer": "api", "signal": f"{target}_failure", "sources": [target]}
            for target in ("store", "queue")
        ]}],
        "mechanisms": [{"id": "availability", "actions": {"store": "registered-store", "queue": "registered-queue"},
                        "sham": "registered-sham", "branches": ["attribution", "propagation"]}],
    }
    return healthy, inventory


def frame(reference, start, target):
    rows = []
    for component in ("store", "queue"):
        for sample in range(2):
            rows.append({"reference": f"{reference}/{component}/{sample}", "observer": "api",
                         "signal": f"{component}_failure", "observed_at": start + 1 + sample,
                         "available_at": start + 2 + sample, "subjects": [component] if target == component else [],
                         "positive": target == component})
    return {"window": [start, start + 5], "observations": rows,
            "covered": {f"{name}_failure": ["api"] for name in ("store", "queue")}}


def captures(plan):
    controls = []
    for index, request in enumerate(control_requests(plan)):
        start = 500 + index * 40
        name = f"receipt-{index}"
        target = request["target"]
        controls.append(request | {
            "reference": name, "action_reference": name + "/action", "executed": True, "restored": True,
            "golden_before": "healthy", "golden_after": "healthy", "target_identity": f"{target}-uid",
            "started_at": start + 6, "restored_at": start + 14, "initial": INITIAL,
            "normal": frame(name + "/normal", start, None), "active": frame(name + "/active", start + 7, target),
            "recovery": frame(name + "/recovery", start + 15, None),
        })
    return {"scope": plan["scope"], "plan_sha256": plan["sha256"], "closed": True, "controls": controls}


class StartupControlsTests(TestCase):
    def test_discovery_uses_observed_paths_and_keeps_unbound_signals_visible(self):
        healthy, inventory = inputs()
        inventory.pop("contexts")
        inventory["calls"] = [
            {"path": ["api", target, "http", "GET", route], "observed_calls": count,
             "exposure_seconds": "10", "sampling_probability": "1"}
            for target, route, count in (("store", "/store", 50), ("queue", "/queue", 1), ("queue", "/unused", 0))
        ]
        inventory["signals"] = [
            {"observer": "api", "signal": f"{target}_failure", "direction": "dependency",
             "operation": ["http", "GET", f"/{target}"]}
            for target in ("store", "queue", "unused")
        ]
        plan = make_plan("deployment-v1", healthy, inventory)
        context, = plan["planned"]
        self.assertEqual(context["context"], "api/observed")
        self.assertEqual({row["signal"]: row["sources"] for row in context["bindings"]},
                         {"store_failure": ["store"], "queue_failure": ["queue"]})
        self.assertEqual(context["calls_per_second"], 5.1)
        self.assertEqual(plan["unbound_signals"][0]["signal"], "unused_failure")
        self.assertEqual(plan["reserved_arms"], 6)

    def test_guidance_precedes_default_full_coverage_and_batches_model_requests(self):
        healthy, inventory = inputs()
        inventory["contexts"].append(inventory["contexts"][0] | {"id": "query"})
        inventory["contexts"].append({"id": "uncovered", "bindings": []})
        roles = []

        def reply(role, payload):
            roles.append(role)
            eligible = next(iter(payload.get("mechanisms") or payload["checks"]))
            return {"notes": {eligible: "Compare treated, alternative and sham."}}

        guidance = [{"context": "query", "mechanism": "availability", "note": "Prioritize this path."}]
        plan = make_plan("deployment-v1", healthy, inventory, guidance=guidance, reply=reply)
        self.assertEqual([item["context"] for item in plan["planned"]], ["query", "checkout"])
        self.assertEqual(plan["reserved_arms"], 12)
        self.assertEqual(len(list(control_requests(plan))), 12)
        self.assertEqual(plan["uncovered"][0]["reason"], "no_registered_controls")
        self.assertEqual(roles, ["startup_statistics", "startup_attribution", "startup_propagation"])
        bounded = make_plan("deployment-v1", healthy, inventory, guidance=guidance, max_arms=7)
        self.assertEqual([item["context"] for item in bounded["planned"]], ["query"])
        self.assertEqual(bounded["uncovered"][0]["reason"], "control_cap")

    def test_fallback_and_profile_scope(self):
        plan = make_plan("deployment-v1", {"checks": [], "windows": []}, inputs()[1])
        profile, review = qualify(plan, captures(plan))
        self.assertEqual(plan["status"], "awaiting_healthy_baseline")
        self.assertEqual(review["planned_controls"], 0)
        self.assertEqual(profile["mode"], "statistical_only")
        self.assertEqual(startup_rank(profile, "case", INITIAL)["rankings"]["both"], tuple(INITIAL))
        with self.assertRaisesRegex(ValueError, "deployment scope"):
            startup_rank(profile, "case", INITIAL, {"scope": "different", "case_id": "case"})

    def test_healthy_statistics_qualify_by_measurement_coverage(self):
        healthy, inventory = inputs()
        healthy["checks"].append({"id": "unmeasured"})
        for row in healthy["windows"]:
            row["states"]["check"] = "active"
        plan = make_plan("deployment-v1", healthy, inventory)
        measured = plan["statistics"]["check"]
        self.assertEqual(measured["phases"]["confirmation"]["false_activation"], 1.0)
        self.assertTrue(measured["qualified"])
        self.assertFalse(plan["statistics"]["unmeasured"]["qualified"])
        self.assertEqual(plan["planned"][0]["false_activation"], {"check": 1.0})

    def test_both_branches_require_independent_control_evidence(self):
        plan = make_plan("deployment-v1", *inputs())
        receipts = captures(plan)
        profile, review = qualify(plan, receipts)
        self.assertEqual(review["qualified"], {"attribution": 2, "propagation": 1})
        self.assertEqual(review["verified_controls"], 6)
        self.assertIn("availability/shared/statistical_rank_missed_assigned_cause", review["screened"])
        self.assertIn("availability/attribution/symptom_observed_at_another_component", review["screened"])
        reference, active = frame("new-ref", 1000, None), frame("new-active", 1010, "store")
        observation = {"scope": plan["scope"], "case_id": "new", "reference": reference["window"],
                       "incident": active["window"], "normal_covered": reference["covered"],
                       "observations": reference["observations"] + active["observations"]}
        result = startup_rank(profile, "new", INITIAL, observation)
        self.assertEqual({result[name]["candidate"] for name in ("attribution", "propagation")}, {"store"})
        self.assertEqual(result["rankings"]["both"][0], "store")
        self.assertEqual(result["provider_calls"], 0)
        for row in active["observations"]:
            row["available_at"] = 1020
        self.assertEqual(startup_rank(profile, "new", INITIAL, observation)["rankings"]["both"], tuple(INITIAL))
        receipts["controls"] = [row for row in receipts["controls"] if row["block"] != "confirmation"]
        profile, review = qualify(plan, receipts)
        self.assertEqual(review["unresolved_controls"], 3)
        self.assertEqual(profile["mode"], "statistical_only")

    def test_no_publication_of_unrecovered_or_replayed_controls(self):
        plan = make_plan("deployment-v1", *inputs())
        receipts = captures(plan)
        unsafe = deepcopy(receipts)
        unsafe["controls"][0]["restored"] = False
        profile, review = qualify(plan, unsafe)
        self.assertEqual(review["unconfirmed_recovery"], 1)
        self.assertEqual(profile["mode"], "statistical_only")
        receipts["controls"][1]["action_reference"] = receipts["controls"][0]["action_reference"]
        with self.assertRaisesRegex(ValueError, "independent evidence twice"):
            qualify(plan, receipts)
        plan["planned"].clear()
        with self.assertRaisesRegex(ValueError, "modified"):
            list(control_requests(plan))

    def test_publish_and_explicit_runtime_entry_point(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            healthy, inventory, plan_path, requests, receipts, report, published, candidates = (
                folder / f"{name}.json" for name in
                ("healthy", "inventory", "plan", "requests", "receipts", "report", "profile", "names")
            )
            for path, value in zip((healthy, inventory), inputs()):
                path.write_text(json.dumps(value), encoding="utf-8")
            with patch("sys.argv", ["startup", "plan", "--scope", "deployment-v1", "--healthy", str(healthy),
                                    "--inventory", str(inventory), "--out", str(plan_path)]):
                main()
            with patch("sys.argv", ["startup", "requests", "--plan", str(plan_path), "--out", str(requests)]):
                main()
            self.assertEqual(len(json.loads(requests.read_bytes())), 6)
            receipts.write_text(json.dumps(captures(json.loads(plan_path.read_bytes()))), encoding="utf-8")
            with patch("sys.argv", ["startup", "qualify", "--plan", str(plan_path), "--receipts", str(receipts),
                                    "--out", str(report)]):
                main()
            qualification = json.loads(report.read_bytes())
            self.assertEqual(published_profile(qualification), qualification["profile"])
            candidates.write_text(json.dumps(INITIAL), encoding="utf-8")
            with patch("sys.argv", ["startup", "publish", "--qualification", str(report), "--out", str(published)]):
                main()
                with self.assertRaises(SystemExit), patch("sys.stderr", StringIO()):
                    main()
            argv = ["frozen", "--snapshot", str(folder), "--case-id", "one", "--scope", "service",
                    "--candidates", str(candidates), "--initial-order", str(candidates), "--startup-profile", str(published)]
            with patch("sys.argv", argv), redirect_stdout(StringIO()) as stdout:
                rank_main()
            self.assertEqual(json.loads(stdout.getvalue())["rankings"]["both"], INITIAL)
