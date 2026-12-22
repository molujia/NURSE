import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from nurse_stat_neural.frozen import load_profile
from nurse_stat_neural.frozen import __main__ as cli
from nurse_stat_neural.frozen.composition import apply_reference_rankings
from nurse_stat_neural.frozen.fusion import combined_service_ranking
from nurse_stat_neural.frozen.nurse_unified_cbn import CausalProfile, explain
from nurse_stat_neural.frozen.nurse_unified_evidence import Decision, EvidenceIndex, Verdict
from nurse_stat_neural.frozen.nurse_unified_runtime import RuntimePlan, rank_evidence
from nurse_stat_neural.frozen.runtime import rank
from test_protocol_evidence import frame, rpc_events


class FrozenProfileTests(unittest.TestCase):
    def test_snapshot_cli_uses_the_same_initial_scorer_for_both_scopes(self):
        for scope in ("service", "node"):
            with self.subTest(scope=scope):
                candidates = ["a", "b"]
                scorer = Mock()
                scorer.calibrated_initial.return_value = ["b", "a"]
                argv = ["frozen", "--snapshot", "observations", "--case-id", "case",
                        "--scope", scope, "--candidates", "names.json"]
                with (
                    patch("sys.argv", argv),
                    patch.dict("sys.modules", {"nurse_stat_neural.frozen.initial": scorer}),
                    patch.object(cli, "load", return_value=candidates),
                    patch.object(cli, "read_pair", return_value=(None, None)),
                    redirect_stdout(StringIO()) as output,
                ):
                    cli.main()
                scorer.calibrated_initial.assert_called_once_with(Path("observations"), scope, candidates)
                self.assertEqual(json.loads(output.getvalue())["rankings"]["empty"], ["b", "a"])

    def test_statistical_fusion_accepts_both_component_orders(self):
        initial = ["caller", "peer"]
        self.assertEqual(combined_service_ranking(initial, initial, []), initial)

    def test_cbn_selects_a_strict_likelihood_winner(self):
        for likelihood, expected in ((0.500001, Verdict.SUPPORTED), (0.5, Verdict.INSUFFICIENT),
                                     (0.499999, Verdict.REFUTED)):
            with self.subTest(likelihood=likelihood):
                profile = CausalProfile(
                    {"treatment": (), "effect": ("treatment",)},
                    {"effect": {(False,): {"p": 0.5}, (True,): {"p": likelihood}}},
                    {"component": "treatment"}, {"treatment": ("effect",)}, ("qualification",),
                )
                result = explain(profile, {"effect": True}, ("component",), references=("observed",))
                self.assertEqual(result.verdict, expected)
                self.assertEqual(result.candidate, "component" if expected is Verdict.SUPPORTED else None)

    def test_frozen_profile_ranks_caller_and_peer_from_competing_rpc_explanations(self):
        rule, causal = load_profile()
        candidates = ["backup", "ledger", "purchase"]
        reference = frame(rpc_events("healthy"))
        for mode, expected in (("different-port", "purchase"), ("peer-error", "ledger"), ("same-port", "backup")):
            with self.subTest(mode=mode):
                result = rank("example", candidates, reference, frame(rpc_events(mode)), rule, causal)
                self.assertEqual(result["rankings"]["empty"], tuple(candidates))
                self.assertEqual(result["rankings"]["both"][0], expected)

    def test_missing_protocol_windows_keep_reference_decision(self):
        rule, causal = load_profile()
        initial = ("caller", "database")
        prior = {"attribution": {"verdict": "supported", "candidate": "database", "reason": "verified",
                                 "references": ["reference"]}}
        result = rank("example", initial, None, None, rule, causal, prior)
        self.assertEqual(result["rankings"]["both"], ("database", "caller"))
        self.assertEqual(result["new_decisions"]["attribution"]["verdict"], "insufficient")
        self.assertNotIn("explanation", result)

    def test_conflicting_support_is_reported_with_both_references(self):
        rule, causal = load_profile()
        prior = {
            "attribution": {"verdict": "supported", "candidate": "database", "reason": "confirmed_log",
                            "references": ["log:41", "log:47"]},
            "propagation": {"verdict": "supported", "candidate": "caller", "reason": "confirmed_path",
                            "references": ["trace:12/span:26"]},
        }
        initial = ("other", "caller", "database")
        result = rank("example", initial, None, None, rule, causal, prior)

        self.assertEqual(result["rankings"]["both"], initial)
        self.assertEqual(result["rankings"]["attribution"][0], "database")
        self.assertEqual(result["rankings"]["propagation"][0], "caller")
        explanation = result["explanation"]
        self.assertEqual(explanation["status"], "conflicting_branch_support")
        self.assertEqual(explanation["resolution"], "retain_initial_order")
        for branch, decision in prior.items():
            self.assertEqual(explanation["competing_support"][branch],
                             {key: decision[key] for key in ("candidate", "reason", "references")})

    def test_reference_engine_explains_conflict_and_preserves_reference_precedence(self):
        initial = ["other", "caller", "database"]
        a = Decision(Verdict.SUPPORTED, "database", "confirmed_log", ("log:41",))
        b = Decision(Verdict.SUPPORTED, "caller", "confirmed_path", ("trace:12/span:26",))
        runtime = "nurse_stat_neural.frozen.nurse_unified_runtime"
        with (patch(f"{runtime}.attribution_decision", return_value=a),
              patch(f"{runtime}.propagation_decision", return_value=b)):
            result = rank_evidence("example", initial, EvidenceIndex(()), RuntimePlan(),
                                   reference=(0, 1), incident=(1, 2), normal_covered={})

        self.assertEqual(result["rankings"]["both"], tuple(initial))
        legacy = {arm: {"ranking": initial, "contributions": {}}
                  for arm in result["rankings"]}
        legacy["both"] = {"ranking": ["caller", "other", "database"],
                          "contributions": {"caller": {"prior_path": 1}}}
        combined = apply_reference_rankings(result, legacy, initial)
        self.assertEqual(combined["rankings"]["both"], legacy["both"]["ranking"])
        self.assertEqual(combined["explanation"]["resolution"], "retain_reference_order")
        self.assertEqual(combined["explanation"]["competing_support"],
                         result["explanation"]["competing_support"])

    def test_legacy_competing_candidates_are_reported_from_the_saved_decision(self):
        rule, causal = load_profile()
        initial = ["caller", "database"]
        result = rank("example", initial, None, None, rule, causal)
        legacy = {arm: {"ranking": initial, "contributions": {}}
                  for arm in result["rankings"]}
        legacy["both"]["abstention"] = "COMPETING_CANDIDATES"
        combined = apply_reference_rankings(result, legacy, initial)
        self.assertEqual(combined["rankings"]["both"], initial)
        self.assertEqual(combined["explanation"]["reference_abstention"], "COMPETING_CANDIDATES")
