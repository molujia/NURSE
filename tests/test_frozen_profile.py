import unittest

from nurse_stat_neural.frozen import load_profile
from nurse_stat_neural.frozen.fusion import combined_service_ranking
from nurse_stat_neural.frozen.runtime import rank
from test_protocol_evidence import frame, rpc_events


class FrozenProfileTests(unittest.TestCase):
    def test_statistical_fusion_accepts_both_component_orders(self):
        initial = ["caller", "peer"]
        self.assertEqual(combined_service_ranking(initial, initial, []), initial)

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
