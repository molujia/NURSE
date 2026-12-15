from unittest import TestCase
from unittest.mock import Mock

from nurse_stat_neural.removal import RemovalAgent, Repair, Verification


class RemovalAgentTests(TestCase):
    def setUp(self):
        self.model = Mock()
        self.agent = RemovalAgent(self.model)
        self.repairs = (Repair("a", "db", "target_port", "observed drift"),
                        Repair("b", "unrelated", "limit", "observed drift"))

    def test_selects_only_a_registered_ranked_repair(self):
        self.model.return_value = "a"
        self.assertEqual(self.agent.select(["frontend", "db"], self.repairs), self.repairs[0])
        stage, evidence, choices = self.model.call_args.args
        self.assertEqual(stage, "select")
        self.assertEqual(choices, ("abstain", "a"))
        self.assertEqual(evidence["proposals"][0]["candidate_rank"], 2)
        self.model.return_value = "b"
        with self.assertRaises(ValueError):
            self.agent.select(["frontend", "db"], self.repairs)

    def test_no_evidence_means_no_model_or_change(self):
        self.assertIsNone(self.agent.select(["frontend"], self.repairs))
        self.model.assert_not_called()

    def test_independent_observations_control_the_recovery_verdict(self):
        self.model.return_value = "recovered"
        for evidence, expected in ((Verification(True, True, True, 300), "recovered"),
                                   (Verification(True, True, True, 299), "inconclusive"),
                                   (Verification(False, True, True, 301), "failed"),
                                   (Verification(True, True, None, 301), "inconclusive")):
            with self.subTest(evidence=evidence):
                outcome = self.agent.assess(evidence, 300)
                self.assertEqual(outcome["verified"], expected)
                self.assertEqual(outcome["agree"], expected == "recovered")
