import copy
import unittest

from nurse_stat_neural.__main__ import verify
from nurse_stat_neural.agents import FixtureAgents
from nurse_stat_neural.dataset import Telemetry
from nurse_stat_neural.diagnosis import investigate
from nurse_stat_neural.learning import FaultPair, HealthyCheck, build_snapshot


def demo(agents=None, history=None, matching_signal=False):
    series = {}
    for service, scout_level, confirm_level in (
        ("a-service", 10.8, 10.0), ("b-service", 10.6 if matching_signal else 10.2, 20.0),
    ):
        series[service, "cpu"] = tuple(
            (time, 10.0 if time < 0 else scout_level if time < 60 else confirm_level)
            for time in range(-240, 300)
        )
    telemetry = Telemetry("test-case", 10_000_000, series)
    return investigate(telemetry, agents or FixtureAgents(), history)


class InvestigationTests(unittest.TestCase):
    def test_sre_ranks_sustained_workload_loss_over_one_block_resource_spike(self):
        telemetry = Telemetry("sre-test", 10_000_000, {
            ("a-service", "cpu"): tuple(
                (t, 1000.0 if 0 <= t < 15 else 10.0) for t in range(-240, 300)
            ),
            ("a-service", "workload"): tuple((t, 10.0) for t in range(-240, 60)),
            ("b-service", "workload"): tuple(
                (t, 1.0 if 0 <= t < 30 else 10.0) for t in range(-240, 60)
            ),
        })
        outcome = investigate(telemetry, FixtureAgents(), profile="sre")
        self.assertEqual(outcome["initial"][0]["service"], "b-service")
        self.assertEqual(outcome["initial"][0]["base_metric"], "workload")
        self.assertEqual(verify(outcome), outcome["ranking_replay_digest"])

    def test_valid_measurement_revises_the_rank_and_has_a_replayable_claim(self):
        run = demo()
        self.assertEqual(run["initial"][0]["service"], "a-service")
        self.assertEqual(run["final"][0]["service"], "b-service")
        self.assertEqual(len(run["report"]["claims"]), 2)
        self.assertEqual(verify(run), run["ranking_replay_digest"])

    def test_replay_detects_a_missing_claim_dependency(self):
        run = copy.deepcopy(demo())
        dependency = run["report"]["claims"][0]["required"][0]
        run["report"]["graph"]["nodes"].pop(dependency)
        with self.assertRaisesRegex(ValueError, "invalid evidence closure"):
            verify(run)

    def test_expired_history_falls_back_and_future_history_is_rejected(self):
        snapshot = build_snapshot([], [], cutoff=1, test_ids=("shift-v1:cpu:1:2",))
        run = demo(history=snapshot)
        self.assertEqual(run["history_status"], "expired")
        self.assertEqual(run["final"], demo()["final"])
        self.assertEqual(verify(run), run["ranking_replay_digest"])
        future = build_snapshot([], [], cutoff=10_000_000)
        with self.assertRaisesRegex(ValueError, "precede"):
            demo(history=future)

    def test_promoted_weight_applies_only_to_a_comparable_discovery_pair(self):
        test_id = "shift-v1:cpu:1:2"
        healthy = [HealthyCheck(
            f"healthy-{i}", 9_900_000 + i, 9_900_100 + i, test_id,
            "a-service", "below_threshold", f"healthy-receipt-{i}",
        ) for i in range(30)]
        faults = [FaultPair(
            f"fault-{i}", 9_900_200 + i, 9_900_300 + i, test_id,
            "b-service", "a-service", "supported", "below_threshold",
            f"root-receipt-{i}", f"control-receipt-{i}",
        ) for i in range(12)]
        snapshot = build_snapshot(healthy, faults, cutoff=9_999_999)
        self.assertGreater(snapshot.weight(test_id), 0)
        compatible = demo(history=snapshot, matching_signal=True)
        self.assertGreater(compatible["final"][0]["contributions"][0]["learned_weight"], 0)
        unmatched = demo(history=snapshot)
        self.assertEqual(unmatched["final"][0]["contributions"][0]["learned_weight"], 0)
        self.assertEqual(verify(compatible), compatible["ranking_replay_digest"])


if __name__ == "__main__":
    unittest.main()
