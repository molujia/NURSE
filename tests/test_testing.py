import math
import unittest

from nurse_stat_neural.testing import TestSpec as Spec
from nurse_stat_neural.testing import run_test


class StatisticalTestingTests(unittest.TestCase):
    reference_window = (-120, -60)
    target_window = (120, 180)
    spec = Spec("cpu_change", "cpu", delta=2.0)

    def evaluate(self, reference, target, **kwargs):
        return run_test(
            kwargs.pop("spec", self.spec),
            case_id="case-a",
            service="payment",
            reference=reference,
            target=target,
            reference_window=self.reference_window,
            target_window=self.target_window,
            alpha=kwargs.pop("alpha", 0.05),
            **kwargs,
        )

    @staticmethod
    def series(window, value, step=1):
        return [(timestamp, value(timestamp)) for timestamp in range(*window, step)]

    def test_reproduces_directed_effect_and_interval_from_identical_evidence(self):
        reference = self.series(self.reference_window, lambda timestamp: 4.2 + timestamp % 5)
        target = self.series(self.target_window, lambda timestamp: 14.2 + timestamp % 5)
        receipt = self.evaluate(reference, target)
        self.assertEqual(receipt, self.evaluate(reversed(reference), reversed(target)))
        self.assertEqual(receipt.status, "supported")
        self.assertAlmostEqual(receipt.effect, 10.0)
        self.assertAlmostEqual(receipt.lower, 10.0)
        self.assertAlmostEqual(receipt.upper, 10.0)
        different_target = self.series(self.target_window, lambda timestamp: 17.2 + timestamp % 5)
        self.assertNotEqual(receipt.receipt_id, self.evaluate(reference, different_target).receipt_id)

    def test_reverses_direction_for_a_decline(self):
        reference = self.series(self.reference_window, lambda _: 10.0)
        target = self.series(self.target_window, lambda _: 2.0)
        self.assertEqual(self.evaluate(reference, target).status, "below_threshold")
        receipt = self.evaluate(reference, target, spec=Spec("cpu_decline", "cpu", 2.0, -1))
        self.assertEqual(receipt.status, "supported")
        self.assertEqual(receipt.effect, 8.0)

    def test_varied_block_effects_keep_a_threshold_in_the_interval_unresolved(self):
        reference = self.series(self.reference_window, lambda _: 4.0)
        target = self.series(self.target_window, lambda timestamp: 3.0 if timestamp < 150 else 9.0)
        receipt = self.evaluate(reference, target)
        self.assertEqual(receipt.status, "unknown")
        self.assertLess(receipt.lower, self.spec.delta)
        self.assertGreater(receipt.upper, self.spec.delta)

    def test_entire_missing_blocks_are_omitted_and_counted(self):
        reference = self.series(self.reference_window, lambda _: 1.0)[:-20]
        target = self.series(self.target_window, lambda _: 5.0)
        receipt = self.evaluate(reference, target)
        self.assertEqual(receipt.status, "supported")
        self.assertEqual(receipt.reference_used, 40)
        receipt = self.evaluate(reference[:-1], target)
        self.assertEqual(receipt.status, "unknown")
        self.assertEqual(receipt.reference_n, 39)
        self.assertEqual(receipt.reference_used, 35)
        self.assertIsNone(receipt.effect)

    def test_sparse_blocks_do_not_treat_missing_traffic_as_independent_data(self):
        reference = [
            (timestamp, 1.0)
            for timestamp in range(*self.reference_window)
            if timestamp % 5 != 0
        ]
        target = self.series(self.target_window, lambda _: 5.0)
        receipt = self.evaluate(reference, target)
        self.assertEqual(receipt.reference_n, 48)
        self.assertEqual(receipt.reference_used, 0)
        self.assertEqual(receipt.reason, "insufficient_complete_blocks")

    def test_nonfinite_and_duplicate_measurements_return_unknown(self):
        reference = self.series(self.reference_window, lambda _: 1.0)
        target = self.series(self.target_window, lambda _: 5.0)
        cases = [
            ([(120, math.nan)] + target[1:], "target_nonfinite_observation"),
            ([target[0]] + target, "target_duplicate_timestamp"),
            (target + [(180, 1.0)], "target_out_of_window_timestamp"),
        ]
        for observations, reason in cases:
            with self.subTest(reason=reason):
                receipt = self.evaluate(reference, observations)
                self.assertEqual(receipt.status, "unknown")
                self.assertEqual(receipt.reason, reason)

    def test_off_grid_observations_are_rejected(self):
        reference = self.series(self.reference_window, lambda _: 1.0, step=2)
        target = self.series(self.target_window, lambda _: 5.0, step=2)
        target[1] = (123, 5.0)
        receipt = self.evaluate(reference, target, expected_points=30)
        self.assertEqual(receipt.status, "unknown")
        self.assertEqual(receipt.reason, "target_off_grid_timestamp")

    def test_invalid_specs_are_rejected(self):
        with self.assertRaises(ValueError):
            Spec("cpu_decline", "cpu", 2.0, True)
        with self.assertRaises(ValueError):
            Spec("cpu_change", "cpu", math.inf)
        with self.assertRaises(ValueError):
            Spec("cpu_change", "cpu", "2")

    def test_error_budget_beyond_bootstrap_resolution_returns_unknown(self):
        reference = self.series(self.reference_window, lambda _: 1.0)
        target = self.series(self.target_window, lambda _: 5.0)
        receipt = self.evaluate(reference, target, alpha=0.001)
        self.assertEqual(receipt.reason, "insufficient_bootstrap_resolution")


if __name__ == "__main__":
    unittest.main()
