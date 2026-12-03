"""Confirm metric changes using a reproducible block-bootstrap interval."""

import hashlib
import json
import math
import random
import statistics
from dataclasses import dataclass
from typing import Iterable, Literal


Observation = tuple[int, float]
Window = tuple[int, int]
Status = Literal["supported", "below_threshold", "unknown"]

BLOCK_SIZE = 5
MIN_COMPLETE_BLOCKS = 8
BOOTSTRAP_DRAWS = 999
METHOD = "nonoverlapping-block-percentile-bootstrap"


@dataclass(frozen=True)
class TestSpec:
    """A direction and minimum meaningful change in the metric's native units."""

    test_id: str
    metric: str
    delta: float
    direction: int = 1

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value.strip() for value in (self.test_id, self.metric)):
            raise ValueError("The test ID and metric are required")
        if type(self.direction) is not int or self.direction not in (-1, 1):
            raise ValueError("The direction must be 1 or -1")
        if type(self.delta) not in (int, float) or not math.isfinite(self.delta) or self.delta < 0:
            raise ValueError("The minimum effect must be finite and nonnegative")


@dataclass(frozen=True)
class TestReceipt:
    receipt_id: str
    case_id: str
    service: str
    test_id: str
    metric: str
    delta: float
    direction: int
    status: Status
    effect: float | None
    lower: float | None
    upper: float | None
    confidence_alpha: float
    reference_n: int
    target_n: int
    reference_window: Window
    target_window: Window
    reason: str
    expected_points: int
    reference_used: int
    target_used: int
    block_size: int = BLOCK_SIZE
    bootstrap_draws: int = BOOTSTRAP_DRAWS
    method: str = METHOD


def _cadence(window: Window, expected_points: int) -> int:
    start, end = window
    if type(start) is not int or type(end) is not int or end <= start:
        raise ValueError("Windows must have increasing integer boundaries")
    if (end - start) % expected_points != 0:
        raise ValueError("Window duration must be a multiple of the expected point count")
    return (end - start) // expected_points


def _regular_grid(
    rows: tuple[Observation, ...],
    window: Window,
    cadence: int,
    expected_points: int,
) -> tuple[tuple[float | None, ...], str | None]:
    grid: list[float | None] = [None] * expected_points
    start, end = window
    for timestamp, value in rows:
        if type(timestamp) is not int or not start <= timestamp < end:
            return (), "out_of_window_timestamp"
        position, remainder = divmod(timestamp - start, cadence)
        if remainder:
            return (), "off_grid_timestamp"
        if grid[position] is not None:
            return (), "duplicate_timestamp"
        if type(value) not in (int, float) or not math.isfinite(value):
            return (), "nonfinite_observation"
        grid[position] = float(value)
    return tuple(grid), None


def _complete_blocks(grid: tuple[float | None, ...]) -> list[tuple[float, ...]]:
    blocks = []
    for start in range(0, len(grid) - BLOCK_SIZE + 1, BLOCK_SIZE):
        segment = grid[start : start + BLOCK_SIZE]
        observed = tuple(value for value in segment if value is not None)
        if len(observed) == BLOCK_SIZE:
            blocks.append(observed)
    return blocks


def _median(blocks: Iterable[tuple[float, ...]]) -> float:
    return statistics.median(value for block in blocks for value in block)


def _interval(
    reference: list[tuple[float, ...]],
    target: list[tuple[float, ...]],
    *,
    direction: int,
    alpha: float,
    seed: int,
) -> tuple[float, float]:
    generator = random.Random(seed)
    differences = sorted(
        direction
        * (
            _median(generator.choices(target, k=len(target)))
            - _median(generator.choices(reference, k=len(reference)))
        )
        for _ in range(BOOTSTRAP_DRAWS)
    )
    if not all(math.isfinite(value) for value in differences):
        return math.nan, math.nan
    low_index = math.floor((len(differences) - 1) * alpha / 2)
    high_index = math.ceil((len(differences) - 1) * (1 - alpha / 2))
    return differences[low_index], differences[high_index]


def run_test(
    spec: TestSpec,
    *,
    case_id: str,
    service: str,
    reference: Iterable[Observation],
    target: Iterable[Observation],
    reference_window: Window,
    target_window: Window,
    alpha: float,
    expected_points: int = 60,
) -> TestReceipt:
    """Test whether the directed median change exceeds the minimum effect.

    The interval resamples complete time blocks separately in each window.
    It approximates uncertainty under weak dependence beyond a block and
    a stable regime within each window. Caller-supplied alpha accounts for
    how many confirmatory comparisons share a budget. The caller also fixes
    the test and windows before inspecting the confirmation observations.
    """
    if type(expected_points) is not int or expected_points <= 0:
        raise ValueError("The expected point count must be a positive integer")
    if type(alpha) not in (int, float) or not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("Alpha must be finite and between zero and one")
    ref_cadence = _cadence(reference_window, expected_points)
    target_cadence = _cadence(target_window, expected_points)
    if ref_cadence != target_cadence or reference_window[1] > target_window[0]:
        raise ValueError("Reference and target require disjoint, ordered windows of equal cadence")

    reference = tuple(reference)
    target = tuple(target)
    ref_grid, ref_error = _regular_grid(reference, reference_window, ref_cadence, expected_points)
    target_grid, target_error = _regular_grid(target, target_window, target_cadence, expected_points)
    identity = (
        METHOD,
        BLOCK_SIZE,
        MIN_COMPLETE_BLOCKS,
        BOOTSTRAP_DRAWS,
        case_id,
        service,
        spec.test_id,
        spec.metric,
        spec.delta,
        spec.direction,
        reference_window,
        target_window,
        alpha,
        expected_points,
        ref_grid,
        target_grid,
        ref_error,
        target_error,
        len(reference),
        len(target),
    )
    digest = hashlib.sha256(
        json.dumps(identity, ensure_ascii=True, allow_nan=False).encode("utf-8")
    ).hexdigest()

    ref_blocks = _complete_blocks(ref_grid)
    target_blocks = _complete_blocks(target_grid)
    reference_used = len(ref_blocks) * BLOCK_SIZE
    target_used = len(target_blocks) * BLOCK_SIZE
    minimum_used = max(MIN_COMPLETE_BLOCKS * BLOCK_SIZE, math.ceil(expected_points * 2 / 3))

    status: Status = "unknown"
    effect = lower = upper = None
    if ref_error or target_error:
        reason = f"reference_{ref_error}" if ref_error else f"target_{target_error}"
    elif min(reference_used, target_used) < minimum_used:
        reason = "insufficient_complete_blocks"
    elif alpha < 2 / (BOOTSTRAP_DRAWS + 1):
        reason = "insufficient_bootstrap_resolution"
    else:
        effect = spec.direction * (_median(target_blocks) - _median(ref_blocks))
        lower, upper = _interval(
            ref_blocks, target_blocks, direction=spec.direction, alpha=alpha,
            seed=int(digest[:16], 16),
        )
        if not all(math.isfinite(value) for value in (effect, lower, upper)):
            effect = lower = upper = None
            reason = "nonfinite_estimate"
        elif lower > spec.delta:
            status, reason = "supported", "interval_above_minimum_effect"
        elif upper < spec.delta:
            status, reason = "below_threshold", "interval_below_minimum_effect"
        else:
            reason = "interval_overlaps_minimum_effect"

    return TestReceipt(
        receipt_id=digest,
        case_id=case_id,
        service=service,
        test_id=spec.test_id,
        metric=spec.metric,
        delta=spec.delta,
        direction=spec.direction,
        status=status,
        effect=effect,
        lower=lower,
        upper=upper,
        confidence_alpha=alpha,
        reference_n=len(reference),
        target_n=len(target),
        reference_window=reference_window,
        target_window=target_window,
        reason=reason,
        expected_points=expected_points,
        reference_used=reference_used,
        target_used=target_used,
    )
