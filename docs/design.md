## Context

The statistical question is whether a measured latency statistic is unusually large under healthy operation at the observed workload. The injected fault independently establishes which live episodes should be detected.

## Goals

- Compare a fixed robust threshold, a pooled empirical threshold, and a workload-matched empirical threshold on the same episodes.
- Learn thresholds from earlier healthy episodes. Use later healthy episodes and injected faults for evaluation.
- Preserve measured latency, sample count, context, threshold, empirical p-value when available, and the resulting action eligibility.

## Decisions

- Use each episode as the comparison unit. The empirical tail p-value is `(1 + count(calibration >= observation)) / (n + 1)`. Target size is 10% in the small pilot. A context with too few eligible reference episodes returns unknown.
- First replay RCAEval RE1-TT. Calibrate on pre-injection comparisons from the earlier half of the cases. Compare equal-width, equally spaced CPU window pairs. In the held-out cases, use pre-injection controls and post-injection measurements. Use injection type and service labels only when scoring fault detections. Report empirical-tail decisions descriptively because the snapshot sequence does not establish exchangeability.
- In the paired HTTP pilot, send real requests through a gateway to a worker. Workload type determines legitimate request processing. Extra computation at the worker generates a labeled slowdown. The experiment controller records fault mode solely for evaluating decisions.
- SREGym replication requires an isolated, working Kind cluster. Report the two-service pilot and SREGym replication by their actual environments.
- Full NURSE evaluation must still compare identical investigation and report systems with and without the calibrated check. It should assess ranking reproduction and incident explanations separately.
