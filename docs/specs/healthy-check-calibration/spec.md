## ADDED Requirements

### Requirement: Reproducible healthy check calibration

The pilot SHALL learn reference thresholds from healthy episodes and SHALL use disjoint labeled episodes to measure false activations and slowdown detections.

#### Scenario: Evaluate a supported workload context

- **WHEN** an episode matches a calibrated workload and has enough valid measurements
- **THEN** the decision receipt records its context, measured statistic, reference size, empirical tail probability, and decision

#### Scenario: Abstain when the operating context is unsupported

- **WHEN** a workload context has too few healthy reference episodes
- **THEN** the matched rule records an unknown decision
