## ADDED Requirements

### Requirement: Replay a bounded diagnostic update

The system SHALL register eligible checks before evaluating their confirmation windows and SHALL record the inputs to each score update and the dependencies of each factual report claim.

#### Scenario: Replay accepted and unresolved evidence

- **WHEN** a case includes accepted or unresolved checks
- **THEN** replay reproduces its initial and final rankings from disclosed score inputs
- **AND** unresolved checks remain visible as unresolved in the report

### Requirement: Publish reusable checks from independently verified cohorts

The system SHALL derive a new weight only after independently verified healthy outcomes and resolved fault pairs pass separate publication gates before the current incident.

#### Scenario: Apply a zero-history or expired-history fallback

- **WHEN** a case lacks a usable prior history version
- **THEN** seed rules can use qualifying local measurements
- **AND** the archived absence or expiry of history is visible in the run record

### Requirement: Replay initial localization with sustained metric evidence

The SRE profile SHALL record the selected telemetry columns and directional block shifts used to score the initial ranking. It SHALL use discovery samples disjoint from its diagnostic confirmation samples. Its executable records SHALL identify the ranking profile for replay.

#### Scenario: Compare localization on an untouched chronological cohort

- **WHEN** a ranking profile is selected on development cases and evaluated on later incidents
- **THEN** the evaluator uses the same later incidents for the legacy comparison and excludes the previously inspected cases
- **AND** the evaluator reports Top-1, Top-3 and Top-5 counts with the cohort size and provider
