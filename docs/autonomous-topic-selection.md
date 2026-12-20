# Automatic investigation topic selection

Preparation runs after healthy-window evaluation and before incident ranking. It produces a measured topic plan and binds any usable qualification receipts to the reference profiles. It uses the observation-statistics role's existing healthy report. It does not read localization labels or use model calls to choose default settings.

## Prepare from a completed capture

```bash
python -B -m nurse_stat_neural.frozen.prepare \
  --trace-manifest capture/healthy-traces.json \
  --out results/preparation.json
```

The trace manifest has a `windows` array. Each window has `id`, `start` and `end` in Unix seconds, `golden`, `complete`, `sampling_probability`, and paths `traces` and `pods` relative to the manifest. Confirmed complete healthy windows from one sampling regime form the observation exposure. The collector should only attest completeness for the observed workload, such as a registered probe panel. Counts must not be interpreted as rates of application traffic outside that panel. The planner counts completed, successful, uniquely bound client/server span pairs by caller, callee and operation. It accepts gRPC operation attributes and typed HTTP server routes. Duplicated spans count once.

The healthy report is the existing statistics evaluator output with `catalog_sha256`, `checks` and `windows`. A check's false activation rate is the count of active states divided by measured healthy windows. Unknown states contribute to the coverage calculation. They do not count as inactive. For a documented capture without these statistics, an empty report with no checks leaves the activation strata unfilled.

The default inputs are `healthy-statistics.json` and `qualification/` beside the capture manifest. Collectors with a different layout can supply `--healthy-report` and `--receipts`.

A normalized call inventory can also be supplied with `--call-inventory`. Each record contains `path`, `observed_calls`, `exposure_seconds` and `sampling_probability`. That entry point uses already measured counts. It does not certify observation coverage by itself.

## Selection, qualification and ranking

NURSE allocates candidates to four strata, taking the observed high and low ends of call frequency and false activation rate. Selection walks the strata in order at each quota level. It reserves a complete control package for each unique topic. A topic can fill more than one stratum when the eligible alternatives run out. If all score values tie, the report marks the equal extrema. The chosen items are representatives of the tie, not evidence of a measured high-to-low contrast.

A registered receipts directory needs no operator choice of route, error signature or profile grid point. Exact receipt fingerprints restore the qualified protocol, SREGym and AIOpsLab reference configurations as applicable. The provenance records each fingerprint and the resulting profile seal. A `protocol-controls` subdirectory with completed paired controls additionally supports requalification. In this mode the endpoint pair and operation are inferred from the caller/callee treatment and held-back windows, and the existing qualification code verifies the sham, the storage identity contrasts and recovery. Matching selected topics receive a qualification readback. When a registered reference and a requalification are both present, their executable rules must match.

Preparation queues selected topics without usable controls in `topic_plan.planned`. A queued topic is an experimental intent, not a qualified rule. The capture and intervention executors operate outside this command. It neither launches interventions nor accepts an unverified capture as a new rule. An unknown environment can still produce a topic plan and a statistical ranking.

Pass `--preparation results/preparation.json` to the snapshot CLI to use its qualified protocol profile. When no profile is present, its protocol branches abstain. Existing SREGym and AIOpsLab case-level reference decisions are consumed through the same `--prior` and `--legacy-arms` options with the corresponding qualified profile present. The offline preparation choices do not alter RCL's initial statistics, candidate inventory, branch precedence or conflict explanation.

## Parameters for later sensitivity experiments

Override policy values with `--policy policy.json`. These parameters change investigation coverage or the planned number of matched control arms. They do not directly change a ranking or relax rule qualification.

| Parameter | Default | Effect | Suggested points |
| --- | ---: | --- | --- |
| `topics_per_tail` | 1 | Maximum number of nominations in each of the four strata. A duplicated nomination can share its control package. | 0, 1, 2, 3, 4 |
| `max_control_arms` | 24 | Hard planning cap. The selector never reserves part of an experiment. | 0, 6, 12, 24, 48 |
| `min_calls` | 2 | Minimum uniquely observed calls for a path to enter either frequency stratum. | 1, 2, 4, 8, 16 |
| `min_measured_healthy_windows` | 18 | Minimum measured healthy-window denominator before a statistic is eligible. | 6, 12, 18, 24, 36 |
| `min_healthy_coverage` | 0.95 | Minimum measured fraction of eligible healthy windows. | 0.60, 0.75, 0.85, 0.95, 1.00 |

Two matched blocks and three arms per block are fixed parts of the planning contract. They provide a development block and a separate confirmation block, each with treatment, alternative and sham. Recovery remains a qualification requirement. The sampling probability and the available window length are capture metadata. They are neither planner knobs nor substitutes for evidence qualification.

A sensitivity run should first compare selected topics, filled strata, case coverage and reserved arms at the same inputs. Rank accuracy is comparable only for settings with actual independently qualified downstream profiles. Windows that are too short or checks with inadequate denominators stay unassessed. This proposal does not change the prior RCL sensitivity parameter list.
