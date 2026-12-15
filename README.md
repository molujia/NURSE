# NURSE

NURSE localizes root causes in microservice incidents and preserves the evidence behind its rankings. The **2026-12-14 research freeze** is an interim version of the multimodal localizer for service and host incidents.

## Frozen localization workflow

NURSE ranks candidates using shifts and residuals in healthy and incident telemetry. The evidence attribution branch checks whether an observation at one service supports a named dependency, while preserving the original observer. The causal Bayesian network compares competing propagation explanations using parameters qualified on controlled development windows. Qualified rules and model choices are frozen before ranking. Incident-time ranking is deterministic and makes zero LLM requests.

Run the tests from the repository root with Python 3.12. The [snapshot replay guide](docs/frozen-localization.md) describes the input contract and the different requirements for statistical ranking and reference evidence.

The [cold-start workflow](docs/cold-start-controls.md) plans matched controls from healthy observations, screens the returned evidence, and exports independently qualified configurations for new deployments.

## Blind fault removal on SREGym

The **2026-12-15 blind fault-removal freeze** adds a separate repair stage after deterministic localization. The repair model receives candidate ranks, sanitized differences between healthy and live configuration, and checks for business recovery. The evaluator keeps fault activation and ground truth outside the repair model's input.

Eight of ten live cases passed diagnosis, fault removal, and business recovery. The evaluator restored the other two after the repair model failed to return a usable response. See the [experiment guide](experiments/sregym/blind_removal/README.md) and [aggregate results](benchmarks/sregym-blind-removal-20261215.json).

~~~bash
python -B -m unittest discover -s tests
python -B -m nurse_stat_neural.frozen --help
~~~

## Frozen evaluation

Top-k entries are hit counts over the same 120 registered cases per benchmark. OpenAI and DeepSeek identify the model used during offline profile selection. The AIOpsLab results use different qualified reference options. On SREGym the newly qualified protocol rules abstained on all 120 cases, and the full rankings in all four arms matched the prior SREGym freeze.

| Benchmark | Frozen configuration | Top-1 | Top-3 | Top-5 | MRR |
| --- | --- | ---: | ---: | ---: | ---: |
| SREGym | Shared reference | 95 | 101 | 106 | 0.83245 |
| AIOpsLab | OpenAI | 70 | 92 | 101 | 0.69574 |
| AIOpsLab | DeepSeek | 72 | 93 | 101 | 0.70796 |

The [aggregate receipt](benchmarks/frozen-20261214.json) includes the initial order, both individual branches and the combined result. The AIOpsLab cohort was used to investigate coverage gaps and then replayed in full. These scores describe replay on that cohort.

## Dataset availability

| Snapshot dataset | Download |
| --- | --- |
| SREGym | |
| AIOpsLab | |

## Earlier RE1-TT experiment (v0.2.0)

Run the legacy experiment from the repository root with Python 3.10 or later. Download and extract RCAEval RE1-TT. Point the CLI to the directory containing the fault-scenario folders. Each case directory contains `simple_data.csv` and `inject_time.txt`. [RCAEval project](https://github.com/phamquiluan/RCAEval) · [Dataset files](https://zenodo.org/records/14590730)

```bash
RE1_TT=/path/to/RE1-TT
mkdir -p results
python -B -m unittest discover -s tests
python -B -m nurse_stat_neural inventory --dataset "$RE1_TT"
```

The inventory returns opaque case IDs. Run a single case with `run --case CASE_ID` or use the six-case trial to exercise the full pipeline with deterministic agent responses.

```bash
python -B -m nurse_stat_neural trial --dataset "$RE1_TT" \
  --provider fixture --ranking-profile legacy --out results/pilot
```

### Reproduce the RE1-TT evaluation

NURSE uses the first 62 cases chronologically for development. It evaluates the later cases after excluding the six cases already inspected in the trial, leaving 57 cases. The benchmark supplies the injection timestamp as the incident anchor and uses the root service label for scoring. [Excluded trial cases](benchmarks/re1-tt-exclusions.json)

```bash
EXCLUDED=benchmarks/re1-tt-exclusions.json
python -B -m nurse_stat_neural.rank_benchmark --dataset "$RE1_TT" \
  --split holdout --exclude-manifest "$EXCLUDED" \
  --provider rank-only --profile legacy --out results/legacy
python -B -m nurse_stat_neural.rank_benchmark --dataset "$RE1_TT" \
  --split holdout --exclude-manifest "$EXCLUDED" \
  --provider rank-only --profile sre --out results/sre
```

For live investigation, run on Linux with access to the OpenAI API. Supply the path to an existing JSON credential file containing an `apiKey` string. Keep the credential file outside the repository.

```bash
python -B -m nurse_stat_neural.rank_benchmark --dataset "$RE1_TT" \
  --split holdout --exclude-manifest "$EXCLUDED" --profile sre \
  --provider openai --model gpt-4o-mini-2024-07-18 \
  --credential-json /path/to/credentials.json --out results/openai
```

The benchmark writes the cohort manifest, per-case records, evaluation rows, and aggregate counts. Repeat the command with the same options and output directory to resume missing cases. The reference experiments used Linux with Python 3.12.7. Use that environment for exact score and digest replay. [Credential and SSH relay setup](CREDENTIALS.md)

```bash
python -B -m nurse_stat_neural replay --run results/openai/CASE_ID.json
```

| Configuration | Top-1 | Top-3 | Top-5 |
| --- | ---: | ---: | ---: |
| Legacy initial ranking | 16/57 | 39/57 | 43/57 |
| Tuned initial ranking | 38/57 | 51/57 | 52/57 |
| Tuned ranking after GPT-4o mini investigation | 38/57 | 51/57 | 52/57 |

The tuned initial ranker uses statistical rules and achieves **66.7% Top-1**. All 57 final service orders matched their initial orders in the GPT-4o mini experiment.
