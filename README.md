# NURSE

NURSE localizes suspected root services in microservice incidents and produces evidence-linked investigation reports. Version 0.2.0 is the baseline for subsequent experiments. Its default `sre` profile computes initial rankings from sustained telemetry shifts. An optional agent proposes checks that NURSE evaluates on separate confirmation windows.

## Setup and data

Run the commands below from the repository root with Python 3.10 or later. The core uses the Python standard library. Download and extract RCAEval RE1-TT. Point the CLI to the directory containing the fault-scenario folders. Each case directory contains `simple_data.csv` and `inject_time.txt`. [RCAEval project](https://github.com/phamquiluan/RCAEval) · [Dataset files](https://zenodo.org/records/14590730)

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

## Reproduce the RE1-TT evaluation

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
