# NURSE

NURSE localizes suspected root services in microservice incidents and produces evidence-linked investigation reports. Version 0.2.0 is the baseline for subsequent experiments. Its default `sre` profile computes initial rankings from sustained telemetry shifts. An optional agent proposes checks that NURSE evaluates on separate confirmation windows.

[Datasets](#datasets) · [Survey questionnaire and findings](#appendix-a-a-survey-on-barriers-to-adopting-academic-aiops-tools)

## Datasets

The [NURSE snapshot collection on Zenodo](https://zenodo.org/records/25448409) contains **240 incidents** from two controlled microservice deployments. Each archive is independently downloadable. The case counts below refer to the NURSE collection.

| Benchmark | Cases | Service roots | Host roots | Metric interval | Download |
| --- | ---: | ---: | ---: | ---: | --- |
| [SREGym](https://github.com/SREGym/SREGym) | 120 | 96 | 24 | 15 s | [SREGym ZIP (671 MB)](https://zenodo.org/records/25448409/files/NURSE-SREGym-120-v1.zip?download=1) |
| [AIOpsLab](https://github.com/microsoft/AIOpsLab) | 120 | 96 | 24 | 5 s | [AIOpsLab ZIP (652 MB)](https://zenodo.org/records/25448409/files/NURSE-AIOpsLab-120-v1.zip?download=1) |

Each case pairs baseline and incident windows with metrics, logs, distributed traces, and pod inventories. The two datasets contain separate cohorts. Each archive includes a README, a case index, and SHA-256 checksums.

1. Extract either ZIP and run `python verify.py` from the extracted dataset directory with Python 3.9 or later.
2. Use `snapshot-index.jsonl` to find each case. For blind localization, pass only its `observations/` directory to the method. Reserve `truth.json` and the target scope for evaluation.
3. For the multimodal NURSE implementation, use the [frozen code](https://github.com/molujia/NURSE/tree/0992741b6cc2d8ecd3ae12b1a9bfe96de71a603a) and its [snapshot replay guide](https://github.com/molujia/NURSE/blob/0992741b6cc2d8ecd3ae12b1a9bfe96de71a603a/docs/frozen-localization.md). The v0.2.0 commands below use the separate RCAEval RE1-TT dataset.

**Dataset version 1.0** · [DOI 10.5281/zenodo.25448409](https://doi.org/10.5281/zenodo.25448409) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

The release uses opaque case IDs, remapped infrastructure addresses, and masked or pseudonymized fields. Methods that depend on exact log text may produce different results on the released snapshots.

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

## Appendix A. A Survey on Barriers to Adopting Academic AIOps Tools

**Background**

This survey investigates factors affecting the adoption of AIOps tools proposed in academic research. These tools include AI-assisted anomaly detection, root cause analysis, incident diagnosis, and remediation tools.

Please answer based on your professional experience over the past 12 months.

### Q1. Experience with Academic AIOps Tools

Which of the following best describes your experience?

- I was not aware of such tools.
- I was aware of such tools but had never tried them.
- I had evaluated or tested such tools outside production.
- I had used such tools occasionally in production.
- I had used such tools regularly in production.

### Q2. Barriers to Adoption

To what extent has each of the following factors limited your adoption or use of academic AIOps tools in production environments?

Please evaluate each factor independently.

**Response options**

- 1 — Not a barrier
- 2 — Minor barrier
- 3 — Moderate barrier
- 4 — Major barrier
- 5 — Very major barrier
- N/A — Not applicable or insufficient knowledge to assess

| ID | Factor | Description |
|---|---|---|
| C0 | Accuracy | Insufficient accuracy of tool outputs. |
| C1 | Verifiability | Difficulty verifying whether the outputs are trustworthy. |
| C2 | Maintainability | Difficulty debugging or modifying the tool. |
| C3 | Usability | High effort required to learn and use the tool. |
| C4 | Applicability | Mismatch between supported scenarios and practical needs. |
| C5 | Robustness | Unreliable performance under changing or unfamiliar conditions. |
| C6 | Actionability | Limited guidance for subsequent troubleshooting or remediation. |
| C7 | Efficiency | Excessive time required to produce results. |
| C8 | Operational Cost | High resource or financial costs of running the tool. |
| C9 | Integrability | Difficulty integrating the tool into existing operational workflows. |
| C10 | Safety | Risk of causing or worsening production incidents. |
| C11 | Security and Privacy | Risks to the security or confidentiality of production systems and data. |
| C12 | Reproducibility | Difficulty reproducing the performance reported in academic studies. |
| C13 | Sustainability | Lack of long-term maintenance or technical support. |
| C14 | Cost-effectiveness | Insufficient practical benefits relative to adoption costs. |
| C15 | Accountability | Unclear responsibility for adverse outcomes caused by the tool. |
| C16 | Awareness | Lack of awareness of available academic AIOps tools. |

### Q3. Other Barriers (Optional)

Are there any other factors that have limited your adoption or use of academic AIOps tools?

Please specify \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

### Survey findings

We surveyed 30 practitioners to understand why academic AIOps tools see limited use and why practitioners may hesitate to adopt them. The table lists the three most frequently reported concerns.

| Rank | Concern | Respondents (out of 30) |
| ---: | --- | ---: |
| 1 | **Verifiability (C1).** The output was confusing and hard to verify. | 25 |
| 2 | **Maintainability (C2).** The tool was hard to debug or improve. | 20 |
| 3 | **Accuracy (C0).** The tool's outputs were not accurate enough. | 19 |

Verifiability and maintainability each concerned more respondents than accuracy did. Yet evaluations of existing methods tend to focus on accuracy and give little attention to the other two concerns.

Two responses illustrate why these concerns matter in practice.

> We'd have to deploy them in a test environment, fine-tune them, and run our own tests. But we're not ML experts, and we're not exactly comfortable deploying something that none of us really understands.

> The output looks right, but I don't trust it. We're the ones who get blamed, not the AI. So we end up having to double-check everything it tells us. And sometimes, AI just makes things up. That's what worries us.

These concerns likely contribute to low adoption among practitioners.

### Working definitions

- **Interpretability** means that site reliability engineers (SREs) can fully understand how the mechanism works.
- **Explainability** means that SREs can quickly and easily review the mechanism's output.
