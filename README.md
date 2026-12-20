# NURSE

NURSE localizes root causes in microservice incidents and preserves the evidence behind its rankings. The default branch contains the [frozen implementation](https://github.com/molujia/NURSE/commit/0992741b6cc2d8ecd3ae12b1a9bfe96de71a603a) used for multimodal service and host localization, cold-start preparation, and blind fault removal.

[Datasets](#datasets) · [Quick start](#quick-start) · [Survey questionnaire and findings](#appendix-a-a-survey-on-barriers-to-adopting-academic-aiops-tools)

## Datasets

The evaluation uses three 120-case cohorts. The [NURSE release on Zenodo](https://zenodo.org/records/25448409) contains the SREGym and AIOpsLab snapshots. Train Ticket (TT) is distributed separately by [RCAEval](https://github.com/phamquiluan/RCAEval).

| Benchmark and source | Cases | Composition | Download |
| --- | ---: | --- | --- |
| [SREGym](https://github.com/SREGym/SREGym) | 120 | 96 service roots, 24 host roots · 15 s metric interval | [SREGym ZIP (671 MB)](https://zenodo.org/records/25448409/files/NURSE-SREGym-120-v1.zip?download=1) |
| [AIOpsLab](https://github.com/microsoft/AIOpsLab) | 120 | 96 service roots, 24 host roots · 5 s metric interval | [AIOpsLab ZIP (652 MB)](https://zenodo.org/records/25448409/files/NURSE-AIOpsLab-120-v1.zip?download=1) |
| [Train Ticket (RCAEval)](https://github.com/phamquiluan/RCAEval) | 120 | 90 RE2-TT cases and 30 RE3-TT cases | [RCAEval datasets](https://zenodo.org/records/14590730) |

### SREGym and AIOpsLab

Each case pairs baseline and incident windows with metrics, logs, distributed traces, and pod inventories. The two datasets contain separate cohorts. Each archive includes a README, a case index, and SHA-256 checksums.

1. Extract either ZIP and run `python verify.py` from the extracted dataset directory with Python 3.9 or later.
2. Use `snapshot-index.jsonl` to find each case. For blind localization, pass only its `observations/` directory to the method. Reserve `truth.json` and the target scope for evaluation.
3. Follow the [snapshot replay guide](docs/frozen-localization.md) for service and host candidate inventories, reference inputs, and ranking output.

**SREGym and AIOpsLab snapshots, version 1.0** · [DOI 10.5281/zenodo.25448409](https://doi.org/10.5281/zenodo.25448409) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

The release uses opaque case IDs, remapped infrastructure addresses, and masked or pseudonymized fields. Methods that depend on exact log text may produce different results on the released snapshots.

### Train Ticket (TT)

Select **RE2-TT** and **RE3-TT** from the [RCAEval release](https://zenodo.org/records/14590730). Both include metrics, logs, and traces. See the [RCAEval repository](https://github.com/phamquiluan/RCAEval) for the upstream layout and terms. TT uses the historical ordered-trace propagation analysis. The frozen snapshot CLI expects the NURSE observation layout. The historical TT adapter is not included in this checkout. The [earlier RE1-TT experiment](#earlier-re1-tt-experiment-v020) uses a different cohort.

## Quick start

Clone the default branch and use Python 3.12 in a fresh virtual environment. The following commands check the frozen localizer and the repair policy offline. No API key or live cluster is required for these checks.

```bash
git clone https://github.com/molujia/NURSE.git
cd NURSE
python -m pip install numpy==2.3.5 scipy==1.16.3 drain3==0.9.11
python -B -m unittest discover -s tests
python -B -m unittest discover -s experiments/sregym/blind_removal -p 'test*.py'
python -B -m nurse_stat_neural.frozen --help
```

### Rank one service snapshot

Extract the SREGym ZIP under the repository root. Run this example from that root. It uses the first snapshot in the v1 index and builds the service candidate list from the normal and incident pod inventories without opening the label file.

```python
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from nurse_stat_neural.frozen.native.observations import read_case

root = Path("NURSE-SREGym-120-v1")
with (root / "snapshot-index.jsonl").open(encoding="utf-8") as index:
    obs = root / json.loads(next(index))["observations"]
services = sorted(read_case(obs).services)

with TemporaryDirectory() as tmp:
    candidates = Path(tmp) / "services.json"
    candidates.write_text(json.dumps(services), encoding="utf-8")
    subprocess.run([
        sys.executable, "-m", "nurse_stat_neural.frozen",
        "--snapshot", str(obs), "--case-id", obs.parent.name,
        "--scope", "service", "--candidates", str(candidates),
    ], check=True)
```

Drain3 uses its defaults if it reports that `drain3.ini` is missing. The JSON output includes the initial order (`empty`), each branch on its own (`attribution`, `propagation`), and the combined ranking (`both`). This example exercises the local scoring path. Exact replay of the registered evaluation also requires the original candidate inventories and qualified reference inputs described in the [replay guide](docs/frozen-localization.md).

## Frozen localization workflow

NURSE ranks candidates using shifts and residuals in healthy and incident telemetry. The evidence attribution branch checks whether an observation at one service supports a named dependency, while preserving the original observer. The causal Bayesian network compares competing propagation explanations using parameters qualified on controlled development windows. Qualified rules and model choices are frozen before ranking. Incident-time ranking is deterministic and makes zero LLM requests.

The [cold-start workflow](docs/cold-start-controls.md) plans matched controls from healthy observations, screens the returned evidence, and exports independently qualified configurations for new deployments.

## Blind fault removal on SREGym

The **2026-12-15 blind fault-removal freeze** adds a separate repair stage after deterministic localization. The repair model receives candidate ranks, sanitized differences between healthy and live configuration, and checks for business recovery. The evaluator keeps fault activation and ground truth outside the repair model's input.

Eight of ten live cases passed diagnosis, fault removal, and business recovery. The evaluator restored the other two after the repair model failed to return a usable response. See the [experiment guide](experiments/sregym/blind_removal/README.md) and [aggregate results](benchmarks/sregym-blind-removal-20261215.json).

Live fault removal requires a separately provisioned SREGym environment, the external evaluation harness, and provider credentials. See the [runtime requirements](experiments/sregym/blind_removal/README.md#validating-the-artifact).

## Frozen evaluation

Top-k entries are hit counts over the same 120 registered cases per benchmark. OpenAI and DeepSeek identify the model used during offline profile selection. The AIOpsLab results use different qualified reference options. On SREGym the newly qualified protocol rules abstained on all 120 cases, and the full rankings in all four arms matched the prior SREGym freeze.

| Benchmark | Frozen configuration | Top-1 | Top-3 | Top-5 | MRR |
| --- | --- | ---: | ---: | ---: | ---: |
| SREGym | Shared reference | 95 | 101 | 106 | 0.83245 |
| AIOpsLab | OpenAI | 70 | 92 | 101 | 0.69574 |
| AIOpsLab | DeepSeek | 72 | 93 | 101 | 0.70796 |

The [aggregate receipt](benchmarks/frozen-20261214.json) includes the initial order, both individual branches and the combined result. The AIOpsLab cohort was used to investigate coverage gaps and then replayed in full. These scores describe replay on that cohort.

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
