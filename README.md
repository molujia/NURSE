# NURSE

NURSE uses metrics, logs, and distributed traces to rank potential root causes of microservice incidents. It identifies suspect services and hosts and shows the evidence behind each diagnosis.

[Datasets](#datasets) · [Quick start](#quick-start) · [Survey questionnaire and findings](#appendix-a-a-survey-on-barriers-to-adopting-academic-aiops-tools)

## Datasets

The evaluation uses three 120-case cohorts. The [NURSE release on Zenodo](https://zenodo.org/records/25448409) contains the SREGym and AIOpsLab snapshots. Train Ticket (TT) is distributed separately by [RCAEval](https://github.com/phamquiluan/RCAEval).

| Benchmark and source | Cases | Composition | Dataset page |
| --- | ---: | --- | --- |
| [SREGym](https://github.com/SREGym/SREGym) | 120 | 96 service roots, 24 host roots · 15 s metric interval | [SREGym snapshots (NURSE release)](https://zenodo.org/records/25448409) |
| [AIOpsLab](https://github.com/microsoft/AIOpsLab) | 120 | 96 service roots, 24 host roots · 5 s metric interval | [AIOpsLab snapshots (NURSE release)](https://zenodo.org/records/25448409) |
| [Train Ticket (RCAEval)](https://github.com/phamquiluan/RCAEval) | 120 | 90 RE2-TT cases and 30 RE3-TT cases | [Train Ticket datasets (RCAEval release)](https://zenodo.org/records/14590730) |

### SREGym and AIOpsLab

Each case pairs baseline and incident windows with metrics, logs, distributed traces, and pod inventories. Each archive includes a README, a case index, and SHA-256 checksums.

1. Extract either ZIP and run `python verify.py` from the extracted dataset directory with Python 3.9 or later.
2. Use `snapshot-index.jsonl` to find each case. For blind localization, pass only its `observations/` directory to the method. Reserve `truth.json` and the target scope for evaluation.
3. Follow the [snapshot replay guide](docs/frozen-localization.md) for service and host candidate inventories, reference inputs, and ranking output.

**SREGym and AIOpsLab snapshots, version 1.0** · [DOI 10.5281/zenodo.25448409](https://doi.org/10.5281/zenodo.25448409) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

The release uses opaque case IDs, remapped infrastructure addresses, and masked or pseudonymized fields. Methods that depend on exact log text may produce different results on the released snapshots.

### Train Ticket (TT)

Select **RE2-TT** and **RE3-TT** from the [RCAEval release](https://zenodo.org/records/14590730). Both include metrics, logs, and traces. See the [RCAEval repository](https://github.com/phamquiluan/RCAEval) for the dataset layout and terms. The TT evaluation used ordered traces for propagation analysis. Replaying TT requires a separate adapter for the NURSE observation format. This repository does not include that adapter.

## Quick start

Use Python 3.12 in a fresh virtual environment. These commands test localization and the repair policy offline without an API key or a live cluster.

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

The JSON output includes the initial ranking (`empty`), each branch on its own (`attribution`, `propagation`), and the combined ranking (`both`). To reproduce the reference evaluation, use the candidate inventories and reference inputs described in the [replay guide](docs/frozen-localization.md).

## How localization works

NURSE compares healthy and incident telemetry to rank candidates by sustained deviations and residuals. Two checks can refine the ranking.

- **Evidence attribution** checks whether an observation recorded by one service supports a diagnosis of a specific dependency. It preserves the identity of the service that recorded the observation.
- **Propagation analysis** uses a causal Bayesian network to compare how well competing causes explain the observed anomalies.

NURSE freezes the rules and model parameters before incidents occur. Ranking is deterministic and requires no LLM calls.

The [cold-start workflow](docs/cold-start-controls.md) plans matched controls from healthy observations, screens the returned evidence, and exports independently qualified configurations for new deployments.

## Blind fault removal on SREGym

After localization, a separate repair agent receives the candidate ranking, sanitized configuration differences, and business recovery checks. The evaluator withholds the fault injection details and ground truth.

Eight of ten live cases passed diagnosis, fault removal, and business recovery. The evaluator restored the other two after the repair model failed to return a usable response. See the [experiment guide](experiments/sregym/blind_removal/README.md) and [aggregate results](benchmarks/sregym-blind-removal-20261215.json).

Live fault removal requires a separately provisioned SREGym environment, the external evaluation harness, and provider credentials. See the [runtime requirements](experiments/sregym/blind_removal/README.md#validating-the-artifact).

## Localization results

The table reports snapshot replay results for the [evaluated version of NURSE](https://github.com/molujia/NURSE/tree/0992741b6cc2d8ecd3ae12b1a9bfe96de71a603a). Top-k values count hits out of 120 cases per benchmark. MRR is the mean reciprocal rank of the true root cause. OpenAI and DeepSeek identify the models used to select configurations offline. The AIOpsLab results are in-sample.

| Benchmark | Configuration | Top-1 | Top-3 | Top-5 | MRR |
| --- | --- | ---: | ---: | ---: | ---: |
| SREGym | Shared reference | 95 | 101 | 106 | 0.83245 |
| AIOpsLab | OpenAI | 70 | 92 | 101 | 0.69574 |
| AIOpsLab | DeepSeek | 72 | 93 | 101 | 0.70796 |

[Detailed results](benchmarks/frozen-20261214.json) include the initial ranking, each branch evaluated separately, and the combined ranking.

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
