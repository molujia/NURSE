# NURSE

NURSE uses metrics, logs, and distributed traces to rank potential root causes of microservice incidents. It identifies suspect services and hosts and shows the evidence behind each diagnosis.

[Quick start](#quick-start) · [How localization works](#how-localization-works) · [Datasets](#datasets) · [Survey questionnaire](#appendix-a-survey-questionnaire)

## Quick start

Use Python 3.12 in a fresh virtual environment. You can rank a snapshot locally without an API key or a live cluster.

```bash
git clone https://github.com/molujia/NURSE.git
cd NURSE
python -m pip install numpy==2.3.5 scipy==1.16.3 drain3==0.9.11
python -m nurse_stat_neural.frozen --help
```

### Rank services or hosts

Provide the snapshot's `observations/` directory and a JSON file listing the candidates. For example, `["frontend", "cart", "checkout"]` lists three services. Use the exact names from your deployment.

```bash
python -m nurse_stat_neural.frozen \
  --snapshot /path/to/case/observations \
  --case-id CASE_ID \
  --scope service \
  --candidates /path/to/services.json
```

For host localization, use `--scope node` and supply a JSON array of unique host names. The JSON output contains the combined ranking under `rankings.both`, along with the branch decisions and their evidence references.

## How localization works

NURSE compares healthy and incident telemetry to rank candidates by sustained deviations and residuals. Two checks can refine the ranking.

- **Evidence attribution** distinguishes the service that recorded an observation from the dependency it implicates.
- **Propagation analysis** uses a causal Bayesian network to compare how well competing causes explain the observed anomalies.

With a fixed configuration, ranking is deterministic and requires no LLM calls. When the two checks point to different candidates, NURSE reports the disagreement and explains how it resolved the ranking.

## Datasets

| Project repository | Dataset page |
| --- | --- |
| [SREGym](https://github.com/SREGym/SREGym) | [SREGym snapshots (NURSE release)](https://zenodo.org/records/25448409) |
| [AIOpsLab](https://github.com/microsoft/AIOpsLab) | [AIOpsLab snapshots (NURSE release)](https://zenodo.org/records/25448409) |
| [Train Ticket (RCAEval)](https://github.com/phamquiluan/RCAEval) | [Train Ticket datasets (RCAEval release)](https://zenodo.org/records/14590730) |

The SREGym and AIOpsLab archives include metrics, logs, distributed traces, and pod inventories. After extracting an archive, run `python verify.py` in its root directory to check file integrity. Use `snapshot-index.jsonl` to locate each snapshot's `observations/` directory.

**SREGym and AIOpsLab snapshots** · [DOI 10.5281/zenodo.25448409](https://doi.org/10.5281/zenodo.25448409) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

RCAEval distributes Train Ticket separately. Using RE2-TT or RE3-TT with the CLI requires an adapter to the NURSE observation format. This repository does not include that adapter.

## Appendix A. Survey questionnaire

[A survey on barriers to adopting academic AIOps tools](docs/survey.md)
