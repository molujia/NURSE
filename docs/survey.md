# Appendix A. A Survey on Barriers to Adopting Academic AIOps Tools

**Background**

This survey investigates factors affecting the adoption of AIOps tools proposed in academic research. These tools include AI-assisted anomaly detection, root cause analysis, incident diagnosis, and remediation tools.

Please answer based on your professional experience over the past 12 months.

## Q1. Experience with Academic AIOps Tools

Which of the following best describes your experience?

- I was not aware of such tools.
- I was aware of such tools but had never tried them.
- I had evaluated or tested such tools outside production.
- I had used such tools occasionally in production.
- I had used such tools regularly in production.

## Q2. Barriers to Adoption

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

## Q3. Other Barriers (Optional)

Are there any other factors that have limited your adoption or use of academic AIOps tools?

Please specify \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## Detailed Survey Results

We surveyed 30 practitioners about 17 barriers to adopting academic AIOps tools. We classified a barrier as a *main concern* for a respondent if its rating exceeded that respondent's mean rating across all 17 items. Multiple barriers could qualify for each respondent.

The following table ranks the barriers by the number of respondents who identified each as a main concern. Percentages indicate how widely each concern was shared among the 30 respondents. The final five columns report the distribution of ratings on a five-point Likert scale, ranging from 1 (Not a barrier) to 5 (Very major barrier).

| Rank | ID | Factor | Barrier to Adoption | Main Concern (n) | Percentage | Mean | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | C1 | Verifiability | Difficulty verifying whether tool outputs are trustworthy | 25 | 83.3% | 4.00 | 0 | 1 | 8 | 11 | 10 |
| 2 | C2 | Maintainability | Difficulty debugging or modifying the tool | 20 | 66.7% | 3.80 | 0 | 3 | 10 | 7 | 10 |
| 3 | C0 | Accuracy | Insufficient accuracy of tool outputs | 19 | 63.3% | 3.63 | 2 | 3 | 9 | 6 | 10 |
| 4 | C6 | Actionability | Insufficient guidance for subsequent troubleshooting or remediation | 17 | 56.7% | 3.47 | 1 | 3 | 12 | 9 | 5 |
| 5 | C9 | Integrability | Difficulty integrating the tool into existing operational workflows | 16 | 53.3% | 3.07 | 3 | 6 | 8 | 12 | 1 |
| 5 | C11 | Security and Privacy | Risks to the security and privacy of production systems and data | 16 | 53.3% | 3.30 | 1 | 8 | 8 | 7 | 6 |
| 7 | C5 | Robustness | Unreliable performance under changing environmental conditions | 15 | 50.0% | 3.30 | 1 | 8 | 7 | 9 | 5 |
| 8 | C3 | Usability | High effort required to learn and use the tool | 14 | 46.7% | 3.07 | 3 | 9 | 6 | 7 | 5 |
| 9 | C10 | Safety | Risk of causing or exacerbating production incidents | 13 | 43.3% | 3.13 | 1 | 6 | 13 | 8 | 2 |
| 9 | C12 | Reproducibility | Difficulty reproducing the performance reported in academic studies | 13 | 43.3% | 3.00 | 2 | 10 | 7 | 8 | 3 |
| 9 | C14 | Cost-effectiveness | Insufficient practical benefits relative to adoption costs | 13 | 43.3% | 2.93 | 4 | 5 | 12 | 7 | 2 |
| 12 | C15 | Accountability | Unclear responsibility for adverse outcomes | 12 | 40.0% | 3.07 | 2 | 6 | 13 | 6 | 3 |
| 13 | C4 | Applicability | Mismatch between supported scenarios and practical needs | 11 | 36.7% | 2.97 | 4 | 5 | 11 | 8 | 2 |
| 14 | C13 | Sustainability | Lack of long-term maintenance or technical support | 10 | 33.3% | 2.70 | 4 | 9 | 10 | 6 | 1 |
| 15 | C8 | Operational Cost | High resource or financial costs of running the tool | 9 | 30.0% | 2.83 | 3 | 9 | 10 | 6 | 2 |
| 16 | C7 | Efficiency | Excessive waiting time for results | 8 | 26.7% | 2.67 | 4 | 8 | 13 | 4 | 1 |
| 17 | C16 | Awareness | Lack of awareness of available academic AIOps tools | 7 | 23.3% | 2.43 | 7 | 9 | 9 | 4 | 1 |

## Survey findings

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

## Working definitions

- **Interpretability** means that site reliability engineers (SREs) can fully understand how the mechanism works.
- **Explainability** means that SREs can quickly and easily review the mechanism's output.
