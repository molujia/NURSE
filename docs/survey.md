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
