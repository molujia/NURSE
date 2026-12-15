# SREGym blind fault-removal freeze

This directory preserves the adapter source used in the ten-case live SREGym evaluation. The [aggregate results](../../../benchmarks/sregym-blind-removal-20261215.json) identify the source runtime archive and the verified evaluation summary by SHA-256. The adapter manifests cover the exact files used to run and verify the experiment. Package text uses Git line endings.

## Decision and scoring boundaries

1. The evaluator captures the healthy deployment and indexed configuration before activation. It activates the selected fixture and verifies the expected business failure independently.
2. Frozen NURSE ranks candidates from the telemetry window. The repair broker compares captured healthy configuration with current configuration and offers a bounded list of observed differences. Each proposal carries an action ID, candidate rank, component, field name, and evidence category.
3. The model selects a registered action or abstains. The broker applies the selected change and verifies the corresponding configuration field. The Linux request worker uses Landlock and seccomp to constrain file, network, and process access. The worker accepts only the documented proposal fields and generic recovery observations.
4. The independent evaluator scores diagnosis and fault removal against fixture state and checks business recovery over a five-minute healthy interval. Cleanup performed by the evaluator is reported separately from agent success.

The evaluated fixes cover missing environment variables, service port mismatch, readiness misconfiguration, incorrect application behavior configuration, and incorrect memory limits. Both unsuccessful cases received evaluator cleanup and independently recovered. Their repair models exhausted their allowed response attempts. The sample describes these ten cases on the tested SREGym deployment.

## Validating the artifact

From the repository root, run the package tests and the adapter policy tests with Python 3.12.

```sh
python -B -m unittest discover -s tests
python -B -m unittest discover -s experiments/sregym/blind_removal -p 'test*.py'
```

The live `run.sh` and `readback.sh` files preserve the paths and dependencies of the evaluated deployment. Live replay requires an equivalent ARM64 Linux runner with Landlock ABI 4 or later and `libseccomp.so.2`, a dedicated SREGym deployment, the live SREGym harness under `reproduction.arm64.sregym_online`, the provider and budget adapter under `llm_replay_v2`, and the cohort registry and healthy reference observations. Provision a provider credential through the runner's existing secret mechanism before attempting live replay.
