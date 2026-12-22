# NURSE snapshot localization, 2026-12-14

This interim freeze preserves the evaluated statistical initial order, the existing qualified evidence, and the two added protocol rules. The ranking path runs without network access or credentials. The source profile hash, CBN tables, qualification references and the two frozen model selections are in [profile.json](../nurse_stat_neural/frozen/profile.json).

## Run one case

Use Python 3.12. The evidence-only path with a precomputed initial order uses the standard library. Computing the initial order uses NumPy, SciPy and Drain3. These versions were checked with the standalone checkout.

```bash
python -m pip install numpy==2.3.5 scipy==1.16.3 drain3==0.9.11
python -B -m nurse_stat_neural.frozen \
  --snapshot /path/to/case/observations --case-id CASE_ID \
  --scope service --candidates /path/to/candidates.json
```

The candidate file is a JSON array of unique eligible names. For host localization, use `--scope node` and the eligible host inventory.

The frozen scorer computes every initial ranking through [`initial.calibrated_initial`](../nurse_stat_neural/frozen/initial.py). For services it combines the statistical ranking with multimodal residuals. For hosts it scores node telemetry. The evidence branches use the same initial ranking for all four comparisons.

For evidence-only replay, pass `--initial-order /path/to/initial.json` to reuse the saved order from `rankings.empty`. This skips scoring and checks that the supplied list contains each eligible candidate exactly once.

For protocol evidence, the observation directory supplies the following files for both the `normal` and `incident` prefixes.

| File | Contents |
| --- | --- |
| `{phase}-http.json` | Window start and end in Unix seconds |
| `{phase}-jaeger.json` | Jaeger trace JSON or normalized OTLP resource span blocks |
| `{phase}-pods.json` | Pod name to service, Pod UID and namespace |
| `{phase}-logs.jsonl` | Log records with service, UID, timestamp and message |

The parser keeps spans that complete in the selected window, deduplicates them by trace and span ID, and checks consistent Pod identity. Attribution requires repeated protocol-specific storage rejection and a unique covered callee. The CBN compares caller transport changes with terminal errors at the peer and selects a cause when it has a strictly higher likelihood than every other explanation, including the sham. Missing windows or tied explanations cause the CBN branch to abstain.

## Reference evidence and evaluation

The [automatic preparation guide](autonomous-topic-selection.md) describes the measured topic plan, default qualification reuse, and the preparation parameters. The snapshot CLI accepts its preparation receipt through `--preparation`.

The CLI returns `empty`, `attribution`, `propagation` and `both` rankings, alongside each branch decision and its evidence references. A previously qualified decision takes precedence within its branch. Use `--prior` to pass the saved `attribution` and `propagation` decisions for that case with the same initial order. Each decision has a `verdict`, `candidate`, `reason` and list of `references`.

If the branches support different candidates, the final JSON includes an `explanation` with status `conflicting_branch_support`. It records each branch's candidate, reason and evidence references, plus the resolution used for the combined ranking. The normal resolution retains the statistical order. When saved SREGym reference precedence determines the final order, the explanation records that resolution. A saved reference abstention for competing candidates is also surfaced when present, with the detail supplied by the saved decision.

For AIOpsLab, the [reference adapter](../nurse_stat_neural/frozen/aiopslab_reference.py) consumes controlled development receipts and route-scoped observations. It uses the frozen model choices and parameters in `profile.json` to rebuild the earlier qualified decisions. For SREGym, the [reference configuration](../nurse_stat_neural/frozen/sregym-reference.json) preserves the qualified rules and prior model. When the SREGym reference replay supplies integrated ablation decisions, pass them via `--legacy-arms` to apply their original precedence. Each arm supplies a saved ranking, its contributions and its abstention status.

The interim checkout runs the scorer and the synthetic unit suite. Exact cohort replay also requires the original observation windows, registered candidate inventories, reference inputs and scoring labels. Score the saved rankings separately against labels. The [aggregate receipt](../benchmarks/frozen-20261214.json) provides the accepted replay results for validation when those inputs become available.
