# Cold-start controls

Use this optional workflow when a deployment has healthy observations and a registered control adapter. The workflow needs no previous incident labels. It preserves the frozen statistical ranker and the existing fusion rule. Incident scoring uses only a published profile and evidence available at the configured cutoff.

## Plan and export

```bash
python -m nurse_stat_neural.frozen.startup plan --scope checkout-v1 \
  --healthy healthy.json --inventory inventory.json --out plan.json
python -m nurse_stat_neural.frozen.startup requests --plan plan.json --out requests.json
```

The healthy input has `checks` (objects with an `id`) and `windows` (objects with `id`, a half-open Unix-second `window`, `split`, `golden`, `complete`, and `states`). Use disjoint `development` and `confirmation` windows and the deployment's external golden-health assertion. Per-check states are `active`, `inactive`, or `unknown`. An omitted check state is unknown. The report records false activation as a descriptive rate for each split. The `qualified` flag evaluates the number and fraction of measured windows. An inadequate healthy baseline leaves the control plan empty.

The inventory contains observed contexts and deployment capabilities. For example, an adapter may normalize two observed calls and their typed response signals as follows.

```json
{
  "contexts": [
    {
      "id": "checkout",
      "calls_per_second": 3.0,
      "statistics": ["dependent_timeout"],
      "bindings": [
        {"observer": "api", "signal": "db_connect_failed", "sources": ["db"]},
        {"observer": "api", "signal": "queue_publish_failed", "sources": ["queue"]}
      ]
    }
  ],
  "mechanisms": [
    {
      "id": "dependency_availability",
      "branches": ["attribution", "propagation"],
      "actions": {"db": "registered-db-action", "queue": "registered-queue-action"},
      "sham": "registered-sham"
    }
  ]
}
```

NURSE can also build contexts directly by joining a `--trace-manifest` (or normalized `calls` in the inventory) with a `signals` list. A signal entry supplies `observer`, `signal`, and `direction` (`dependency` for outbound requests or `caller` for inbound requests). An optional `operation` matches the protocol and operation portion of the observed call path. NURSE groups compatible signals by observer and optional `family`, derives candidate peers from completed calls, and reports signals without observed paths. Use explicitly normalized `contexts` for interactions with a host or other sources outside the service call inventory. Signal and observer IDs must carry the identity of the interaction across preparation and ranking. Include frequency and related diagnostic check IDs when measured. Low call rates and high false-activation rates remain visible. They do not remove a context from full coverage.

An optional `--guidance` array of `{context, mechanism, note}` entries gives programmer-supplied cases first priority. The planner covers every applicable context and registered mechanism that fits the optional cap. Within a context it runs each authorized assignment and shares one sham, avoiding pairwise enumeration. Both complete control blocks are reserved before a context is included. The plan records unavailable sources, unmeasured statistics, contexts that lack controls, and contexts deferred by the cap.

Action IDs are opaque. An external deployment adapter is responsible for discovery, telemetry normalization, approved action execution, verifying the affected entity, and restoration. This module emits a sealed plan and structured requests. Model text has no execution authority.

## Screen, qualify and publish

The adapter returns a JSON object with the batch `scope`, `plan_sha256`, `closed: true`, and a `controls` array once the batch has reached a terminal state. Each control echoes `scope`, `plan_sha256`, `template`, `block`, `action`, and `target`. It adds a unique `reference`, independent `action_reference`, verified `target_identity` for treatment arms, `executed`, `restored`, `started_at`, `restored_at`, the computed statistical `initial` candidate order, and `golden_before` and `golden_after` health. Keep failed or skipped actions in the batch. An executed or unknown action with unconfirmed restoration prevents promotion from that batch.

Each successful arm contains disjoint `normal`, `active`, and `recovery` frames. A frame has `window`, `covered` (signal to scoped observers) and `observations`. Each normalized observation has `reference`, `observer`, `signal`, `subjects`, `observed_at`, `available_at` and Boolean `positive`. Use globally distinct references and independent serial control windows. Provide confirmed coverage for log absence and an explicit Boolean reading for each CBN signal window. An observed fault at the treatment target must follow the action. Provide action and observation references that the adapter can resolve to the original evidence.

```bash
python -m nurse_stat_neural.frozen.startup qualify --plan plan.json \
  --receipts receipts.json --out qualification.json
python -m nurse_stat_neural.frozen.startup publish \
  --qualification qualification.json --out profile.json
```

The qualification contains a review grouped by mechanism and gap. It records differential or missing control evidence, evidence observed at another component, ranking misses and regressions, incorrect support and cross-branch conflicts. The attribution profile requires repeated uniquely bound evidence, matched alternative and sham controls, and abstention on masked identities. CBN probabilities come from matched development interventions and shams. The branch gives support to a uniquely highest-likelihood cause. A tie yields insufficient evidence, and a uniquely highest-likelihood sham refutes the cause. Confirmation evaluates actual effect, alternative explanations and recovery on a separate block before any profile is published. Contexts whose causal model exceeds eight variables are reported as unqualified for propagation. Unsupported or incomplete controls remain in the review and do not yield executable rules.

On Linux the plan and qualification commands can optionally use `--credential-json` with the existing OpenAI integration. Planning requests a bounded set of grouped hypotheses before control outcomes. Qualification can request notes on grouped, rule-screened findings. The model cannot authorize actions, change thresholds, or accept a profile. These calls are disabled by default.

```bash
python -m nurse_stat_neural.frozen --snapshot SNAPSHOT --case-id CASE \
  --scope service --candidates CANDIDATES --startup-profile profile.json \
  --observations decision-window.json
```

The decision artifact has the same deployment `scope` as the profile, a `case_id`, disjoint `reference` and `incident` windows, normalized `observations`, and `normal_covered`. It is distinct from the classifier's `service` or `node` scope. A statistical-only profile, missing case observations or insufficient branch evidence keeps the statistical order. When the qualified branches disagree, the order stays unchanged and the explanation includes both evidence sets.

## Planning and qualification policy

Both planning and qualification accept a JSON `--policy` with the overrides applicable to that stage.

| Stage | Parameter | Default | Role |
| --- | --- | ---: | --- |
| Plan | `min_healthy_windows` | 18 per split | Minimum measured windows for healthy statistics |
| Plan | `min_healthy_coverage` | 0.95 | Minimum fraction of windows with usable readings |
| Plan | `max_arms` | unset | Optional cap on reserved control arms, after guidance priority |
| Qualify | `min_events` | 2 | Minimum independent occurrences for an attribution decision |
| Qualify | `min_observers` | 1 | Minimum distinct covered emitters for an attribution decision |

The new configuration is opt-in. The reference profiles and their existing replay entry points retain their published behavior.
