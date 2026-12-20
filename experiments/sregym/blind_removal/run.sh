#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
s=/data/sregym-six-vm-20261203
b="$s/baseline-reproduction"
old="$b/nurse-snapshot-opt-fMNxXD/recovery-release-02"
qualified="$b/nurse-removal-qualification-MxKnn0"
support="$b/nurse-cold-compat-EuiL6b"
prior="$HOME/.cache/nurse-fault-removal-agent-20261214-04"
health="$old/formal-01/removal-formal-b02-0075-nurse-3/multimodal-input"
sha256sum --status -c release-sha256.txt
export PATH="$s/bin:/usr/local/bin:/usr/bin:/bin" KUBECONFIG="$s/kubeconfig"
export PYTHONPATH="$PWD:$prior/nurse:$old/code:$qualified/code:$support/code:$b/supplement-120-viTd84Gv:$s/src:$s/stratus-runtime:$s/src/.venv/lib/python3.12/site-packages"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LITELLM_LOCAL_MODEL_COST_MAP=True
unset OPENAI_API_KEY DEEPSEEK_API_KEY
exec "$b/.venv/bin/python" -Bu evaluate_live.py --lock "$b/batch-01/capture.lock" \
  --healthy-reference "$health" --output "$PWD/results" --run-label r01 \
  --previous-ledger "$prior/results/full-openai/agent-usage.jsonl" "$@"
