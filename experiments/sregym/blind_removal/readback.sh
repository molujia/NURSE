#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
unit=nurse-blind-removal-10-20261214.service
while [[ ! -s results/terminal.json ]]; do
  systemctl is-active --quiet "$unit" || exit 1
  sleep 60
done
temp="$(mktemp "$PWD/results/independent-readback.XXXXXX")"
trap 'rm -f -- "$temp"' EXIT
/usr/bin/python3 -B collect_report.py > "$temp"
mv -- "$temp" results/verified-summary.json
sha256sum results/verified-summary.json > results/verified-summary.sha256
