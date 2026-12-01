#!/usr/bin/env bash
# Block until the sweep reports another model's outcome, or stops.
#
#   scripts/wait_for_result.sh <edition>
set -euo pipefail

cd "$(dirname "$0")/.."
log="runs/$1/sweep.log"
outcomes() { grep -cE '^\[[0-9:]+\] .*: (index [0-9]|error |out_of_credit )' "$log" || true; }

before="$(outcomes)"
until [ "$(outcomes)" != "$before" ] || ! tmux has-session -t benchy-bench 2>/dev/null; do
    sleep 30
done
grep '^\[[0-9:]*\]' "$log" | tail -6
tmux has-session -t benchy-bench 2>/dev/null && echo "SWEEP STILL RUNNING" || echo "SWEEP STOPPED"
