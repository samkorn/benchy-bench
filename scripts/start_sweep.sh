#!/usr/bin/env bash
# Start a sweep in a detached tmux session, so it outlives any one
# terminal. On macOS, caffeinate keeps the machine from idling to sleep
# while it runs (closing the lid will still sleep it).
#
#   scripts/start_sweep.sh <edition> [more options for `benchy-bench run`]
#   scripts/start_sweep.sh 2026-12 --repeats 3
#
# Watch:  tmux attach -t benchy-bench      (detach again with Ctrl-b d)
# Stop:   tmux kill-session -t benchy-bench
set -euo pipefail

cd "$(dirname "$0")/.."
if [ $# -lt 1 ]; then
    echo "usage: scripts/start_sweep.sh <edition> [options]"
    exit 1
fi
edition="$1"
shift
mkdir -p "runs/$edition"

if tmux has-session -t benchy-bench 2>/dev/null; then
    echo "A benchy-bench tmux session is already running."
    exit 1
fi

keep_awake=""
if command -v caffeinate >/dev/null 2>&1; then
    keep_awake="caffeinate -is"
fi
uv_path="$(command -v uv)"
tmux new-session -d -s benchy-bench \
    "$keep_awake $uv_path run benchy-bench run --edition $edition $* 2>&1 | tee -a runs/$edition/sweep.log"
echo "Sweep started for edition $edition."
echo "Watch it with: tmux attach -t benchy-bench"
