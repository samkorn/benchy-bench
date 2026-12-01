#!/usr/bin/env bash
# Start the sweep in a detached tmux session, so it outlives any one
# terminal or chat. caffeinate keeps the Mac from idling to sleep while
# it runs (closing the lid will still sleep it).
#
#   scripts/start_sweep.sh [edition] [extra sweep arguments]
#
# Watch:  tmux attach -t benchy-bench      (detach again with Ctrl-b d)
# Stop:   tmux kill-session -t benchy-bench
set -euo pipefail

cd "$(dirname "$0")/.."
edition="${1:-$(date +%Y-%m-%d)}"
shift || true
mkdir -p "runs/$edition"

if tmux has-session -t benchy-bench 2>/dev/null; then
    echo "A benchy-bench tmux session is already running."
    exit 1
fi

uv_path="$(command -v uv)"
tmux new-session -d -s benchy-bench \
    "caffeinate -is $uv_path run python -m benchy_bench.sweep --edition $edition $* 2>&1 | tee -a runs/$edition/sweep.log"
echo "Sweep started for edition $edition."
echo "Watch it with: tmux attach -t benchy-bench"
