"""Run the lineup through the task, one run at a time.

A run is one model's attempt at the task (the code calls it an episode).
`--repeats N` gives every model N runs. They happen in passes: every
model once, then every model a second time, and so on, so a sweep that
stops early (credit runs out, or you stop it) still leaves whole passes
behind.

Each run lands in `runs/<edition>/<model slug>/run-NN/` with its Inspect
log, the files the model delivered, its score and a render. The
edition's leaderboard is rewritten in `results/<edition>/` after every
run. A scored run is skipped when the same command is given again, so a
stopped sweep is resumed by repeating the command.

Usage:
    benchy-bench run --edition 2026-12 --repeats 3
    benchy-bench run --only gpt-6.2-sol,grok-4.7
    benchy-bench run --lineup my-lineup.toml
    benchy-bench run --smoke
"""

import argparse
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from inspect_ai import eval as inspect_eval

from benchy_bench.config import (
    DEFAULT_LINEUP_PATH,
    ROOT,
    SANDBOX_TYPES,
    edition_dir,
    prepare_environment,
    relative_to_root,
    require_api_key,
)
from benchy_bench.credit import credit_left, key_status
from benchy_bench.lineup import SMOKE, Entry, load_lineup, select
from benchy_bench.report import run_dir_for, write_report
from benchy_bench.task import (
    MAX_TURNS,
    MINUTES,
    SPEND_CAP_USD,
    TASK_VERSION,
    benchy,
)

SMOKE_EDITION = 'smoke'
MIN_CREDIT_TO_START = 0.50
CREDIT_RESERVE = 0.25
REQUEST_TIMEOUT = 5400
ATTEMPT_TIMEOUT = 2700
CREDIT_WORDS = ('402', 'insufficient credits', 'requires more credits',
                'key limit exceeded')


@dataclass(frozen=True)
class Episode:
    """One model's attempt at the task.

    Attributes:
        entry: The model and how it is reached.
        repeat: Which of the model's runs this is, counting from 1.
        run_dir: Folder that receives everything the episode produces.
    """

    entry: Entry
    repeat: int
    run_dir: Path


def main(argv: list[str] | None = None) -> None:
    """Run models through the task and score what they build."""
    args = parse_args(argv)
    if args.smoke:
        entries = [SMOKE]
    else:
        entries = select(load_lineup(args.lineup), args.only)
    prepare_environment()
    require_api_key()
    folder = edition_dir(args.edition or default_edition(args.smoke))
    folder.mkdir(parents=True, exist_ok=True)

    for episode in plan_episodes(entries, args.repeats, folder):
        name = episode_name(episode, args.repeats)
        if already_scored(episode.run_dir) and not args.rerun:
            say(f"{name}: already scored, skipping")
            continue
        credit = credit_left()
        if credit < MIN_CREDIT_TO_START:
            say(f"Stopping before {name}: ${credit:.2f} credit left")
            break
        result = run_episode(episode, credit, args)
        result_file = episode.run_dir / 'result.json'
        result_file.write_text(json.dumps(result, indent=2))
        write_report(folder)
        say(result_line(name, result))
        if result['status'] == 'out_of_credit':
            say("Stopping: OpenRouter reports the credit is used up")
            break
    say(f"Sweep finished with ${credit_left():.2f} credit left")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line for `benchy-bench run`."""
    parser = argparse.ArgumentParser(
        prog='benchy-bench run',
        description=main.__doc__
    )
    parser.add_argument(
        '--edition',
        help="name of the folder under runs/ (default: today's date)"
    )
    parser.add_argument(
        '--repeats',
        type=positive_int,
        default=1,
        help="runs per model (default: 1)"
    )
    parser.add_argument(
        '--lineup',
        type=Path,
        default=DEFAULT_LINEUP_PATH,
        help="lineup file to read (default: lineup.toml)"
    )
    parser.add_argument(
        '--only',
        help="comma-separated slugs: run just these models"
    )
    parser.add_argument(
        '--sandbox',
        default='modal',
        choices=SANDBOX_TYPES,
        help="where the sandbox runs (default: modal)"
    )
    parser.add_argument(
        '--rerun',
        action='store_true',
        help="run again even where a score already exists"
    )
    parser.add_argument(
        '--smoke',
        action='store_true',
        help="run one cheap model at low effort, to test the set-up"
    )
    parser.add_argument(
        '--max-turns',
        type=positive_int,
        default=MAX_TURNS,
        help=f"turn budget per run (default: {MAX_TURNS})"
    )
    parser.add_argument(
        '--minutes',
        type=positive_int,
        default=MINUTES,
        help=f"minutes allowed per run (default: {MINUTES})"
    )
    spend_help = (
        "inference budget per run, in dollars "
        f"(default: {SPEND_CAP_USD:.0f})"
    )
    parser.add_argument(
        '--spend-cap',
        type=float,
        default=SPEND_CAP_USD,
        help=spend_help
    )
    return parser.parse_args(argv)


def positive_int(text: str) -> int:
    """Parse a whole number of at least 1 from the command line."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def default_edition(smoke: bool) -> str:
    """Today's date, or a fixed scratch name for smoke tests."""
    return SMOKE_EDITION if smoke else datetime.now().strftime('%Y-%m-%d')


# --- Planning ------------------------------------------------------------

def plan_episodes(
    entries: list[Entry],
    repeats: int,
    folder: Path
) -> list[Episode]:
    """Every episode of a sweep, in the order they run.

    Passes come first, models second: all of pass 1, then all of pass 2.
    """
    return [
        Episode(entry, repeat, run_dir_for(folder, entry.slug, repeat))
        for repeat in range(1, repeats + 1)
        for entry in entries
    ]


def already_scored(run_dir: Path) -> bool:
    """Whether an episode has a score. An errored one is tried again."""
    result_file = run_dir / 'result.json'
    if not result_file.exists():
        return False
    return json.loads(result_file.read_text()).get('status') == 'scored'


def episode_name(episode: Episode, repeats: int) -> str:
    """How an episode is named in the console output."""
    if repeats == 1 and episode.repeat == 1:
        return episode.entry.label
    return f"{episode.entry.label} (run {episode.repeat} of {repeats})"


# --- One episode ---------------------------------------------------------

def run_episode(
    episode: Episode,
    credit: float,
    args: argparse.Namespace
) -> dict:
    """Run one episode and boil the Inspect log down to a result row."""
    entry, run_dir = episode.entry, episode.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    spend_cap = min(args.spend_cap, credit - CREDIT_RESERVE)
    result = {
        **asdict(entry),
        'repeat': episode.repeat,
        'status': 'error',
        'index': None,
        'task_version': TASK_VERSION,
        'harness_commit': harness_commit(),
        'max_turns': args.max_turns,
        'minutes': args.minutes,
        'spend_cap_usd': round(spend_cap, 2),
        'credit_limited': spend_cap < args.spend_cap,
        'sandbox': args.sandbox,
        'started': datetime.now().isoformat(timespec='seconds')
    }
    starting = (
        f"{episode_name(episode, args.repeats)}: starting "
        f"({entry.model} via {entry.provider}, effort {entry.effort}, "
        f"spend cap ${spend_cap:.2f})"
    )
    say(starting)
    used_before = key_status()['usage']
    clock = time.time()
    try:
        logs = inspect_eval(
            benchy(
                run_dir=relative_to_root(run_dir),
                sandbox_type=args.sandbox,
                vision=entry.vision,
                max_turns=args.max_turns,
                minutes=args.minutes,
                spend_cap=spend_cap
            ),
            model=f'openrouter/{entry.model}',
            model_args={
                'provider': {
                    'order': [entry.provider],
                    'allow_fallbacks': False
                }
            },
            reasoning_effort=entry.effort,
            max_tokens=entry.max_output,
            max_retries=6,
            timeout=REQUEST_TIMEOUT,
            attempt_timeout=ATTEMPT_TIMEOUT,
            log_dir=str(run_dir / 'logs'),
            display='plain',
            fail_on_error=False
        )
        result.update(read_log(logs[0]))
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {error}'
    result['minutes_taken'] = round((time.time() - clock) / 60, 1)
    result['cost_usd'] = round(
        max(settled_usage() - used_before, result.get('spend_seen_usd') or 0),
        4
    )
    if result.get('error') and is_credit_error(result['error']):
        result['status'] = 'out_of_credit'
    return result


def read_log(log) -> dict:
    """Pull the score, usage and stop reason out of an Inspect log."""
    found = {
        'log': relative_to_root(log.location),
        'eval_status': log.status
    }
    if log.error:
        found['error'] = log.error.message
    if not log.samples:
        return found
    sample = log.samples[0]
    if sample.error:
        found['error'] = sample.error.message
    if sample.limit:
        found['limit_hit'] = sample.limit.type
    found['turns'] = sample.store.get('turns')
    found['ended'] = sample.store.get('ended') or found.get('limit_hit')
    found['spend_seen_usd'] = sample.store.get('spent_usd')
    usage = list((sample.model_usage or {}).values())
    found['tokens'] = {
        'input': sum(u.input_tokens for u in usage),
        'output': sum(u.output_tokens for u in usage),
        'reasoning': sum(u.reasoning_tokens or 0 for u in usage),
        'cache_read': sum(u.input_tokens_cache_read or 0 for u in usage),
        'cache_write': sum(u.input_tokens_cache_write or 0 for u in usage)
    }
    score = (sample.scores or {}).get('benchy_index')
    if score is not None and not found.get('error'):
        found['status'] = 'scored'
        found['index'] = score.value
        found['explanation'] = score.explanation
        found.update(score.metadata or {})
    return found


def settled_usage(wait_seconds: int = 60) -> float:
    """The key's usage once it stops moving; OpenRouter posts it late."""
    last = key_status()['usage']
    for _ in range(wait_seconds // 10):
        time.sleep(10)
        now = key_status()['usage']
        if now == last:
            break
        last = now
    return last


def is_credit_error(message: str) -> bool:
    """Whether an error message means the OpenRouter credit ran out."""
    lowered = message.lower()
    return any(word in lowered for word in CREDIT_WORDS)


def harness_commit() -> str | None:
    """The git commit of this checkout, if it is one."""
    try:
        found = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return found.stdout.strip() or None


# --- Console -------------------------------------------------------------

def result_line(name: str, result: dict) -> str:
    """One line saying how an episode ended."""
    if result['status'] != 'scored':
        return (
            f"{name}: {result['status']} (${result['cost_usd']:.2f}) "
            f"{str(result.get('error'))[:300]}"
        )
    return (
        f"{name}: index {result['index']:.1f}, "
        f"{result.get('turns')} turns, ended: {result.get('ended')}, "
        f"${result['cost_usd']:.2f}, {result['minutes_taken']} min"
    )


def say(message: str) -> None:
    """Print a timestamped line straight away."""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


if __name__ == '__main__':
    main()
