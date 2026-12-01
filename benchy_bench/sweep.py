"""Run the lineup one model at a time, in order, until credit runs out.

Usage:
    python -m benchy_bench.sweep --edition 2026-11-30
    python -m benchy_bench.sweep --preflight
    python -m benchy_bench.sweep --smoke

Each model's run lands in runs/<edition>/<slug>/ with the Inspect log,
the files it delivered, its score and a render. A finished model is
skipped on a rerun, so a stopped sweep can simply be started again.
"""

import argparse
import asyncio
import json
import os
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from inspect_ai import eval as inspect_eval
from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.tool import tool

from benchy_bench.credit import credit_left, key_status
from benchy_bench.lineup import LINEUP, SMOKE, Entry
from benchy_bench.task import MAX_TURNS, MINUTES, SPEND_CAP_USD, benchy

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / 'runs'
MIN_CREDIT_TO_START = 0.50
CREDIT_RESERVE = 0.25
REQUEST_TIMEOUT = 5400
ATTEMPT_TIMEOUT = 2700
# The sandbox plug-in needs the 1.5 Modal client, which predates the
# newest image builder; a Dockerfile image builds the same on either.
MODAL_IMAGE_BUILDER = '2025.06'
CREDIT_WORDS = ('402', 'insufficient credits', 'requires more credits',
                'key limit exceeded')


def main() -> None:
    args = parse_args()
    load_dotenv(ROOT / '.env')
    os.environ.setdefault('MODAL_IMAGE_BUILDER_VERSION', MODAL_IMAGE_BUILDER)
    if not os.environ.get('OPENROUTER_API_KEY'):
        raise SystemExit("OPENROUTER_API_KEY is not set (expected in .env)")

    entries = select_entries(args)
    if args.preflight:
        asyncio.run(preflight(entries))
        return

    edition_dir = RUNS_DIR / args.edition
    edition_dir.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        run_dir = edition_dir / entry.slug
        if already_scored(run_dir) and not args.rerun:
            say(f"{entry.label}: already scored, skipping")
            continue
        credit = credit_left()
        if credit < MIN_CREDIT_TO_START:
            say(f"Stopping before {entry.label}: ${credit:.2f} credit left")
            break
        result = run_model(entry, run_dir, credit, args)
        (run_dir / 'result.json').write_text(json.dumps(result, indent=2))
        write_leaderboard(edition_dir)
        say(result_line(result))
        if result['status'] == 'out_of_credit':
            say("Stopping: OpenRouter reports the credit is used up")
            break
    say(f"Sweep finished with ${credit_left():.2f} credit left")


def already_scored(run_dir: Path) -> bool:
    """A run that errored is tried again; only a scored one is kept."""
    result_file = run_dir / 'result.json'
    if not result_file.exists():
        return False
    return json.loads(result_file.read_text()).get('status') == 'scored'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--edition', default=datetime.now().strftime('%Y-%m-%d'))
    parser.add_argument('--sandbox', default='modal', choices=('modal', 'docker'))
    parser.add_argument('--only', help="comma-separated slugs to run")
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--rerun', action='store_true')
    parser.add_argument('--max-turns', type=int, default=MAX_TURNS)
    parser.add_argument('--minutes', type=int, default=MINUTES)
    parser.add_argument('--spend-cap', type=float, default=SPEND_CAP_USD)
    return parser.parse_args()


def select_entries(args: argparse.Namespace) -> list[Entry]:
    if args.smoke:
        return [SMOKE]
    if args.only:
        wanted = args.only.split(',')
        return [entry for entry in LINEUP if entry.slug in wanted]
    return list(LINEUP)


# --- One model -----------------------------------------------------------

def run_model(
    entry: Entry,
    run_dir: Path,
    credit: float,
    args: argparse.Namespace
) -> dict:
    """Run one episode and boil the Inspect log down to a result row."""
    run_dir.mkdir(parents=True, exist_ok=True)
    spend_cap = min(args.spend_cap, credit - CREDIT_RESERVE)
    result = {
        **asdict(entry),
        'status': 'error',
        'index': None,
        'max_turns': args.max_turns,
        'minutes': args.minutes,
        'spend_cap_usd': round(spend_cap, 2),
        'credit_limited': spend_cap < args.spend_cap,
        'sandbox': args.sandbox,
        'started': datetime.now().isoformat(timespec='seconds')
    }
    say(f"{entry.label}: starting ({entry.model} via {entry.provider}, "
        f"effort {entry.effort}, spend cap ${spend_cap:.2f})")
    used_before = key_status()['usage']
    clock = time.time()
    try:
        logs = inspect_eval(
            benchy(
                run_dir=str(run_dir),
                sandbox_type=args.sandbox,
                vision=entry.vision,
                max_turns=args.max_turns,
                minutes=args.minutes,
                spend_cap=spend_cap
            ),
            model=f'openrouter/{entry.model}',
            model_args={
                'provider': {'order': [entry.provider], 'allow_fallbacks': False}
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
    found = {'log': str(log.location), 'eval_status': log.status}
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
    lowered = message.lower()
    return any(word in lowered for word in CREDIT_WORDS)


# --- Preflight -----------------------------------------------------------

async def preflight(entries: list[Entry]) -> None:
    """One tiny tool-calling request per model, to catch a bad pin early."""
    for entry in entries:
        try:
            model = get_model(
                f'openrouter/{entry.model}',
                config=GenerateConfig(
                    reasoning_effort='low',
                    max_tokens=4000,
                    max_retries=1,
                    timeout=180
                ),
                provider={'order': [entry.provider], 'allow_fallbacks': False}
            )
            output = await model.generate(
                "Call the ping tool once, with no other text.",
                tools=[ping()]
            )
            called = bool(output.message.tool_calls)
            cost = output.usage.total_cost if output.usage else None
            say(f"{entry.label:28s} ok  tool call: {called}  "
                f"served as: {output.model}  cost: {cost}")
        except Exception as error:
            say(f"{entry.label:28s} FAILED  {type(error).__name__}: "
                f"{str(error)[:300]}")


@tool
def ping():
    async def execute() -> str:
        """Check that tool calling works."""
        return "pong"

    return execute


# --- Reporting -----------------------------------------------------------

def write_leaderboard(edition_dir: Path) -> None:
    rows = [
        json.loads(path.read_text())
        for path in sorted(edition_dir.glob('*/result.json'))
    ]
    scored = [row for row in rows if row['status'] == 'scored']
    scored.sort(key=lambda row: -row['index'])
    lines = [
        f"# Benchy from memory: edition {edition_dir.name}",
        "",
        "| Model | Index | Geometry | Silhouette | Regions | Turns | "
        "Ended | Cost | Minutes |",
        "|---|---|---|---|---|---|---|---|---|"
    ]
    for row in scored:
        parts = row.get('components') or {}
        mark = ' †' if row.get('turned') else ''
        lines.append(
            f"| {row['label']}{mark} | {row['index']:.1f} | "
            f"{100 * parts.get('geometry', 0):.0f} | "
            f"{100 * parts.get('silhouette', 0):.0f} | "
            f"{100 * parts.get('regions', 0):.0f} | "
            f"{row.get('turns')} | {row.get('ended')} | "
            f"${row['cost_usd']:.2f} | {row['minutes_taken']} |"
        )
    if any(row.get('turned') for row in scored):
        lines += [
            "",
            "† Scored turned from the pose it was submitted in, because "
            "the turned pose scores higher."
        ]
    others = [row for row in rows if row['status'] != 'scored']
    if others:
        lines += ["", "Not scored:"]
        lines += [
            f"- {row['label']}: {row['status']} "
            f"({str(row.get('error'))[:160]})"
            for row in others
        ]
    (edition_dir / 'leaderboard.md').write_text('\n'.join(lines) + '\n')
    (edition_dir / 'results.json').write_text(json.dumps(rows, indent=2))


def result_line(result: dict) -> str:
    if result['status'] != 'scored':
        return (f"{result['label']}: {result['status']} "
                f"(${result['cost_usd']:.2f}) {str(result.get('error'))[:300]}")
    return (f"{result['label']}: index {result['index']:.1f}, "
            f"{result.get('turns')} turns, ended: {result.get('ended')}, "
            f"${result['cost_usd']:.2f}, {result['minutes_taken']} min")


def say(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


if __name__ == '__main__':
    main()
