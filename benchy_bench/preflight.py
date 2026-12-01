"""Check that every model in the lineup answers, before a sweep.

Sends each model one tiny request that asks it to call a tool, through
the same pinned provider a sweep would use. This catches a wrong model
id, a provider that no longer serves the model, and a privacy setting
that blocks the provider, for a fraction of a cent per model.

Usage:
    benchy-bench preflight
    benchy-bench preflight --only gpt-6.2-sol,grok-4.7
"""

import argparse
import asyncio
from pathlib import Path

from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.tool import tool

from benchy_bench.config import (
    DEFAULT_LINEUP_PATH,
    prepare_environment,
    require_api_key,
)
from benchy_bench.lineup import Entry, load_lineup, select


def main(argv: list[str] | None = None) -> None:
    """Send each model in the lineup one small tool-calling request."""
    parser = argparse.ArgumentParser(
        prog='benchy-bench preflight',
        description=main.__doc__
    )
    parser.add_argument(
        '--lineup',
        type=Path,
        default=DEFAULT_LINEUP_PATH,
        help="lineup file to read (default: lineup.toml)"
    )
    parser.add_argument(
        '--only',
        help="comma-separated slugs: check just these models"
    )
    args = parser.parse_args(argv)
    prepare_environment()
    require_api_key()
    entries = select(load_lineup(args.lineup), args.only)
    failed = asyncio.run(check_models(entries))
    if failed:
        raise SystemExit(f"{failed} of {len(entries)} models failed")
    print(f"All {len(entries)} models answered.")


async def check_models(entries: list[Entry]) -> int:
    """Check each model in turn; return how many failed."""
    failed = 0
    for entry in entries:
        try:
            print(f"{entry.label:28s} {await check_model(entry)}", flush=True)
        except Exception as error:
            failed += 1
            reason = f"{type(error).__name__}: {str(error)[:300]}"
            print(f"{entry.label:28s} FAILED  {reason}", flush=True)
    return failed


async def check_model(entry: Entry) -> str:
    """Ask one model to call a tool; describe what came back."""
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
    return f"ok  tool call: {called}  served as: {output.model}"


@tool
def ping():
    """A tool that does nothing, to test that tool calling works."""

    async def execute() -> str:
        """Check that tool calling works."""
        return "pong"

    return execute


if __name__ == '__main__':
    main()
