"""The models under test, read from a lineup file.

A lineup is a TOML file with one `[[model]]` table per model, in the
order the models run. The repository's own `lineup.toml` is the default;
pass `--lineup` to use another.
"""

import re
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from benchy_bench.config import DEFAULT_LINEUP_PATH

SLUG_PATTERN = re.compile(r'^[a-z0-9][a-z0-9._-]*$')
DEFAULT_MAX_OUTPUT = 128_000


class LineupError(ValueError):
    """A lineup file, or a choice of models from it, that cannot be used.

    The command line reports these as a one-line message, not a
    traceback, because the fix is always in the user's own input.
    """


@dataclass(frozen=True)
class Entry:
    """One model under test and how it is reached.

    Attributes:
        slug: Short name used for the model's folder under `runs/`.
        label: Name shown on the leaderboard.
        model: OpenRouter model id, for example `openai/gpt-6.2-sol`.
        provider: OpenRouter provider tag the model is pinned to, with
            fallbacks off, so every request is served by the same host.
        effort: Reasoning effort to ask for (`low` up to `max`; what a
            model accepts varies).
        vision: Whether the model can be shown images. A text-only model
            gets measurements from the `render` tool and no picture.
        max_output: Cap on output tokens per response.
        note: Anything a reader of the results should know.
    """

    slug: str
    label: str
    model: str
    provider: str
    effort: str
    vision: bool = True
    max_output: int = DEFAULT_MAX_OUTPUT
    note: str = ''


# A cheap model at low effort, used only to shake down the harness with
# `benchy-bench run --smoke`. It is never part of a lineup.
SMOKE = Entry(
    slug='smoke-claude-haiku-5.5',
    label='Claude Haiku 5.5 (smoke test)',
    model='anthropic/claude-haiku-5.5',
    provider='anthropic',
    effort='low'
)


def load_lineup(path: Path = DEFAULT_LINEUP_PATH) -> list[Entry]:
    """Read a lineup file into entries, in file order.

    Raises:
        LineupError: If the file cannot be read, has no models, a model
            is missing a field or has an unknown one, or two models
            share a slug.
    """
    try:
        with open(path, 'rb') as file:
            tables = tomllib.load(file).get('model', [])
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise LineupError(f"cannot read {path}: {error}") from error
    if not tables:
        raise LineupError(f"{path} lists no [[model]] tables")

    entries = [entry_from(table, path) for table in tables]
    slugs = [entry.slug for entry in entries]
    repeated = sorted({slug for slug in slugs if slugs.count(slug) > 1})
    if repeated:
        raise LineupError(f"{path} repeats a slug: {', '.join(repeated)}")
    return entries


def select(entries: list[Entry], only: str | None) -> list[Entry]:
    """Keep the entries named in a comma-separated list of slugs.

    Lineup order is kept. `only=None` keeps everything.

    Raises:
        LineupError: If a named slug is not in the lineup.
    """
    if not only:
        return list(entries)
    wanted = [slug.strip() for slug in only.split(',') if slug.strip()]
    known = {entry.slug for entry in entries}
    unknown = [slug for slug in wanted if slug not in known]
    if unknown:
        message = (
            f"not in the lineup: {', '.join(unknown)} "
            f"(known: {', '.join(sorted(known))})"
        )
        raise LineupError(message)
    return [entry for entry in entries if entry.slug in wanted]


def entry_from(table: dict, path: Path) -> Entry:
    """Build one entry from a `[[model]]` table, checking its fields."""
    allowed = {field.name for field in fields(Entry)}
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise LineupError(f"{path}: unknown field {', '.join(unknown)}")
    try:
        entry = Entry(**table)
    except TypeError as error:
        raise LineupError(f"{path}: {error}") from error
    if not SLUG_PATTERN.match(entry.slug):
        message = (
            f"{path}: slug {entry.slug!r} must be lower-case letters, "
            "digits, dots, dashes or underscores"
        )
        raise LineupError(message)
    return entry
