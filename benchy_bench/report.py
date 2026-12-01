"""Turn an edition's episodes into a leaderboard.

An edition's run files live under `runs/`. Each model has a folder, and
each of the model's runs has a folder in that:

    runs/<edition>/<model slug>/run-01/result.json

This module reads every `result.json`, summarises each model over its
runs (mean index, spread, cost) and writes `leaderboard.md` and
`results.json` to `results/<edition>/`. The run files are large and are
kept out of this repository; the summaries are small and committed.

Usage:
    benchy-bench report --edition 2026-11-30
"""

import argparse
import json
import statistics
from pathlib import Path

from benchy_bench.config import edition_dir, require_runs, results_dir

RUN_PREFIX = 'run-'
PARTS = ('geometry', 'silhouette', 'regions')
COPIED_FIELDS = ('slug', 'label', 'model', 'provider', 'effort', 'vision',
                 'note')

HEADER = (
    "| # | Model | Index | Spread | Runs | Geometry | Silhouette | "
    "Regions | Turns | Cost per run | Minutes per run |"
)
INDEX_NOTE = (
    "Index runs from 0 (a solid bounding box) to 100 (the real 3DBenchy) "
    "and is the mean over a model's runs. Spread is the sample standard "
    "deviation, then the lowest and highest run; it needs two or more "
    "runs. The other columns are means per run."
)
TURNED_NOTE = (
    "† At least one run was scored turned from the pose it was submitted "
    "in, because the turned pose scores higher."
)
NO_MESH_NOTE = (
    "‡ At least one run delivered no usable mesh. Such a run counts as 0."
)


def main(argv: list[str] | None = None) -> None:
    """Rebuild an edition's leaderboard from its result files."""
    parser = argparse.ArgumentParser(
        prog='benchy-bench report',
        description=main.__doc__
    )
    parser.add_argument('--edition', required=True)
    args = parser.parse_args(argv)
    folder = edition_dir(args.edition)
    require_runs(folder, load_episodes(folder))
    written = write_report(folder)
    print(f"Wrote {written / 'leaderboard.md'}")


def write_report(folder: Path, out_folder: Path | None = None) -> Path:
    """Write `leaderboard.md` and `results.json` for one edition.

    Args:
        folder: The edition's folder of run files, under `runs/`.
        out_folder: Where to write. Defaults to the edition's folder
            under `results/`.

    Returns:
        The folder that was written to.
    """
    out_folder = out_folder or results_dir(folder.name)
    out_folder.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(folder)
    models = summarise(episodes)
    failures = [row for row in episodes if row.get('status') != 'scored']
    lines = leaderboard_lines(folder.name, models, failures)
    (out_folder / 'leaderboard.md').write_text('\n'.join(lines) + '\n')
    combined = {'edition': folder.name, 'models': models, 'episodes': episodes}
    (out_folder / 'results.json').write_text(json.dumps(combined, indent=2))
    return out_folder


def load_episodes(folder: Path) -> list[dict]:
    """Every episode's result row in an edition, by model then run."""
    paths = sorted(folder.glob(f'*/{RUN_PREFIX}*/result.json'))
    return [json.loads(path.read_text()) for path in paths]


def run_dir_for(folder: Path, slug: str, repeat: int) -> Path:
    """The folder for one model's numbered run within an edition."""
    return folder / slug / f'{RUN_PREFIX}{repeat:02d}'


# --- Summarising ---------------------------------------------------------

def summarise(episodes: list[dict]) -> list[dict]:
    """One summary per model, best mean index first.

    Only scored episodes count. An episode that failed for a reason
    outside the model's control (a provider error, say) has no score and
    is left out, so it neither helps nor hurts.
    """
    by_model = {}
    for row in episodes:
        if row.get('status') == 'scored':
            by_model.setdefault(row['slug'], []).append(row)
    models = [summary_of(rows) for rows in by_model.values()]
    return sorted(models, key=lambda model: (-model['index'], model['label']))


def summary_of(rows: list[dict]) -> dict:
    """Summarise one model's scored runs."""
    rows = sorted(rows, key=lambda row: row.get('repeat', 1))
    indices = [float(row['index'] or 0.0) for row in rows]
    mean = statistics.fmean(indices)
    several = len(rows) > 1
    nearest = min(rows, key=lambda row: abs((row['index'] or 0.0) - mean))
    summary = {name: rows[0].get(name) for name in COPIED_FIELDS}
    summary.update({
        'runs': len(rows),
        'index': round(mean, 2),
        'index_std': round(statistics.stdev(indices), 2) if several else None,
        'index_min': min(indices),
        'index_max': max(indices),
        'indices': indices,
        'delivered': sum(1 for row in rows if row.get('valid')),
        'turned': sum(1 for row in rows if row.get('turned')),
        'components': {part: part_mean(rows, part) for part in PARTS},
        'turns': mean_of([row.get('turns') for row in rows]),
        'cost_usd': mean_of([row.get('cost_usd') for row in rows]),
        'cost_total_usd': round(
            sum(row.get('cost_usd') or 0.0 for row in rows),
            4
        ),
        'minutes': mean_of([row.get('minutes_taken') for row in rows]),
        'representative_run': nearest.get('repeat', 1)
    })
    return summary


def part_mean(rows: list[dict], part: str) -> float | None:
    """Mean of one part of the index; a run with no mesh counts as 0."""
    values = [(row.get('components') or {}).get(part, 0.0) for row in rows]
    return mean_of(values)


def mean_of(values: list[float | None]) -> float | None:
    """Mean of the values that are present, or None if none are."""
    present = [float(value) for value in values if value is not None]
    return round(statistics.fmean(present), 6) if present else None


# --- Leaderboard ---------------------------------------------------------

def leaderboard_lines(
    edition: str,
    models: list[dict],
    failures: list[dict]
) -> list[str]:
    """The leaderboard as lines of Markdown."""
    lines = [
        f"# Benchy from memory: edition {edition}",
        "",
        HEADER,
        "|" + "---|" * (HEADER.count('|') - 1)
    ]
    lines += [
        leaderboard_row(place, model)
        for place, model in enumerate(models, start=1)
    ]
    lines += ["", INDEX_NOTE]
    if any(model['turned'] for model in models):
        lines += ["", TURNED_NOTE]
    if any(model['delivered'] < model['runs'] for model in models):
        lines += ["", NO_MESH_NOTE]
    if failures:
        lines += ["", "Episodes with no score (not counted above):", ""]
        lines += [
            f"- {row['label']}, run {row.get('repeat', 1)}: "
            f"{row.get('status')} ({str(row.get('error'))[:160]})"
            for row in failures
        ]
    return lines


def leaderboard_row(place: int, model: dict) -> str:
    """One model's line in the leaderboard table."""
    marks = ''
    if model['turned']:
        marks += ' †'
    if model['delivered'] < model['runs']:
        marks += ' ‡'
    parts = model['components']
    cells = [
        str(place),
        f"{model['label']}{marks}",
        f"{model['index']:.1f}",
        spread_text(model),
        str(model['runs']),
        *(f"{100 * (parts[part] or 0.0):.0f}" for part in PARTS),
        number_text(model['turns'], '{:.0f}'),
        number_text(model['cost_usd'], '${:.2f}'),
        number_text(model['minutes'], '{:.1f}')
    ]
    return "| " + " | ".join(cells) + " |"


def spread_text(model: dict) -> str:
    """Standard deviation and range, or a dash for a single run."""
    if model['index_std'] is None:
        return "–"
    return (
        f"±{model['index_std']:.1f} "
        f"({model['index_min']:.1f} to {model['index_max']:.1f})"
    )


def number_text(value: float | None, pattern: str) -> str:
    """Format a number that may be missing."""
    return "–" if value is None else pattern.format(value)


if __name__ == '__main__':
    main()
