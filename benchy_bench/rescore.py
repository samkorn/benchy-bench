"""Score an edition's delivered meshes again with the current scorer.

The index depends only on the mesh a model left behind, so a scorer fix
can be applied to a finished edition without running any model. Each
run's `score.json` and `result.json` are rewritten under `runs/`, then
the leaderboard under `results/`. The edition's run files must be here.
An index that changes keeps its earlier value in `result.json`, under
`index_history`.

Usage:
    benchy-bench rescore --edition 2026-11-30
"""

import argparse
import json
from pathlib import Path

from benchy_bench.config import edition_dir, require_runs
from benchy_bench.report import RUN_PREFIX, write_report
from benchy_bench.scoring import SCORER_VERSION, score_file, summary_line

FIRST_SCORER_VERSION = '0.1.0'


def main(argv: list[str] | None = None) -> None:
    """Score an edition's meshes again with the current scorer."""
    parser = argparse.ArgumentParser(
        prog='benchy-bench rescore',
        description=main.__doc__
    )
    parser.add_argument('--edition', required=True)
    args = parser.parse_args(argv)
    folder = edition_dir(args.edition)
    result_files = sorted(folder.glob(f'*/{RUN_PREFIX}*/result.json'))
    require_runs(folder, result_files)

    for result_file in result_files:
        row = json.loads(result_file.read_text())
        name = f"{row['label']}, run {row.get('repeat', 1)}"
        mesh_file = result_file.parent / 'out' / 'benchy.stl'
        if row.get('status') != 'scored' or not mesh_file.exists():
            print(f"{name}: no scored mesh, left as it is", flush=True)
            continue
        before = row['index']
        rescore_run(row, mesh_file)
        result_file.write_text(json.dumps(row, indent=2))
        moved = "unchanged" if row['index'] == before else f"was {before:.2f}"
        print(f"{name}: {row['index']:.2f} ({moved})", flush=True)

    written = write_report(folder)
    print(f"Rewrote {written / 'leaderboard.md'}")


def rescore_run(row: dict, mesh_file: Path) -> None:
    """Score one mesh and fold the new numbers into its result row."""
    result = score_file(mesh_file)
    score_file_path = mesh_file.parent.parent / 'score.json'
    score_file_path.write_text(json.dumps(result, indent=2))
    if result['index'] != row['index']:
        row.setdefault('index_history', []).append({
            'index': row['index'],
            'scorer_version': row.get('scorer_version', FIRST_SCORER_VERSION)
        })
    orientation = result.get('orientation') or {}
    row.update({
        'index': result['index'],
        'explanation': summary_line(result),
        'valid': result['valid'],
        'components': result.get('components'),
        'problems': result.get('problems'),
        'turned': not orientation.get('as_specified', True),
        'index_as_submitted': orientation.get('index_as_submitted'),
        'best_fit_index': result.get('best_fit', {}).get('index'),
        'scorer_version': SCORER_VERSION
    })


if __name__ == '__main__':
    main()
