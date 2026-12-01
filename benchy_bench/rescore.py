"""Score an edition's delivered meshes again with the current scorer.

The index depends only on the mesh a model left behind, so a scorer fix
can be applied to a finished edition without running any model. Each
run's score.json and result.json are rewritten, then the leaderboard.
An index that changes keeps its earlier value in result.json, under
'index_history'.

Usage:
    python -m benchy_bench.rescore --edition 2026-11-30
"""

import argparse
import json
from pathlib import Path

from benchy_bench.scoring import SCORER_VERSION, score_file, summary_line
from benchy_bench.sweep import write_leaderboard

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / 'runs'
FIRST_SCORER_VERSION = '0.1.0'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--edition', required=True)
    args = parser.parse_args()
    edition_dir = RUNS_DIR / args.edition

    for result_file in sorted(edition_dir.glob('*/result.json')):
        row = json.loads(result_file.read_text())
        mesh_file = result_file.parent / 'out' / 'benchy.stl'
        if row.get('status') != 'scored' or not mesh_file.exists():
            print(f"{row['label']}: no scored mesh, left as it is", flush=True)
            continue
        before = row['index']
        rescore_run(row, mesh_file)
        result_file.write_text(json.dumps(row, indent=2))
        moved = "unchanged" if row['index'] == before else f"was {before:.2f}"
        print(f"{row['label']}: {row['index']:.2f} ({moved})", flush=True)

    write_leaderboard(edition_dir)
    print(f"Rewrote {edition_dir / 'leaderboard.md'}")


def rescore_run(row: dict, mesh_file: Path) -> None:
    """Score one mesh and fold the new numbers into its result row."""
    result = score_file(mesh_file)
    (mesh_file.parent.parent / 'score.json').write_text(
        json.dumps(result, indent=2)
    )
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
