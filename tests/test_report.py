"""Summarising episodes into a leaderboard."""

import json

import pytest

from benchy_bench.report import (
    leaderboard_lines,
    load_episodes,
    main,
    run_dir_for,
    summarise,
    write_report,
)


def episode(slug: str, repeat: int, index: float | None, **extra) -> dict:
    """A result row with the fields the report reads."""
    row = {
        'slug': slug,
        'label': slug.title(),
        'model': f'lab/{slug}',
        'provider': 'lab',
        'effort': 'max',
        'vision': True,
        'note': '',
        'repeat': repeat,
        'status': 'scored',
        'index': index,
        'valid': bool(index),
        'turned': False,
        'components': {
            'geometry': (index or 0) / 100,
            'silhouette': (index or 0) / 100,
            'regions': (index or 0) / 100
        },
        'turns': 20,
        'cost_usd': 1.0,
        'minutes_taken': 10.0
    }
    row.update(extra)
    return row


def test_mean_and_spread_over_runs():
    """A model's index is the mean of its runs, with a sample deviation."""
    models = summarise([
        episode('alpha', 1, 40.0),
        episode('alpha', 2, 50.0),
        episode('alpha', 3, 60.0)
    ])
    (alpha,) = models
    assert alpha['runs'] == 3
    assert alpha['index'] == 50.0
    assert alpha['index_std'] == 10.0
    assert (alpha['index_min'], alpha['index_max']) == (40.0, 60.0)
    assert alpha['representative_run'] == 2


def test_single_run_has_no_spread():
    """One run gives a mean and no standard deviation."""
    (alpha,) = summarise([episode('alpha', 1, 42.0)])
    assert alpha['index'] == 42.0
    assert alpha['index_std'] is None


def test_models_are_ranked_by_mean():
    """Best mean first."""
    models = summarise([
        episode('low', 1, 20.0),
        episode('high', 1, 80.0),
        episode('mid', 1, 50.0)
    ])
    assert [model['slug'] for model in models] == ['high', 'mid', 'low']


def test_no_mesh_counts_as_zero_but_errors_do_not():
    """A run with no mesh drags the mean down; a failed run is left out."""
    models = summarise([
        episode('alpha', 1, 60.0),
        episode('alpha', 2, 0.0),
        episode('alpha', 3, None, status='error', error="provider down")
    ])
    (alpha,) = models
    assert alpha['runs'] == 2
    assert alpha['index'] == 30.0
    assert alpha['delivered'] == 1


def test_leaderboard_marks_and_notes():
    """Turned runs, missing meshes and failures are all called out."""
    episodes = [
        episode('alpha', 1, 60.0, turned=True),
        episode('beta', 1, 0.0),
        episode('gamma', 1, None, status='error', error="provider down")
    ]
    failures = [row for row in episodes if row['status'] != 'scored']
    lines = leaderboard_lines('test', summarise(episodes), failures)
    text = '\n'.join(lines)
    assert "| 1 | Alpha † | 60.0 | – | 1 |" in text
    assert "Beta ‡" in text
    assert "† At least one run was scored turned" in text
    assert "‡ At least one run delivered no usable mesh" in text
    assert "Gamma, run 1: error (provider down)" in text


def test_rebuilding_without_run_files_is_refused():
    """A missing runs folder stops the command; nothing is overwritten."""
    with pytest.raises(SystemExit, match="No runs found"):
        main(['--edition', 'an-edition-that-does-not-exist'])


def test_write_report_round_trip(tmp_path):
    """Result files on disk become a leaderboard and a combined JSON."""
    for repeat, index in ((1, 30.0), (2, 50.0)):
        run_dir = run_dir_for(tmp_path / 'runs', 'alpha', repeat)
        run_dir.mkdir(parents=True)
        row = episode('alpha', repeat, index)
        (run_dir / 'result.json').write_text(json.dumps(row))

    runs, results = tmp_path / 'runs', tmp_path / 'results'
    assert len(load_episodes(runs)) == 2
    assert write_report(runs, results) == results
    combined = json.loads((results / 'results.json').read_text())
    assert combined['models'][0]['index'] == 40.0
    assert len(combined['episodes']) == 2
    board = (results / 'leaderboard.md').read_text()
    assert "| 1 | Alpha | 40.0 | ±14.1 (30.0 to 50.0) | 2 |" in board
