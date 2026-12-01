"""Planning a sweep: which episodes run, in what order, and resuming."""

import argparse
import json

import pytest

from benchy_bench.lineup import Entry
from benchy_bench.sweep import (
    already_scored,
    episode_name,
    parse_args,
    plan_episodes,
    positive_int,
)

ALPHA = Entry('alpha', 'Alpha', 'lab/alpha', 'lab', 'max')
BETA = Entry('beta', 'Beta', 'lab/beta', 'lab', 'max')


def test_passes_come_before_models(tmp_path):
    """Every model runs once before any model runs twice."""
    episodes = plan_episodes([ALPHA, BETA], 2, tmp_path)
    order = [(episode.entry.slug, episode.repeat) for episode in episodes]
    assert order == [('alpha', 1), ('beta', 1), ('alpha', 2), ('beta', 2)]


def test_each_episode_has_its_own_folder(tmp_path):
    """Runs are numbered folders under the model's folder."""
    episodes = plan_episodes([ALPHA], 3, tmp_path)
    assert [episode.run_dir for episode in episodes] == [
        tmp_path / 'alpha' / 'run-01',
        tmp_path / 'alpha' / 'run-02',
        tmp_path / 'alpha' / 'run-03'
    ]


def test_only_a_scored_episode_is_skipped(tmp_path):
    """A missing or errored result is run again; a scored one is not."""
    assert not already_scored(tmp_path)
    result_file = tmp_path / 'result.json'
    result_file.write_text(json.dumps({'status': 'error'}))
    assert not already_scored(tmp_path)
    result_file.write_text(json.dumps({'status': 'scored', 'index': 0.0}))
    assert already_scored(tmp_path)


def test_episode_name_mentions_the_run_when_there_are_several(tmp_path):
    """A single-run sweep reads cleanly; a repeated one says which run."""
    (first, second) = plan_episodes([ALPHA], 2, tmp_path)
    assert episode_name(first, 1) == 'Alpha'
    assert episode_name(second, 2) == 'Alpha (run 2 of 2)'


def test_repeats_defaults_to_one_and_must_be_positive():
    """`--repeats` is a whole number of at least 1."""
    assert parse_args([]).repeats == 1
    assert parse_args(['--repeats', '5']).repeats == 5
    with pytest.raises(argparse.ArgumentTypeError):
        positive_int('0')
