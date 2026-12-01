"""Reading and checking lineup files."""

import pytest

from benchy_bench.lineup import DEFAULT_MAX_OUTPUT, load_lineup, select

GOOD = """
[[model]]
slug = "alpha"
label = "Alpha"
model = "lab/alpha"
provider = "lab"
effort = "high"

[[model]]
slug = "beta"
label = "Beta"
model = "lab/beta"
provider = "host"
effort = "max"
vision = false
"""


def write(tmp_path, text: str):
    """Write a lineup file and return its path."""
    path = tmp_path / 'lineup.toml'
    path.write_text(text)
    return path


def test_default_lineup_loads():
    """The lineup that ships with the repository is valid."""
    entries = load_lineup()
    assert len(entries) >= 1
    assert len({entry.slug for entry in entries}) == len(entries)


def test_fields_and_defaults(tmp_path):
    """Fields are read in file order and optional ones get defaults."""
    alpha, beta = load_lineup(write(tmp_path, GOOD))
    assert alpha.slug == 'alpha'
    assert alpha.model == 'lab/alpha'
    assert alpha.provider == 'lab'
    assert alpha.vision is True
    assert alpha.max_output == DEFAULT_MAX_OUTPUT
    assert beta.vision is False


def test_select_keeps_lineup_order(tmp_path):
    """`--only` picks models without changing their order."""
    entries = load_lineup(write(tmp_path, GOOD))
    both = select(entries, 'beta,alpha')
    assert [entry.slug for entry in both] == ['alpha', 'beta']
    assert [entry.slug for entry in select(entries, 'beta')] == ['beta']
    assert select(entries, None) == entries


def test_select_rejects_unknown_slug(tmp_path):
    """A slug that is not in the lineup is an error, not a silent skip."""
    entries = load_lineup(write(tmp_path, GOOD))
    with pytest.raises(ValueError, match="not in the lineup: gamma"):
        select(entries, 'alpha,gamma')


@pytest.mark.parametrize(
    ('text', 'complaint'),
    [
        ("", "lists no"),
        (GOOD + GOOD, "repeats a slug"),
        (GOOD.replace('effort = "high"', 'efort = "high"'), "unknown field"),
        (GOOD.replace('label = "Alpha"\n', ''), "label"),
        (GOOD.replace('slug = "alpha"', 'slug = "Alpha One"'), "slug")
    ]
)
def test_bad_lineups_are_rejected(tmp_path, text, complaint):
    """Each kind of mistake in a lineup file gets a clear error."""
    with pytest.raises(ValueError, match=complaint):
        load_lineup(write(tmp_path, text))
