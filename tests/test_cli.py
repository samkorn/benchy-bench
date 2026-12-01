"""The `benchy-bench` command and its sub-commands."""

import importlib

import pytest

from benchy_bench.cli import COMMANDS, main, usage


def test_usage_lists_every_command():
    """The help text names each sub-command."""
    text = usage()
    for name, _, _ in COMMANDS:
        assert name in text


def test_every_command_has_a_main():
    """Each sub-command's module imports and exposes main(argv)."""
    for _, module, _ in COMMANDS:
        assert callable(importlib.import_module(module).main)


def test_help_and_version_print(capsys):
    """`--help` and `--version` print and return without error."""
    main(['--help'])
    assert "commands:" in capsys.readouterr().out
    main(['--version'])
    assert capsys.readouterr().out.startswith("benchy-bench ")


def test_bad_lineup_is_a_message_not_a_traceback(tmp_path):
    """A lineup mistake stops the command with one readable line."""
    missing = str(tmp_path / 'nowhere.toml')
    with pytest.raises(SystemExit, match="benchy-bench preflight: cannot"):
        main(['preflight', '--lineup', missing])


def test_unknown_command_is_an_error():
    """A mistyped command stops with the usage text."""
    with pytest.raises(SystemExit, match="Unknown command: nope"):
        main(['nope'])
