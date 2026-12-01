"""The `benchy-bench` command.

One command with a sub-command per job. Each sub-command lives in its
own module and is imported only when it is used, so `benchy-bench score`
does not have to load the harness.

Usage:
    benchy-bench <command> [options]
    benchy-bench <command> --help
"""

import importlib
import sys

from benchy_bench import __version__
from benchy_bench.lineup import LineupError

# Command name, the module whose main() runs it, and a one-line summary.
COMMANDS = (
    ('run', 'benchy_bench.sweep',
     "Run models through the task and score what they build"),
    ('preflight', 'benchy_bench.preflight',
     "Check that every model in the lineup answers (costs under a cent)"),
    ('check-sandbox', 'benchy_bench.sandbox_check',
     "Check the sandbox's tools and that its network is off (free)"),
    ('score', 'benchy_bench.scoring',
     "Score one mesh file against the reference"),
    ('rescore', 'benchy_bench.rescore',
     "Score an edition's meshes again, after a scorer change"),
    ('report', 'benchy_bench.report',
     "Rebuild an edition's leaderboard from its results"),
    ('build-reference', 'benchy_bench.reference',
     "Rebuild the scoring reference from the official 3DBenchy file"),
    ('gallery', 'benchy_bench.gallery',
     "Tile every model's boat from an edition into one picture"),
    ('heatmap', 'benchy_bench.heatmap',
     "Draw where a mesh and the reference disagree"),
    ('render', 'benchy_bench.rendering',
     "Draw the four standard views of a mesh")
)


def main(argv: list[str] | None = None) -> None:
    """Dispatch to the sub-command named first on the command line."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ('-h', '--help'):
        print(usage())
        return
    if argv[0] == '--version':
        print(f"benchy-bench {__version__}")
        return

    modules = {name: module for name, module, _ in COMMANDS}
    name, rest = argv[0], argv[1:]
    if name not in modules:
        message = f"Unknown command: {name}\n\n{usage()}"
        raise SystemExit(message)
    try:
        importlib.import_module(modules[name]).main(rest)
    except LineupError as error:
        raise SystemExit(f"benchy-bench {name}: {error}") from error


def usage() -> str:
    """The help text that lists every command."""
    lines = ["usage: benchy-bench <command> [options]", "", "commands:"]
    lines += [f"  {name:16s} {summary}" for name, _, summary in COMMANDS]
    lines += [
        "",
        "Run `benchy-bench <command> --help` for a command's options."
    ]
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
