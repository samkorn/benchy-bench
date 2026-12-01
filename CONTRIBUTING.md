# Contributing

Thanks for helping. This page covers the development set-up, the checks
a change must pass, the code style, and the extra steps for changes
that affect results.

## Set-up

Install the environment, including the test and lint tools:

```bash
uv sync
```

Run the linter:

```bash
uv run ruff check .
```

Run the tests. They call no model and no sandbox; the scorer tests
measure the real reference mesh and take a minute or two:

```bash
uv run pytest
```

Both run on every push and pull request
([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

## Where things are

| Path | What it holds |
|---|---|
| `benchy_bench/task.py` | The task: prompts, tools, loop, budget |
| `benchy_bench/scoring.py` | The scorer and the index |
| `benchy_bench/sweep.py` | `benchy-bench run`: episodes, resuming, spend |
| `benchy_bench/report.py` | Leaderboard and per-model statistics |
| `benchy_bench/lineup.py`, `lineup.toml` | The models under test |
| `benchy_bench/rendering.py` | The four-view renderer the models see |
| `benchy_bench/cli.py` | The `benchy-bench` command |
| `sandbox/` | The sandbox image and its tool check |
| `benchy_bench/reference.py` | Builds the scoring reference from the official file |
| `reference/` | The official mesh, the built reference and the index's anchors |
| `results/` | Each edition's leaderboard, combined results and gallery |
| `runs/` | Each run's files; ignored by git (see below) |
| `tests/` | Tests |
| `docs/` | Longer explanations |
| `examples/first-attempt/` | The hand-driven attempt that started the project |

## Changes that affect results

A benchmark is only useful if two numbers can be compared, so some
changes carry extra steps.

### Changing the task

The task is everything a model experiences: the system prompt, the task
statement, the tool descriptions (the docstrings of the `execute`
functions in `task.py`), what `render` returns, the budget, and the
sandbox image. If you change any of them:

1. Bump `TASK_VERSION` in `task.py` and add a line to the comment
   above it.
2. Add a row to the table in `docs/task.md` and an entry to
   `CHANGELOG.md`.
3. Do not mix runs from different task versions in one edition.

### Changing the scorer

1. Bump `SCORER_VERSION` in `scoring.py`.
2. Run `uv run pytest tests/test_scoring.py`. The fixed points (the
   reference scores 100, its bounding box scores 0) must still hold.
3. Bring existing editions up to date with
   `uv run benchy-bench rescore --edition <name>`. This needs the
   edition's run files in `runs/`. Commit the changed summaries here
   and the changed run files to the runs repository. Earlier indices
   are kept under `index_history`.
4. Update `docs/scoring.md` and `CHANGELOG.md`.

### Changing the sandbox

Python packages are pinned in `sandbox/requirements.txt`, which is
generated from `sandbox/requirements.in`. To change a package, edit the
`.in` file and regenerate:

```bash
uv pip compile sandbox/requirements.in --python-version 3.12 --python-platform x86_64-manylinux_2_36 --no-header --no-annotate -o sandbox/requirements.txt
```

Then put the explanatory comment back at the top of the generated file,
and check the image:

```bash
uv run benchy-bench check-sandbox
```

build123d and CadQuery must move together: each release of each accepts
only one series of the OpenCascade wrapper they share, and a mismatched
pair leaves one of them unable to import. `sandbox/requirements.in`
explains this where the pins are. If you add a tool that the task
statement mentions, add a check for it to `sandbox/check_tools.py`.

A sandbox change is a task change, so bump `TASK_VERSION` too.

### Adding a model

Add a `[[model]]` block to `lineup.toml` (the file's header explains
each field), then confirm it answers:

```bash
uv run benchy-bench preflight --only <slug>
```

The house rules for the default lineup are in the file's header: pin
the lab's own endpoint where there is one, and ask for the highest
reasoning effort the model offers.

### Publishing results

An edition has two parts, and they go to two places:

- `results/<edition>/` (leaderboard, `results.json`, gallery) is
  committed to this repository.
- `runs/<edition>/` (transcripts, meshes, model-written source,
  renders) is the evidence for the numbers. It is ignored here and
  published in
  [benchy-bench-runs](https://github.com/samkorn/benchy-bench-runs),
  so that cloning this repository stays small.

Before publishing run files, check that nothing a model wrote into its
`out/` folder is too large for the host, and that no transcript
contains anything private. Inspect logs record absolute paths from the
machine that ran them.

## Code style

The linter enforces what it can: imports in order, no unused names, 80
columns, and a docstring on every module, class and function. The rest
is convention:

- **Function order is top-down.** The public or highest-level function
  comes first and its helpers follow, so a file reads from the summary
  to the details. `if __name__ == '__main__':` is last.
- **Quotes say what a string is.** Single quotes for identifiers and
  values a program compares: paths, dictionary keys, option names,
  format strings for dates. Double quotes for text a person reads:
  messages, errors, help text, docstrings. The same rule decides
  f-strings.
- **Wrapping.** If a call or signature fits on one line, keep it on one
  line. If it does not, put one argument per line with the closing
  bracket on its own line. Do not leave all the arguments on a single
  indented line. Long messages are built in a variable first, then
  printed or raised.
- **Docstrings** start with one line that says what the thing does, and
  use `Args:`, `Returns:` and `Raises:` sections where they add
  something.
- **No formatter.** `ruff format` would undo the quote and wrapping
  conventions, so it is not used.

Model-written code under `runs/` and the code in `examples/` are kept
as they were made and are not linted.

## Pull requests

- Keep a change to one purpose.
- Say in the description whether it changes the task, the scorer or
  neither.
- Add or update tests for behaviour you change.
- Update the docs in the same pull request.
