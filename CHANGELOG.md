# Changelog

Three things are versioned separately, because each one decides whether
two numbers can be compared:

- **Task version** (`TASK_VERSION` in `benchy_bench/task.py`): what a
  model is told, its tools, its budget and its sandbox. Scores from
  different task versions are not comparable.
- **Scorer version** (`SCORER_VERSION` in `benchy_bench/scoring.py`):
  how a mesh becomes an index. An edition can be brought to a newer
  scorer with `benchy-bench rescore`, with no model run again.
- **Package version** (`pyproject.toml`): everything else.

## 0.2.0 (2026-12-01)

Task 0.2.0, scorer 0.3.0.

### Task

- Fixed: `import build123d` failed in the sandbox. build123d and
  CadQuery were installed unpinned and pulled in two versions of the
  OpenCascade wrapper they share. They are now a matched pair
  (build123d 0.12.0, CadQuery 2.8.0) and every package in the image is
  pinned in `sandbox/requirements.txt`.
- Added: the image build runs `sandbox/check_tools.py`, which fails the
  build unless every promised tool builds a small part.

### Scorer

- Fixed: the pose a mesh is scored in was chosen by a quick distance
  check that could disagree with the index, and could lower a score. A
  turned pose is now scored in full and kept only if it beats the
  submitted pose by more than 1 point.
- Edition 2026-11-30 was scored again. Grok 4.7 moved from 26.86 to
  28.83; the other 15 scored meshes were unchanged. (Scorer 0.2.0.)
- Changed: the reference is now built from the official 3DBenchy file
  by `benchy-bench build-reference`, which removes its 552 collapsed
  triangles and nothing else. It replaces the copy bundled with Bambu
  Studio, which is the same mesh to within 0.000016 mm. Both editions
  were scored again: no index moved by more than 0.03, and no rank
  changed. (Scorer 0.3.0.)

### Harness

- Added: `--repeats N` runs every model N times. A model's index is the
  mean over its runs, reported with the standard deviation and range.
- Changed: each run now has its own folder,
  `runs/<edition>/<slug>/run-NN/`. Existing editions were moved to it.
- Changed: run files (transcripts, meshes, renders) are no longer kept
  in this repository. `runs/` is ignored, each edition's summaries are
  committed under `results/<edition>/`, and the run files of published
  editions live in the separate benchy-bench-runs repository.
- Added: one `benchy-bench` command with sub-commands, replacing the
  `python -m benchy_bench.*` entry points.
- Added: `benchy-bench check-sandbox`, `preflight`, `rescore` and
  `report`.
- Changed: the lineup moved from Python to `lineup.toml`, and
  `--lineup` selects another file.
- Added: tests, lint configuration and continuous integration.

## 0.1.0 (2026-11-30)

Task 0.1.0, scorer 0.1.0. First working version and the first edition:
17 models, one run each.
