# What a run leaves behind

A sweep writes to two folders. The summaries are small and are
committed to this repository. The run files are large and are not; for
published editions they are kept in
[benchy-bench-runs](https://github.com/samkorn/benchy-bench-runs),
which can be cloned into `runs/`.

```text
results/<edition>/
    leaderboard.md
    results.json
    gallery.png

runs/<edition>/
    <model slug>/
        run-01/
            result.json
            score.json
            submission.png
            out/
            renders/
            logs/
        run-02/
            ...
```

## Summaries (`results/<edition>/`)

- **`leaderboard.md`**: one row per model, best mean index first.
  Rewritten after every run, so it is always current during a sweep.
- **`results.json`**: the same information for programs. It has
  `models` (one summary per model, as described below) and `episodes`
  (every run's `result.json`).
- **`gallery.png`**: made by `benchy-bench gallery`. A model with
  several runs is shown by the run closest to its mean.

Everything in `results/` is derived from the run files, and can be
rebuilt from them with `benchy-bench report` and `benchy-bench gallery`.

## Run files (`runs/<edition>/<model slug>/run-NN/`)

- **`out/`**: every file the model left in `/home/agent/out/`. The
  scored mesh is `benchy.stl`; the source is `model.py` or
  `model.scad`.
- **`submission.png`**: four views of the scored mesh.
- **`renders/`**: each picture the model asked for with the `render`
  tool, in order.
- **`logs/`**: the Inspect log (`.eval`), which holds the whole
  conversation, every tool call and its output, and token usage. Open
  it with `uv run inspect view --log-dir runs/<edition>`.
- **`score.json`**: everything the scorer measured.
- **`result.json`**: the run in one record.

## `result.json`

| Field | Meaning |
|---|---|
| `slug`, `label`, `model`, `provider`, `effort`, `vision`, `max_output`, `note` | The lineup entry that was run |
| `repeat` | Which of the model's runs this is, from 1 |
| `status` | `scored`, `error`, or `out_of_credit` |
| `index` | The score, 0 to 100. 0 if no usable mesh was delivered |
| `components` | `geometry`, `silhouette` and `regions`, each 0 to 1, plus the three measurements inside geometry |
| `valid` | Whether a readable mesh was delivered |
| `problems` | Notes from the scorer, such as "mesh is not watertight" |
| `turned` | Whether the mesh was scored in a turned pose |
| `index_as_submitted` | The index in the pose the model submitted |
| `best_fit_index` | The diagnostic index after rigid alignment |
| `turns` | Responses the model gave |
| `ended` | Why the run stopped: `submitted`, `turn budget used`, `spending allowance used`, `context window full`, or a limit's name |
| `cost_usd` | What the run cost, from the change in the key's usage |
| `minutes_taken` | Wall-clock time, including scoring |
| `tokens` | Input, output, reasoning and cache token counts |
| `max_turns`, `minutes`, `spend_cap_usd` | The budget the run was given |
| `credit_limited` | True if the spend cap was lowered because the key was nearly out of credit |
| `task_version`, `scorer_version` | The versions that produced the run and its score |
| `harness_commit` | The git commit of the code that ran it |
| `sandbox` | `modal` or `docker` |
| `started` | Local start time |
| `log` | Path of the Inspect log |
| `files` | Names of the files the model delivered |
| `index_history` | Earlier indices, if the run was scored again |
| `error` | The error message, when `status` is not `scored` |

Runs from edition 2026-11-30 predate some of these fields
(`harness_commit`, for one) and simply lack them.

## Model summaries in `results.json`

| Field | Meaning |
|---|---|
| `runs` | Scored runs |
| `index` | Mean index over those runs |
| `index_std` | Sample standard deviation; null with one run |
| `index_min`, `index_max`, `indices` | The range and every run's index |
| `delivered` | Runs that delivered a usable mesh |
| `turned` | Runs scored in a turned pose |
| `components` | Mean of each part |
| `turns`, `minutes`, `cost_usd` | Means per run |
| `cost_total_usd` | Total over the model's runs |
| `representative_run` | The run closest to the mean, used by the gallery |

## `score.json`

| Field | Meaning |
|---|---|
| `index`, `components`, `valid`, `problems` | As above |
| `scorer_version` | The scorer that produced it |
| `mesh` | Facts about the file: triangle count, size, volume, watertightness, separate bodies |
| `orientation` | The pose that was kept, and the index in every pose that was scored |
| `metrics` | The raw measurements: Chamfer distance, accuracy and completeness, Hausdorff distance, normal consistency, F-scores at 0.5, 1 and 2 mm, per-region F-scores, per-view silhouette overlap, volume overlap |
| `best_fit` | The alignment that was found and the index after it |
