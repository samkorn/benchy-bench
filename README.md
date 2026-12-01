# benchy-bench

Can a model build a 3DBenchy in CAD, from memory?

Each model gets a Linux sandbox with CAD tools and no internet, a short
task statement, and a fixed budget. It writes code, looks at renders of
its own work, and leaves a mesh behind. The mesh is compared with the
real 3DBenchy and given one number: 0 for a solid bounding box, 100 for
the real thing.

Status: first working version, built on 2026-11-30. One object, one
episode per model. Treat the numbers as a pilot.

## How a run works

- **Harness:** [Inspect AI](https://inspect.aisi.org.uk/), with one
  plain agent loop for every model (`benchy_bench/task.py`).
- **Sandbox:** the image in `sandbox/` has build123d, CadQuery, OpenSCAD
  and the usual numeric libraries, every package pinned. Networking is
  off. The image build fails if any file named like a Benchy is present,
  or if any tool the task statement promises cannot build a small part.
- **Tools:** `bash`, `python`, `render` (four views of an STL, drawn on
  the host so every model sees the same renderer) and `submit`.
  Text-only models get measurements from `render` and no picture.
- **Budget per episode:** 30 turns, 150 minutes, 5M tokens and $10 of
  inference, whichever runs out first. Whatever mesh is on disk at that
  point is scored.
- **Models:** `benchy_bench/lineup.py`, reached through OpenRouter with
  one provider pinned per model and the highest reasoning effort the
  model offers.

## How a mesh is scored

`benchy_bench/scoring.py` seats the mesh on the bed and never rescales
it. A mesh is scored in the pose it was submitted in. If another of the
24 axis-aligned poses looks like a better fit, that pose is scored in
full too, and it replaces the submitted one only when its index is more
than 1 point higher, so turning can never cost a submission points. The
leaderboard marks the boats that were turned. Then:

| Part | Weight | What it measures |
|---|---|---|
| Geometry | 50% | F-score at 1 mm, volume overlap, Chamfer distance |
| Silhouette | 20% | Overlap of the side, top and front outlines |
| Regions | 30% | F-score at 1 mm inside seven boxes: chimney, roof, bridge, cargo box, bow, stern, hull |

Every part is rescaled so the reference's bounding box scores 0 and the
reference scores 1. For feel: the reference's convex hull scores 39.6.

A best-fit score (after rigid ICP) is reported beside the index as a
diagnostic. It is not the headline number.

## Results

Edition 2026-11-30 ran 17 models, one episode each. The table is in
`runs/2026-11-30/leaderboard.md` and every model's boat, side by side
with the real one, is in `runs/2026-11-30/gallery.png`. Read the known
limits below before quoting any of it.

Edition 2026-12-01 is one episode only: DeepSeek V4 Pro, the model
that delivered no mesh, run again on the fixed sandbox. build123d
imported this time, and it still used all 30 turns without saving a
`benchy.stl`, so it scores 0 again.

To rebuild the gallery for an edition:

```bash
uv run python -m benchy_bench.gallery --edition 2026-11-30
```

To score an edition's meshes again after a change to the scorer (no
model is run):

```bash
uv run python -m benchy_bench.rescore --edition 2026-11-30
```

## Running it

```bash
uv sync
```

Check the sandbox: this starts one, runs every promised tool inside it
and confirms the network is off. It calls no model and spends no credit.
Run it before every edition and after any change to `sandbox/`:

```bash
uv run python -m benchy_bench.sandbox_check
```

Check that every model in the lineup answers:

```bash
uv run python -m benchy_bench.sweep --preflight
```

Run the edition:

```bash
uv run python -m benchy_bench.sweep --edition 2026-11-30
```

The sweep needs `OPENROUTER_API_KEY` in `.env`, and either a Modal login
(`--sandbox modal`, the default) or Docker (`--sandbox docker`). Models
run one at a time in lineup order. The sweep stops when the key's credit
runs out, and a rerun skips models that already have a result.

To score any mesh by hand:

```bash
uv run python -m benchy_bench.scoring path/to/benchy.stl
```

## Layout

- `benchy_bench/`: task, scorer, renderer, lineup, sweep runner, sandbox
  check, rescorer, gallery and deviation maps
- `sandbox/`: Dockerfile, compose file, pinned packages and the tool
  check for the sandbox
- `reference/`: the reference mesh and the index's anchor values
- `runs/<edition>/<model>/`: Inspect log, delivered files, score, render
- `benchy/`: the original from-memory attempt made in a Claude Code
  session, with the first comparison script

## Known limits

- **Edition 2026-11-30 ran with build123d broken.** The image installed
  build123d and CadQuery unpinned, and they pulled in two different
  versions of the same OpenCascade package, so `import build123d`
  failed. The task statement still told every model it was available.
  All models in that edition ran under the same flaw; several tried
  build123d first and fell back to CadQuery. The image was fixed on
  2026-12-01 (a pinned, matched pair and a tool test in the build), but
  the edition has not been run again. Do not compare it with a later
  one.
- **Edition 2026-11-30 was scored again on 2026-12-01** with scorer
  0.2.0. The first scorer chose a submission's pose with a quick
  distance check that could disagree with the index, and it lowered one
  model's score by turning its boat. Each run's `result.json` keeps the
  earlier index under `index_history` where it changed.
- One object and one episode per model: no error bars yet.
- The reference mesh is the copy bundled with Bambu Studio. Before this
  is published, cite the canonical file and confirm its licence.
- The spending cap is in dollars, so it binds on expensive models first.
- Hosted models can change behind a name; each run records the provider
  that was pinned and the date.
