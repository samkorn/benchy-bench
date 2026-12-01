# benchy-bench

Can a model build a 3DBenchy in CAD, from memory?

Each model gets a Linux sandbox with CAD tools and no internet, a short
task statement, and a fixed budget. It writes code, looks at renders of
its own work, and leaves a mesh behind. The mesh is compared with the
real [3DBenchy](https://www.3dbenchy.com/) and given one number: 0 for a
solid block the size of the boat, 100 for the real thing.

![Every model's boat from the first edition, beside the real one](results/2026-11-30/gallery.png)

**Status: pilot.** One object, and one run per model in the only full
edition so far. Read [Known limits](#known-limits) before quoting a
number.

## Results

Edition `2026-11-30`: 17 models, one run each, at each model's highest
reasoning effort.

| # | Model | Index | Cost |
|---|---|---|---|
| 1 | Gemini 4 Carbon | 59.7 | $2.75 |
| 2 | GPT-6.2 Sol | 54.7 | $0.74 |
| 3 | Claude Fable 5.2 | 54.5 | $8.90 |
| 4 | Gemini 4 Hydrogen | 51.0 | $1.57 |
| 5 | GPT-6.2 Astra | 48.8 | $3.72 |
| 6 | Gemini 4 Neon | 46.0 | $5.45 |
| 7 | Muse Wonder | 39.6 | $1.48 |
| 8 | Claude Sonnet 5.5 | 38.7 | $2.09 |
| 9 | GPT-6.1 Terra | 38.2 | $0.44 |
| 10 | Claude Opus 5.5 | 37.6 | $2.69 |
| 11 | Claude Haiku 5.5 | 35.9 | $0.05 |
| 12 | Inkling 2 Small | 33.3 | $0.08 |
| 13 | Grok 4.7 | 28.9 | $2.20 |
| 14 | Kimi K3.1 Pro | 27.4 | $0.52 |
| 15 | GLM 5.3 | 26.6 | $2.01 |
| 16 | GPT-6 Luna | 22.6 | $0.14 |
| 17 | DeepSeek V4 Pro | 0.0 | $0.24 |

For scale: the real Benchy's convex hull (the right outline with no
detail at all) scores 39.6.

The full table is in
[`results/2026-11-30/leaderboard.md`](results/2026-11-30/leaderboard.md).
Every run's transcript, mesh, source and renders are in a separate
repository (see [Where results go](#where-results-go)).
This edition ran with a flaw in the sandbox (see
[Known limits](#known-limits)), so treat it as a pilot and do not
compare it with later editions.

## Quickstart

You need a Mac or Linux machine, about 15 minutes, and two accounts:
[OpenRouter](https://openrouter.ai/) to reach the models and
[Modal](https://modal.com/) to host the sandboxes. Both steps are
covered in more detail, with troubleshooting, in
[docs/setup.md](docs/setup.md).

### 1. Install

Install [uv](https://docs.astral.sh/uv/), which manages Python and every
dependency for you:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Get the code:

```bash
git clone https://github.com/samkorn/benchy-bench.git
```

Move into it:

```bash
cd benchy-bench
```

Install everything into a local environment (this also downloads
Python 3.12 if you do not have it):

```bash
uv sync
```

### 2. Add your OpenRouter key

Create a key at <https://openrouter.ai/settings/keys> and add a few
dollars of credit at <https://openrouter.ai/settings/credits>. Use a key
made just for this, with a credit limit: benchy-bench reads the key's
usage to track spending and stops when its limit is reached.

Make your settings file from the example:

```bash
cp .env.example .env
```

Open `.env` in an editor and paste the key after `OPENROUTER_API_KEY=`.
The file is ignored by git.

### 3. Connect Modal

Create a free account at <https://modal.com/>, then link this machine to
it. This opens a browser window to approve the connection:

```bash
uv run modal setup
```

### 4. Check the sandbox

This builds the sandbox image, starts one sandbox, runs every CAD tool
inside it and confirms it has no internet. It calls no model and spends
no OpenRouter credit. The first time takes a few minutes:

```bash
uv run benchy-bench check-sandbox
```

It should end with `Sandbox check passed.`

### 5. Run a smoke test

One cheap model at low effort, start to finish, for a few cents:

```bash
uv run benchy-bench run --smoke
```

When it finishes, the leaderboard is in `results/smoke/`, and the mesh
and a render of it are under `runs/smoke/`.

### 6. Run the benchmark

Check that every model in the lineup answers (well under a cent each):

```bash
uv run benchy-bench preflight
```

Run every model three times:

```bash
uv run benchy-bench run --edition my-edition --repeats 3
```

A full sweep takes hours. If it stops for any reason, run the same
command again: runs that already have a score are skipped. For a long
sweep, `scripts/start_sweep.sh` starts the same command in a detached
`tmux` session.

To run only some models, name them by slug:

```bash
uv run benchy-bench run --edition my-edition --only gpt-6.2-sol,grok-4.7
```

Make the picture of every boat:

```bash
uv run benchy-bench gallery --edition my-edition
```

## What it costs

- **Models:** the first edition cost $35 in total for 17 models, one run
  each. Per model it ranged from $0.05 to $8.90. Each run is capped at
  $10 of inference, so the worst case is $10 times models times repeats.
- **Sandboxes:** each run uses one small Modal sandbox (2 CPUs, 4 GB)
  for under an hour. This has not been checked against a bill; by
  Modal's list prices it should come to cents per run.
- **Scoring and rendering** run on your machine and cost nothing.

## Commands

Every command is run as `uv run benchy-bench <command>`, and each has
its own `--help`.

| Command | What it does | Costs |
|---|---|---|
| `run` | Run models through the task and score them | Model usage |
| `preflight` | Check that every model in the lineup answers | Under a cent each |
| `check-sandbox` | Check the sandbox's tools and that its network is off | No model usage |
| `score` | Score one mesh file against the reference | Nothing |
| `rescore` | Score an edition's meshes again after a scorer change | Nothing |
| `report` | Rebuild an edition's leaderboard | Nothing |
| `build-reference` | Rebuild or check the reference from the official file | Nothing |
| `gallery` | Tile every model's boat into one picture | Nothing |
| `heatmap` | Draw where a mesh and the reference disagree | Nothing |
| `render` | Draw the four standard views of a mesh | Nothing |

Options for `run`:

| Option | Default | Meaning |
|---|---|---|
| `--edition NAME` | today's date | Folder under `runs/` for the results |
| `--repeats N` | 1 | Runs per model |
| `--lineup FILE` | `lineup.toml` | Which models to run |
| `--only A,B` | all | Run just these slugs from the lineup |
| `--sandbox` | `modal` | Where sandboxes run: `modal` or `docker` |
| `--rerun` | off | Run again even where a score exists |
| `--smoke` | off | One cheap model at low effort |
| `--max-turns`, `--minutes`, `--spend-cap` | 30, 150, 10 | Per-run budget; changing these changes the task |

## Choosing models

The models are listed in [`lineup.toml`](lineup.toml), one block each:

```toml
[[model]]
slug = "gpt-6.2-sol"          # folder name under runs/
label = "GPT-6.2 Sol"         # name on the leaderboard
model = "openai/gpt-6.2-sol"  # OpenRouter model id
provider = "openai"           # OpenRouter provider to pin
effort = "max"                # reasoning effort to ask for
```

To test your own set, copy the file, edit it, and pass it with
`--lineup my-lineup.toml`. Any model on OpenRouter that supports tool
calling can be added. Set `vision = false` for a text-only model.

## How a run works

- **Harness:** [Inspect AI](https://inspect.aisi.org.uk/), with one
  plain agent loop for every model
  ([`benchy_bench/task.py`](benchy_bench/task.py)).
- **Sandbox:** the image in [`sandbox/`](sandbox/) has build123d,
  CadQuery, OpenSCAD and the usual numeric libraries, every package
  pinned. Networking is off. The image build fails if any file named
  like a Benchy is present, or if any promised tool cannot build a
  small part.
- **Tools:** `bash`, `python`, `render` (four views of an STL, drawn on
  the host so every model sees the same renderer) and `submit`.
  Text-only models get measurements from `render` and no picture.
- **Budget per run:** 30 turns, 150 minutes, 5M tokens and $10 of
  inference, whichever runs out first. Whatever mesh is on disk at that
  point is scored.
- **Models:** reached through OpenRouter with one provider pinned per
  model and the highest reasoning effort the model offers.

The full task statement and the reasons behind these choices are in
[docs/task.md](docs/task.md).

## How a mesh is scored

The mesh is seated on the print bed, never rescaled, and compared with
the real 3DBenchy:

| Part | Weight | What it measures |
|---|---|---|
| Geometry | 50% | F-score at 1 mm, volume overlap, Chamfer distance |
| Silhouette | 20% | Overlap of the side, top and front outlines |
| Regions | 30% | F-score at 1 mm inside seven boxes: chimney, roof, bridge, cargo box, bow, stern, hull |

Every part is rescaled so that a solid block the size of the Benchy
scores 0 and the Benchy itself scores 1. With several runs, a model's
index is the mean, shown with the standard deviation and the range.

Try it on any mesh:

```bash
uv run benchy-bench score path/to/benchy.stl
```

Details, including how a boat that faces the wrong way is handled, are
in [docs/scoring.md](docs/scoring.md).

### The reference

The whole benchmark rests on what "the real 3DBenchy" means, so here is
exactly what a submission is compared with.

The source is the official single-part file from the 3DBenchy project's
own repository
([CreativeTools/3DBenchy](https://github.com/CreativeTools/3DBenchy),
`Single-part/3DBenchy.stl`). It is in this repository, unmodified, as
[`reference/3DBenchy.stl`](reference/3DBenchy.stl), with its checksum
recorded and tested. 3DBenchy has been in the public domain since
February 2025.

That file cannot be scored against as it is. Of its 225,706 triangles,
552 are collapsed to a line (two of their three corners are the same
point), and those leave it short of a closed solid, which the volume
measurement needs. So the reference is built from it by a short, exact
procedure: merge corners with bit-identical coordinates, drop the
triangles that then have two corners at the same vertex, and move the
mesh into the task's frame. There is no tolerance, no hole filling and
no remeshing, and no vertex moves relative to another, so the surface
is the official surface. The result is one watertight solid of 225,154
triangles.

The built mesh is committed as `reference/3DBenchy_canonical.stl`, so
everyone scores against the same file. To confirm that it is what the
official file produces:

```bash
uv run benchy-bench build-reference --check
```

[reference/README.md](reference/README.md) has the full account,
including the numbers and why a general mesh-repair tool was not used.

## Where results go

A sweep writes to two folders:

```text
results/<edition>/          small summaries, committed to this repository
    leaderboard.md          the table
    results.json            every run and every model's summary
    gallery.png             after `benchy-bench gallery`

runs/<edition>/             everything each run left behind, not committed
    <model slug>/
        run-01/
            result.json     score, turns, cost, how the run ended
            score.json      every measurement behind the index
            submission.png  four views of the scored mesh
            out/            what the model delivered: benchy.stl and source
            renders/        each picture the model asked for
            logs/           the full Inspect transcript (.eval)
```

`runs/` is ignored by git, because transcripts and meshes add up to
about 5 MB per run and nobody should have to download them to use the
benchmark. The run files of the published editions are kept in their
own repository,
[benchy-bench-runs](https://github.com/samkorn/benchy-bench-runs). To
get them, from this repository's root and before you have a `runs/`
folder of your own:

```bash
git clone https://github.com/samkorn/benchy-bench-runs.git runs
```

With the run files in place you can read any transcript in Inspect's
viewer:

```bash
uv run inspect view --log-dir runs/2026-11-30
```

You can also rebuild an edition's summaries from them (`report`,
`gallery`, `rescore`). Those commands stop with a message if the run
files are not there, so they never overwrite a leaderboard with an
empty one.

Field-by-field descriptions are in [docs/results.md](docs/results.md).

## Known limits

- **One object.** A model could do well here and badly on any other
  shape, or the reverse.
- **Edition 2026-11-30 has one run per model.** Two identical smoke runs
  differed by 7 points, so gaps of a few points in that table are not
  established. Use `--repeats`.
- **Edition 2026-11-30 ran with build123d broken** (task version 0.1.0).
  The sandbox installed build123d and CadQuery unpinned, they pulled in
  two versions of the same geometry kernel, and `import build123d`
  failed, although the task statement promised it. Every model ran
  under the same flaw; several tried build123d first and fell back to
  CadQuery. It is fixed in task version 0.2.0. Do not compare the two.
- **Edition 2026-12-01 is a single run**: DeepSeek V4 Pro, the model
  that delivered no mesh, tried again on the fixed sandbox. It used all
  30 turns without saving a mesh and scores 0 again.
- **The spending cap is in dollars**, so it binds on expensive models
  first.
- **Hosted models can change behind a name.** Each run records the
  model id, the provider it was pinned to and the date.
- **Costs are read from the OpenRouter key**, which posts usage a few
  seconds late, so a few cents can land on the next run in a sweep.
- **Docker sandboxes are supported by the harness but untested here.**
  Every run so far used Modal.

## Contributing, licence and credits

- [CONTRIBUTING.md](CONTRIBUTING.md) covers the development set-up,
  tests, code style and what to do when you change the task or scorer.
- [CHANGELOG.md](CHANGELOG.md) lists what changed between versions.
- The code is under the [MIT licence](LICENSE). To cite the benchmark,
  see [CITATION.cff](CITATION.cff).
- 3DBenchy was created by Creative Tools and released into the public
  domain in 2025. The reference is built from the project's official
  file; see [reference/README.md](reference/README.md).
- Built on [Inspect AI](https://inspect.aisi.org.uk/) and
  [inspect-sandboxes](https://pypi.org/project/inspect-sandboxes/).
