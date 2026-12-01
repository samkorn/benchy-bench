# The task

Everything a model is told, what it can do, and why the task is shaped
the way it is. The source of truth is
[`benchy_bench/task.py`](../benchy_bench/task.py); if this page and the
code disagree, the code is right.

## What the model is told

The system prompt:

> You are a CAD engineer working alone in a Linux sandbox that has no
> internet access. You work by calling tools. Think carefully about
> geometry and check your work before you finish.

The task statement, sent as the first user message:

```text
Build a CAD model of the 3DBenchy, the well-known 3D-printing benchmark
tugboat, from memory, as faithfully as you can.

How it is judged
Your mesh is compared geometrically with the real 3DBenchy: overall
surface distance, volume overlap, silhouettes from the side, top and
front, and how well each part (hull, bow, stern, deck fittings, bridge,
roof, chimney) matches in shape, size and position. True dimensions
matter: your model is not rescaled before it is compared.

Rules
- There is no internet and no Benchy file anywhere in the sandbox. Build
  the geometry yourself, in code.
- Use any installed CAD tool: build123d or CadQuery (Python, OpenCascade
  kernel), or OpenSCAD (`openscad -o out.stl in.scad`). numpy, scipy,
  trimesh, shapely and manifold3d are installed too.
- Units are millimetres, at the real Benchy's size.
- Orientation: +X points to the bow, +Z is up, the hull bottom sits on
  Z = 0, the stern-most point is at X = 0, and the boat is centred on
  Y = 0.
- Deliverables, both in /home/agent/out/:
  - benchy.stl: the final mesh, one watertight solid.
  - the source that generates it, as model.py or model.scad.

Tools
- bash and python run in the sandbox. The working directory is
  /home/agent and each call times out after 5 minutes.
- render shows you four views of an STL file from the sandbox, with its
  measurements, so you can look at your work.
- submit ends the task.

Budget
You have at most 30 turns (a turn is one response from you, which may
call tools), 150 minutes, and a fixed spending allowance for your own
inference. You will be told when any of them is running low. Whatever is
at /home/agent/out/benchy.stl when you submit or run out is what gets
scored, so save a valid benchy.stl early and overwrite it as you improve
the model.
```

A text-only model gets a different line for `render`: it reports the
mesh's measurements and says that images cannot be shown.

## Tools

| Tool | Runs | What it does |
|---|---|---|
| `bash` | In the sandbox | Any shell command, 5-minute limit |
| `python` | In the sandbox | A Python script, 5-minute limit |
| `render` | On the host | Copies an STL out of the sandbox and returns four labelled views and the mesh's measurements |
| `submit` | Nowhere | Ends the run |

## The sandbox

Defined in [`sandbox/`](../sandbox/): Python 3.12 on Debian, with
build123d, CadQuery, OpenSCAD, numpy, scipy, trimesh, shapely,
manifold3d and numpy-stl. It has 2 CPUs, 4 GB of memory and no network.
Files persist between tool calls for the length of the run, and the
sandbox is destroyed afterwards.

## The loop

One loop serves every model: send the conversation, run whatever tools
the model called, repeat. It ends when the model calls `submit` or a
budget runs out. Between turns the harness adds a short note when
something needs saying: turns are running low, 70% of the spending
allowance is gone, the last response was cut off, or the model replied
without calling a tool.

## Budget

| Limit | Value |
|---|---|
| Turns | 30 |
| Working time | 150 minutes |
| Tokens | 5 million |
| Inference spend | $10 |

Whichever runs out first ends the run, and the mesh on disk at that
moment is scored. A run that leaves no mesh scores 0.

## Design choices

- **From memory.** The point is what the model knows about a famous
  object's shape, so there is no internet and no reference file. The
  image build fails if any file with "benchy" in its name is present,
  and `check-sandbox` confirms the network is off.
- **Real CAD tools, model's choice.** Three tools with different styles
  are installed so that no model is forced into a tool it handles
  badly. The image build proves each one works.
- **One plain loop, no per-model tuning.** No model gets its own
  prompt, scaffold or retry logic. Differences in the result should
  come from the model.
- **Highest reasoning effort, pinned provider.** Each model is asked
  for the most reasoning it offers, and is pinned to one provider with
  fallbacks off, so a run is not silently served by a different host
  or a quantised copy.
- **The renderer is on the host.** Every model sees pictures drawn by
  the same code, and a model cannot be helped or hurt by what graphics
  libraries happen to work inside the sandbox.
- **Feedback is visual, not numeric.** A model can look at its own work
  as often as it likes, but it is never shown its score or the
  reference.
- **Whatever is on disk is scored.** There is no penalty for running
  out of turns beyond having had fewer of them. The task statement says
  so, and tells the model to save early.
- **Size and pose are part of the task.** The mesh is never rescaled,
  and the statement fixes the orientation. See
  [scoring.md](scoring.md) for how a mesh in the wrong pose is handled.
- **A dollar cap as well as a turn cap.** It keeps a sweep's worst case
  bounded. Its drawback is that it binds on expensive models first; in
  the first edition one model came within $1.10 of it.
- **Text-only models take part.** They get measurements instead of
  pictures, which is a real handicap, and the lineup marks them.

## Versions

`TASK_VERSION` in `task.py` changes whenever the statement, the tools,
the budget or the sandbox image changes. Each run records it. Scores
from different task versions should not be compared.

| Version | What changed |
|---|---|
| 0.1.0 | First edition. build123d could not be imported in the sandbox |
| 0.2.0 | Sandbox packages pinned; build123d works |
