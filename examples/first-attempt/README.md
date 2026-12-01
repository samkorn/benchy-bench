# The first attempt

This is where benchy-bench started: a 3DBenchy modelled from memory with
build123d, by Claude Fable 5.2 working in a Claude Code session, before
there was a harness or a scorer. The question it raised (how close is
this, and how would other models do?) became the benchmark.

It is kept as a worked example of a submission, not as a benchmark
result. It was made without the task's budget, sandbox or tools, so its
score does not belong on a leaderboard. For reference, the current
scorer gives its mesh an index of 51.9.

| File | What it is |
|---|---|
| `benchy.py` | The model: builds the boat and exports STL and STEP |
| `render.py` | Draws the exported mesh from eight viewpoints |
| `compare.py` | The first comparison against the real Benchy, which the scorer grew out of |
| `out/` | The exported mesh, the renders and the comparison's figures |

It has its own environment, separate from the benchmark's. From this
folder, build the model:

```bash
uv run python benchy.py
```

Score the result with the benchmark's scorer, from the repository root:

```bash
uv run benchy-bench score examples/first-attempt/out/benchy.stl
```
