# How a mesh is scored

The scorer turns one mesh file into one number, the index: 0 for a
solid block the size of the Benchy, 100 for the Benchy itself. It lives
in [`benchy_bench/scoring.py`](../benchy_bench/scoring.py) and runs on
the host after a run has ended.

Score any mesh yourself:

```bash
uv run benchy-bench score path/to/benchy.stl
```

## What it is compared with

The reference is the official 3DBenchy file with its 552 collapsed
triangles removed, which makes it a watertight solid, placed in the
task's frame. Nothing else about it is changed.
[reference/README.md](../reference/README.md) describes the build and
how to check it.

## Steps

1. **Read the file.** Degenerate triangles are dropped and, if the mesh
   is inside out, it is flipped. A file that holds no triangles, or is
   over 300 MB, is invalid and scores 0.
2. **Seat it.** The mesh is translated so its stern-most point is at
   X = 0, it is centred on Y = 0 and its lowest point is at Z = 0. It
   is never scaled.
3. **Choose the pose** (see [Orientation](#orientation)).
4. **Measure** the three parts below against the reference.
5. **Combine** them into the index.

## The three parts

### Geometry (50%)

The mean of three measurements, each rescaled as described under
[Anchors](#anchors):

- **F-score at 1 mm.** 200,000 points are sampled on each surface.
  Precision is the share of the submission's points within 1 mm of the
  reference; recall is the share of the reference's points within 1 mm
  of the submission. The F-score is their harmonic mean.
- **Volume overlap.** Intersection over union of the two solids,
  computed with an exact boolean when the submission is watertight and
  by sampling a 0.75 mm grid when it is not.
- **Chamfer distance.** The mean distance from each surface to the
  other, averaged over both directions, in millimetres.

### Silhouette (20%)

The outline of the mesh seen from the side, the top and the front, at
0.1 mm per pixel. The score is the intersection over union of each
outline with the reference's, averaged over the three views.

### Regions (30%)

The F-score at 1 mm again, but computed separately inside seven boxes
fixed in the reference's frame, then averaged:

| Region | X (mm) | Half-width in Y (mm) | Z (mm) |
|---|---|---|---|
| Chimney | 20 to 30.5 | 5.5 | above 38 |
| Roof | 18 to 45 | any | above 31 |
| Bridge | 20 to 43.5 | 12.5 | 9 to 31 |
| Cargo box | 10.5 to 21 | 8 | 8 to 31 |
| Bow | beyond 43.5 | any | any |
| Stern | before 10.5 | any | any |
| Hull | everything else | | |

A point belongs to the first region in this order that contains it.
Because the boxes do not move, a feature built in the wrong place
scores as missing where it belongs and as surplus where it sits. This
part exists so that small features count: a boat with no chimney loses
little overall surface, but loses a seventh of this part.

## Anchors

Raw measurements are not comparable with each other, and a shapeless
block already scores well on some of them. So each one is rescaled
between two fixed points:

- **0** is what a solid block with the Benchy's bounding box measures.
- **1** is what the Benchy itself measures.

Anything worse than the block is clamped to 0. The block's raw values
are stored in `reference/anchors.json`:

| Measurement | The block's value |
|---|---|
| F-score at 1 mm | 0.092 |
| Volume overlap | 0.174 |
| Chamfer distance | 7.46 mm |
| Silhouette overlap | 0.629 |
| Region F-score | 0.085 |

## The index

```text
index = 100 × (0.5 × geometry + 0.2 × silhouette + 0.3 × regions)
```

For a feel of the scale: the Benchy's convex hull, which has the right
outline and none of the detail, scores 39.6.

## Orientation

The task statement fixes the pose: bow along +X, up along +Z. A mesh is
scored in the pose it was submitted in. If one of the other 23
axis-aligned poses looks like a better fit on a quick distance check,
up to three of them are scored in full as well, and one replaces the
submitted pose only when its index is more than 1 point higher.

So turning can rescue a good boat that faces the wrong way, and can
never lower a score. A run scored this way is marked on the leaderboard,
and `score.json` records the index in every pose that was tried.

## Problems that do not zero the score

These are recorded under `problems` in `score.json` and scored anyway:

- The mesh is not watertight (volume overlap falls back to the grid).
- The mesh has more than one separate body.
- The mesh was scored in a turned pose.

## The best-fit diagnostic

Beside the index, the scorer reports a `best_fit` index: the same
measurements after the mesh has been nudged onto the reference by rigid
ICP (rotation and translation only, no scaling). A large gap between
the two says the shape is better than its placement. It is a
diagnostic and never the headline number.

## Several runs

With `--repeats`, each run is scored on its own. A model's index is the
mean over its scored runs, reported with the sample standard deviation
and the lowest and highest run. A run that delivers no mesh counts
as 0. A run that failed for a reason outside the model's control, such
as a provider error, has no score and is left out of the mean; the
leaderboard lists it separately.

## What the index does not capture

- **Surface quality.** Two meshes with the same shape and very
  different triangle quality score the same.
- **The source.** A parametric model and a hand-placed pile of
  triangles score the same.
- **Fine detail below 1 mm**, such as the lettering on the stern.
- **Whether it would print.**

## Changing the scorer

Bump `SCORER_VERSION` in `scoring.py` for any change that can move an
index, then bring existing editions up to date without running a model:

```bash
uv run benchy-bench rescore --edition 2026-11-30
```

This needs the edition's run files in `runs/`. Each run keeps its
earlier index under `index_history`.
