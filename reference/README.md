# The reference mesh

Every score is a comparison with the real 3DBenchy, so this folder is
the most important data in the benchmark. It holds three files:

| File | What it is |
|---|---|
| `3DBenchy.stl` | The official 3DBenchy file, unmodified |
| `3DBenchy_canonical.stl` | The mesh submissions are compared with, built from the official file |
| `anchors.json` | The index's zero point for each part |

## The official file

`3DBenchy.stl` is `Single-part/3DBenchy.stl` from the 3DBenchy
project's own repository, <https://github.com/CreativeTools/3DBenchy>,
at commit `b542785f9642ab39db8a778a0ccc934b3ebd829a`. It is 11,285,384
bytes, with SHA-256
`6ab57f1c3f8e86bc3cbd302c6fa6270acf06277c6335454e922419c25d42e97e`.
It has not been edited, converted or re-saved.

3DBenchy was designed by Creative Tools. In February 2025 its owner,
NTI Group, released it into the public domain, so it may be copied and
redistributed freely. The project's home is <https://www.3dbenchy.com/>.

The file is kept in the repository, not downloaded during set-up, so
that every score is measured against the same bytes for as long as the
repository exists, with no dependence on a link.

## Why the official file is not scored against directly

An STL file is a list of triangles, each with its own three corners. It
says nothing about which triangles share a corner or an edge, and it
does not have to describe a closed shape. The official file has 225,706
triangles, and two things about it get in the way of scoring:

- **552 of its triangles are collapsed.** Two of their three corners
  are at the same point, so they are a line with no area. They
  contribute nothing to the surface.
- **Because of them, it is not a closed solid.** In a closed surface
  every edge is shared by exactly two triangles. In the official file
  502 edges are shared by more than two. The exact volume overlap used
  in the index requires a closed solid.

## What the build does

`benchy_bench/reference.py` turns the official file into
`3DBenchy_canonical.stl` in three steps:

1. **Merge identical corners.** The file's 677,118 corners (three per
   triangle) are reduced to 112,569 vertices by merging corners whose
   coordinates are bit-for-bit identical. There is no distance
   tolerance: two corners are merged only if the file stores exactly
   the same three numbers for both.
2. **Drop collapsed triangles.** A triangle that now has two corners at
   the same vertex is removed. That is exactly the 552 described above,
   leaving 225,154.
3. **Move it into the task's frame.** The mesh is translated so that
   the stern is at X = 0, the centreline is on Y = 0 and the bottom is
   on Z = 0, with the bow along +X, as the task statement specifies.
   The official file already has its bow along +X, so this is a
   translation only. (Had it pointed the other way, the build would
   negate X and Y, which is an exact half turn.) Nothing is scaled.

No vertex moves relative to any other, and no triangle with area is
removed, so the surface is exactly the official surface. The result is
one watertight body of 15,550.53 mm³, 60.00 × 31.00 × 48.00 mm.

Eleven zero-area triangles are deliberately kept. Their three corners
are distinct points on one line, so they are not collapsed in the sense
above, and the surface needs them: removing them leaves 29 edges with
only one triangle, which is an unclosed surface.

## Why this and not a repair tool

General mesh-repair tools (hole filling, remeshing, vertex welding
within a distance) change geometry, depend on tolerances and can differ
between versions. None of that is needed here, because the official
mesh has no holes and no gaps: its only defect is the collapsed
triangles, and removing them is a rule with one possible outcome. The
build uses trimesh to read and write STL and numpy for the two steps
above, and it stops with an error if the result is not the expected
solid (vertex count, triangle count, closed, consistently wound, one
body).

## Checking it yourself

Confirm that the committed reference is what the official file
produces:

```bash
uv run benchy-bench build-reference --check
```

Rebuild it:

```bash
uv run benchy-bench build-reference
```

The check compares triangle by triangle and allows 0.00001 mm, because
an STL file stores positions as 32-bit numbers. The tests in
`tests/test_reference.py` run the same check, and also confirm the
official file's checksum, on every push.

As an independent cross-check, the copy of 3DBenchy that ships with the
Bambu Studio slicer is the same mesh with the same 552 triangles
removed: the same 112,569 vertices and 225,154 triangles, with every
vertex within 0.000016 mm of the reference built here. (The first
edition was originally scored against that copy.)

## The anchors

`anchors.json` holds what a solid block the size of the Benchy measures
on each part of the index. Those values are the index's zero. They are
produced by:

```bash
uv run benchy-bench score --calibrate
```

Regenerate them only if the reference or the measurements change, and
bump `SCORER_VERSION` when you do.
