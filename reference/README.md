# The reference mesh

| File | What it is |
|---|---|
| `3DBenchy.stl` | The 3DBenchy, exactly as obtained |
| `3DBenchy_canonical.stl` | The same mesh moved into the task's frame |
| `anchors.json` | The index's zero point for each part |

## Where the mesh came from

`3DBenchy.stl` is the copy of 3DBenchy that ships with the Bambu Studio
slicer. It is 11,257,784 bytes, with SHA-256
`bda2c80f10195078cbca11753584087341ec13d530ac9282482bcebf6de9c59b`.

3DBenchy was designed by Creative Tools. In February 2025 its owner,
NTI Group, released it into the public domain, so it may be copied and
redistributed freely. The project's home is <https://www.3dbenchy.com/>.

## How it relates to the official file

The project's own repository holds `Single-part/3DBenchy.stl`
(<https://github.com/CreativeTools/3DBenchy>, commit `b542785`,
11,285,384 bytes, SHA-256
`6ab57f1c3f8e86bc3cbd302c6fa6270acf06277c6335454e922419c25d42e97e`).
The copy here is that mesh, cleaned up. Compared on 2026-12-01:

- **Same shape.** Both files have the same 112,569 vertices. Once the
  official file is turned half a turn about Z (the two face opposite
  ways), every vertex lies within 0.000015 mm of its counterpart.
- **552 fewer triangles.** The official file has 563 triangles with no
  area and 9 duplicated ones. They add no surface, but they leave 502
  edges shared by more than two triangles, so the official file is not
  a watertight solid. This copy has 11 zero-area triangles, no
  duplicates and no such edges, and is watertight.

The cleaned copy is used because the scorer needs a proper solid for
exact volume overlap, and the cleaning changes nothing a score could
see.

## The task's frame

`3DBenchy_canonical.stl` is derived from the file above by
`build_canonical_reference` in `benchy_bench/scoring.py`: the mesh is
moved so that the stern is at X = 0, the centreline is on Y = 0 and the
bottom is on Z = 0, and turned so that the bow points along +X. Nothing
is scaled. This is the frame the task statement asks models to use.

## The anchors

`anchors.json` holds what a solid block the size of the Benchy measures
on each part of the index. Those values are the index's zero. They are
produced by:

```bash
uv run benchy-bench score --calibrate
```

Regenerate them only if the reference or the measurements change, and
bump `SCORER_VERSION` when you do.
