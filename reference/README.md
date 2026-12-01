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

This copy is not byte-for-byte the file in the project's own repository
(`Single-part/3DBenchy.stl` in
<https://github.com/CreativeTools/3DBenchy>, 11,285,384 bytes): the
slicer's copy is 27,600 bytes shorter, which is 552 fewer triangles out
of about 225,000. The two have not been compared geometrically. Moving
the benchmark to the official file would mean recalibrating the anchors
and scoring every edition again.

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
