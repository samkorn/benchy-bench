"""Build the scoring reference from the official 3DBenchy file.

`reference/3DBenchy.stl` is the official single-part file, unmodified.
It cannot be scored against as it is: it is a list of loose triangles,
552 of them collapsed to a line, and it is not a watertight solid. This
module turns it into `reference/3DBenchy_canonical.stl`, the mesh every
submission is compared with, in three exact steps:

1. Merge corners that have bit-identical coordinates into one vertex.
2. Drop every triangle that now has two corners at the same vertex.
3. Move the mesh into the task's frame: bow along +X, stern at X = 0,
   centred on Y = 0, bottom on Z = 0.

No step uses a tolerance, moves a vertex relative to another, or
changes the surface, so anyone who runs it gets the same mesh. The
result is committed, and `--check` confirms that the committed file is
what the official file produces.

Usage:
    benchy-bench build-reference
    benchy-bench build-reference --check
"""

import argparse
import hashlib
import sys

import numpy as np
import trimesh

from benchy_bench.config import REFERENCE_DIR

OFFICIAL_PATH = REFERENCE_DIR / '3DBenchy.stl'
REF_PATH = REFERENCE_DIR / '3DBenchy_canonical.stl'

# The official file: Single-part/3DBenchy.stl at commit b542785 of
# https://github.com/CreativeTools/3DBenchy.
OFFICIAL_SHA256 = (
    '6ab57f1c3f8e86bc3cbd302c6fa6270acf06277c6335454e922419c25d42e97e'
)
# What the clean-up must produce. A different count means the official
# file or the procedure changed, and every score with it.
EXPECTED_VERTICES = 112_569
EXPECTED_FACES = 225_154
COLLAPSED_FACES = 552
END_FRACTION = 0.15
# An STL file stores positions as 32-bit numbers, which at this size
# resolve about 0.000004 mm.
CHECK_TOLERANCE_MM = 1e-5


def main(argv: list[str] | None = None) -> None:
    """Build the scoring reference from the official 3DBenchy file."""
    parser = argparse.ArgumentParser(
        prog='benchy-bench build-reference',
        description=main.__doc__
    )
    parser.add_argument(
        '--check',
        action='store_true',
        help="do not write; confirm the committed reference matches"
    )
    args = parser.parse_args(argv)
    mesh = build_reference()
    if args.check:
        problem = difference_from_committed(mesh)
        if problem:
            print(f"The committed reference does not match: {problem}")
            sys.exit(1)
        print(f"{REF_PATH.name} is what the official file produces.")
        return
    mesh.export(REF_PATH)
    summary = (
        f"Wrote {REF_PATH.name}: {len(mesh.vertices)} vertices, "
        f"{len(mesh.faces)} triangles, volume {mesh.volume:.2f} mm3"
    )
    print(summary)


def build_reference() -> trimesh.Trimesh:
    """The official mesh, cleaned into a solid and put in the task frame.

    Raises:
        ValueError: If the official file is not the expected one, or the
            result is not the solid it should be.
    """
    confirm_official_file()
    loose = trimesh.load(OFFICIAL_PATH, force='mesh', process=False)
    vertices, faces = clean(np.asarray(loose.vertices), np.asarray(loose.faces))
    mesh = trimesh.Trimesh(to_task_frame(vertices), faces, process=False)
    confirm_solid(mesh)
    return mesh


def confirm_official_file() -> None:
    """Check the official file's checksum before building from it."""
    digest = hashlib.sha256(OFFICIAL_PATH.read_bytes()).hexdigest()
    if digest != OFFICIAL_SHA256:
        message = (
            f"{OFFICIAL_PATH.name} is not the official file this "
            f"benchmark is built on (SHA-256 {digest})"
        )
        raise ValueError(message)


# --- Clean-up ------------------------------------------------------------

def clean(
    corners: np.ndarray,
    faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Merge identical corners and drop collapsed triangles.

    An STL file stores three corners per triangle and nothing about
    which corners are shared. Corners with bit-identical coordinates are
    the same point of the model, so they are merged, with no tolerance.
    A triangle that then has two corners at one vertex has no area and
    no interior; it is dropped.

    Triangles whose three corners are distinct but lie on one line are
    kept. They also have no area, but the surface is not closed without
    them.

    Args:
        corners: One row of XYZ per triangle corner, as read.
        faces: Rows of three indices into `corners`.

    Returns:
        The merged vertices and the faces that survive, in file order.
    """
    vertices, merged = np.unique(corners, axis=0, return_inverse=True)
    faces = merged.reshape(-1)[faces]
    collapsed = (
        (faces[:, 0] == faces[:, 1])
        | (faces[:, 1] == faces[:, 2])
        | (faces[:, 0] == faces[:, 2])
    )
    return vertices, faces[~collapsed]


def to_task_frame(vertices: np.ndarray) -> np.ndarray:
    """Seat the vertices in the task's frame without distorting them.

    The bow is the tall end: of the two ends of the hull, it is the one
    whose outer 15 percent of length reaches higher. If it points along
    -X, X and Y are negated, which is an exact half turn about Z. The
    mesh is then translated so the stern is at X = 0, the centreline is
    on Y = 0 and the bottom is on Z = 0.
    """
    placed = np.array(vertices, dtype=np.float64)
    low, high = placed.min(axis=0), placed.max(axis=0)
    length = high[0] - low[0]
    aft = placed[placed[:, 0] < low[0] + END_FRACTION * length]
    fore = placed[placed[:, 0] > high[0] - END_FRACTION * length]
    if aft[:, 2].max() > fore[:, 2].max():
        placed[:, :2] *= -1.0
        low, high = placed.min(axis=0), placed.max(axis=0)
    return placed - [low[0], (low[1] + high[1]) / 2, low[2]]


def confirm_solid(mesh: trimesh.Trimesh) -> None:
    """Check the cleaned mesh is the single closed solid it should be."""
    checks = (
        (len(mesh.vertices) == EXPECTED_VERTICES, "vertex count changed"),
        (len(mesh.faces) == EXPECTED_FACES, "triangle count changed"),
        (mesh.is_watertight, "the surface is not closed"),
        (mesh.is_winding_consistent, "triangles face inconsistent ways"),
        (mesh.body_count == 1, "the mesh is not one body"),
        (mesh.volume > 0, "the mesh is inside out")
    )
    failed = [problem for passed, problem in checks if not passed]
    if failed:
        raise ValueError(f"the cleaned reference is wrong: {'; '.join(failed)}")


# --- Checking ------------------------------------------------------------

def difference_from_committed(mesh: trimesh.Trimesh) -> str | None:
    """How a freshly built reference differs from the file on disk.

    Returns None when they agree: the same triangles in the same order,
    with every corner within 0.00001 mm of where it was built (the file
    stores positions as 32-bit numbers, so it is not bit-for-bit what
    was built).
    """
    if not REF_PATH.exists():
        return f"{REF_PATH.name} does not exist"
    committed = trimesh.load(REF_PATH, force='mesh', process=False)
    if len(committed.faces) != len(mesh.faces):
        return f"it has {len(committed.faces)} triangles, not {len(mesh.faces)}"
    gap = float(np.abs(mesh.triangles - committed.triangles).max())
    if gap > CHECK_TOLERANCE_MM:
        return f"a triangle corner is {gap:.6f} mm from where it should be"
    return None


if __name__ == '__main__':
    main()
