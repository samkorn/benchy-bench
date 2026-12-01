"""Prove that every tool the task statement promises works in this image.

Runs while the image is built, so a broken tool fails the build, and
again inside a live sandbox with networking off. Each CAD tool builds
the same small part, a block with a hole through it, writes it as STL
and reads it back.

Usage:
    python check_tools.py
"""

import math
import subprocess
import sys
import tempfile
import traceback
from importlib.metadata import version
from pathlib import Path

BLOCK_MM = (20.0, 12.0, 8.0)
HOLE_RADIUS_MM = 3.0
VOLUME_TOLERANCE = 0.02

SCAD_SOURCE = """\
difference() {
    cube([20, 12, 8], center = true);
    cylinder(r = 3, h = 10, center = true, $fn = 96);
}
"""


def main() -> None:
    """Run every check, report each one, and exit 1 if any failed."""
    checks = (
        ('build123d', check_build123d),
        ('cadquery', check_cadquery),
        ('openscad', check_openscad),
        ('numpy', check_numpy),
        ('scipy', check_scipy),
        ('trimesh', check_trimesh),
        ('shapely', check_shapely),
        ('manifold3d', check_manifold3d),
        ('numpy-stl', check_numpy_stl)
    )
    failed = []
    with tempfile.TemporaryDirectory() as folder:
        for name, check in checks:
            try:
                detail = check(Path(folder))
                print(f"ok      {name:11s} {detail}", flush=True)
            except Exception:
                failed.append(name)
                print(f"FAILED  {name}", flush=True)
                traceback.print_exc()
    if failed:
        print(f"Broken tools: {', '.join(failed)}")
        sys.exit(1)
    print("Every tool works.")


# --- CAD tools -----------------------------------------------------------

def check_build123d(folder: Path) -> str:
    """Build the part with build123d and export it."""
    from build123d import Box, Cylinder, export_stl

    part = Box(*BLOCK_MM) - Cylinder(HOLE_RADIUS_MM, BLOCK_MM[2])
    path = folder / 'build123d.stl'
    export_stl(part, str(path))
    return f"{version('build123d')}, {confirm_part(path)}"


def check_cadquery(folder: Path) -> str:
    """Build the part with CadQuery and export it."""
    import cadquery

    part = cadquery.Workplane('XY') \
        .box(*BLOCK_MM) \
        .faces('>Z') \
        .workplane() \
        .hole(2 * HOLE_RADIUS_MM)
    path = folder / 'cadquery.stl'
    cadquery.exporters.export(part, str(path))
    return f"{version('cadquery')}, {confirm_part(path)}"


def check_openscad(folder: Path) -> str:
    """Build the part with the OpenSCAD command line."""
    source, path = folder / 'part.scad', folder / 'openscad.stl'
    source.write_text(SCAD_SOURCE)
    subprocess.run(
        ['openscad', '-o', str(path), str(source)],
        check=True,
        capture_output=True,
        timeout=300
    )
    release = subprocess.run(
        ['openscad', '--version'],
        capture_output=True,
        text=True,
        timeout=60
    )
    name = (release.stdout + release.stderr).strip().split()[-1]
    return f"{name}, {confirm_part(path)}"


def confirm_part(path: Path) -> str:
    """Read an STL back and check it is the block with the hole."""
    import trimesh

    mesh = trimesh.load(path, force='mesh')
    hole = math.pi * HOLE_RADIUS_MM**2 * BLOCK_MM[2]
    expected = math.prod(BLOCK_MM) - hole
    if not mesh.is_watertight:
        raise ValueError(f"{path.name} is not watertight")
    if abs(mesh.volume - expected) > VOLUME_TOLERANCE * expected:
        message = (
            f"{path.name} has volume {mesh.volume:.1f} mm3, "
            f"expected about {expected:.1f}"
        )
        raise ValueError(message)
    return f"part volume {mesh.volume:.0f} mm3"


# --- Libraries -----------------------------------------------------------

def check_numpy(folder: Path) -> str:
    """Import numpy and do one calculation."""
    import numpy

    assert numpy.linalg.det(numpy.eye(3)) == 1.0, "numpy gave a wrong answer"
    return version('numpy')


def check_scipy(folder: Path) -> str:
    """Import scipy and make one nearest-neighbour query."""
    from scipy.spatial import cKDTree

    gap, _ = cKDTree([[0.0, 0.0, 0.0]]).query([[3.0, 4.0, 0.0]])
    assert abs(gap[0] - 5.0) < 1e-9, "scipy gave a wrong answer"
    return version('scipy')


def check_trimesh(folder: Path) -> str:
    """Import trimesh and make a box."""
    import trimesh

    box = trimesh.creation.box(extents=BLOCK_MM)
    assert box.is_watertight, "trimesh made a leaky box"
    return version('trimesh')


def check_shapely(folder: Path) -> str:
    """Import shapely and measure a rectangle."""
    from shapely.geometry import box

    assert box(0, 0, 2, 3).area == 6.0, "shapely gave a wrong answer"
    return version('shapely')


def check_manifold3d(folder: Path) -> str:
    """Import manifold3d and measure a cube."""
    import manifold3d

    cube = manifold3d.Manifold.cube([2.0, 2.0, 2.0])
    assert abs(cube.volume() - 8.0) < 1e-6, "manifold3d gave a wrong answer"
    return version('manifold3d')


def check_numpy_stl(folder: Path) -> str:
    """Import numpy-stl."""
    from stl import mesh

    assert hasattr(mesh, 'Mesh'), "numpy-stl has no Mesh class"
    return version('numpy-stl')


if __name__ == '__main__':
    main()
