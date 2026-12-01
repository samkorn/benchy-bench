"""Draw where a submission and the reference disagree, and by how much.

Top row: the submission, coloured by its signed distance to the real
Benchy. Bottom row: the real Benchy, coloured by its signed distance to
the submission. The submission is seated and posed exactly as the scorer
does it, so the picture shows what was scored.

Usage:
    benchy-bench heatmap SUBMISSION.stl OUT.png --title "Model name"
"""

import argparse
from pathlib import Path

import pyvista as pv
import trimesh
from matplotlib.colors import LinearSegmentedColormap

from benchy_bench.scoring import (
    as_pyvista,
    best_orientation,
    load_anchors,
    load_reference,
    load_submission,
    signed_distance,
)

LIMIT_MM = 3.0
IMAGE_SIZE = (2000, 1640)
FOCUS = (30.0, 0.0, 20.0)
EYES = ((120.0, 110.0, 75.0), (-90.0, -110.0, 75.0))
INK = '#0b0b0b'

# Blue is inside the other surface, red is outside it, grey is a match.
DIVERGING = LinearSegmentedColormap.from_list(
    'inside_outside',
    ['#184f95', '#2a78d6', '#f0efec', '#e34948', '#a32626']
)


def main(argv: list[str] | None = None) -> None:
    """Draw where a mesh and the reference 3DBenchy disagree."""
    parser = argparse.ArgumentParser(
        prog='benchy-bench heatmap',
        description=main.__doc__
    )
    parser.add_argument('mesh', type=Path, help="mesh file to compare")
    parser.add_argument('image', type=Path, help="PNG file to write")
    parser.add_argument(
        '--title',
        help="name shown on the picture (default: the mesh's file name)"
    )
    args = parser.parse_args(argv)
    render_heatmap(args.mesh, args.image, args.title or args.mesh.stem)
    print(f"Wrote {args.image}")


def render_heatmap(mesh_path: Path, image_path: Path, title: str) -> None:
    """Write the two-row deviation picture for one mesh."""
    ref = load_reference()
    submission, _, _ = best_orientation(
        load_submission(mesh_path),
        ref,
        load_anchors()
    )
    rows = (
        (submission, ref, f"{title}: red is surplus, blue is sunk in"),
        (ref, submission, "Real Benchy: red is material the model lacks")
    )
    plotter = pv.Plotter(
        off_screen=True,
        shape=(2, 2),
        window_size=IMAGE_SIZE,
        border=False
    )
    for row, (shown, other, label) in enumerate(rows):
        fine = finely_meshed(shown)
        fine['gap'] = signed_distance(fine.points, other)
        for column, eye in enumerate(EYES):
            plotter.subplot(row, column)
            plotter.set_background('white')
            plotter.add_mesh(
                fine,
                scalars='gap',
                cmap=DIVERGING,
                clim=(-LIMIT_MM, LIMIT_MM),
                smooth_shading=False,
                show_scalar_bar=False
            )
            if column == 0:
                plotter.add_text(label, font_size=13, color=INK)
            plotter.camera_position = (eye, FOCUS, (0, 0, 1))
            plotter.camera.parallel_projection = True
            plotter.reset_camera()
            plotter.camera.zoom(1.3)
            if (row, column) == (0, 1):
                plotter.add_scalar_bar(
                    title="Gap (mm)",
                    color=INK,
                    vertical=True,
                    position_x=0.88,
                    position_y=0.3,
                    height=0.5,
                    width=0.06,
                    n_labels=7,
                    fmt='%.0f'
                )
    plotter.screenshot(str(image_path))
    plotter.close()


def finely_meshed(mesh: trimesh.Trimesh) -> pv.PolyData:
    """Split big triangles so vertex colours resolve small features."""
    vertices, faces = trimesh.remesh.subdivide_to_size(
        mesh.vertices,
        mesh.faces,
        max_edge=0.6
    )
    return as_pyvista(trimesh.Trimesh(vertices, faces, process=False))


if __name__ == '__main__':
    main()
