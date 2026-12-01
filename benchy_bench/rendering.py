"""Render a mesh from four fixed viewpoints into one labelled image.

Runs on the host, never in the sandbox: the same renderer draws every
model's work, and the only thing it takes from a sandbox is a mesh file.
The picture and the measurements printed here are what a model sees when
it calls the `render` tool, so changing either changes the task.

Usage:
    benchy-bench render MESH.stl OUT.png
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh

IMAGE_SIZE = (1400, 1050)
MESH_COLOR = '#9fb4c7'

# Label, direction from the model to the camera, and the camera's up.
VIEWS = (
    ("Bow and port side, from above  (camera at +X +Y +Z)",
     (1.0, 0.9, 0.6), (0, 0, 1)),
    ("Stern and starboard side, from above  (camera at -X -Y +Z)",
     (-1.0, -0.9, 0.6), (0, 0, 1)),
    ("Port side  (camera on +Y; +X is to the left, +Z is up)",
     (0.0, 1.0, 0.0), (0, 0, 1)),
    ("Top  (camera on +Z; +X is up the page, +Y is to the left)",
     (0.0, 0.0, 1.0), (1, 0, 0))
)


def main(argv: list[str] | None = None) -> None:
    """Draw the four standard views of a mesh and print its measurements."""
    parser = argparse.ArgumentParser(
        prog='benchy-bench render',
        description=main.__doc__
    )
    parser.add_argument('mesh', type=Path, help="mesh file to draw")
    parser.add_argument('image', type=Path, help="PNG file to write")
    args = parser.parse_args(argv)
    facts = render_views(args.mesh, args.image)
    print(json.dumps(facts))


def render_views(mesh_path: Path, image_path: Path) -> dict:
    """Draw the four views and return the mesh's basic measurements.

    Raises:
        ValueError: If the file holds no triangles.
    """
    mesh = trimesh.load(mesh_path, force='mesh', process=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("the file holds no triangles")
    surface = pv.wrap(mesh)
    centre = mesh.bounds.mean(axis=0)
    reach = float(np.linalg.norm(mesh.extents)) * 3.0

    plotter = pv.Plotter(
        off_screen=True,
        shape=(2, 2),
        window_size=IMAGE_SIZE,
        border=True,
        border_color='#c3c2b7'
    )
    for number, (label, direction, up) in enumerate(VIEWS):
        plotter.subplot(number // 2, number % 2)
        plotter.set_background('white')
        plotter.add_mesh(
            surface,
            color=MESH_COLOR,
            smooth_shading=True,
            split_sharp_edges=True,
            feature_angle=35,
            specular=0.2
        )
        plotter.add_text(label, font_size=9, color='#0b0b0b')
        eye = centre + reach * np.asarray(direction)
        plotter.camera_position = (tuple(eye), tuple(centre), up)
        plotter.camera.parallel_projection = True
        plotter.reset_camera()
        plotter.camera.zoom(1.15)
    plotter.screenshot(str(image_path))
    plotter.close()
    return mesh_facts(mesh)


def mesh_facts(mesh: trimesh.Trimesh) -> dict:
    """Where the mesh sits, how big it is and whether it is one solid."""
    watertight = bool(mesh.is_watertight)
    low, high = np.round(mesh.bounds, 2).tolist()
    return {
        'x_range_mm': [low[0], high[0]],
        'y_range_mm': [low[1], high[1]],
        'z_range_mm': [low[2], high[2]],
        'size_mm': np.round(mesh.extents, 2).tolist(),
        'triangles': int(len(mesh.faces)),
        'watertight': watertight,
        'separate_bodies': int(mesh.body_count),
        'volume_mm3': round(float(mesh.volume), 1) if watertight else None
    }


if __name__ == '__main__':
    main()
