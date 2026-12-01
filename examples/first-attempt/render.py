"""Render the exported STL from a handful of fixed viewpoints."""

from pathlib import Path

import pyvista as pv

OUT_DIR = Path(__file__).parent / 'out'
FOCUS = (30.0, 0.0, 20.0)

# Camera positions relative to the focus point, with the up direction.
VIEWS = {
    'bow_port': ((90, 80, 55), (0, 0, 1)),
    'stern_starboard': ((-90, -80, 55), (0, 0, 1)),
    'side': ((0, 150, 0), (0, 0, 1)),
    'top': ((-25, 30, 150), (1, 0, 0)),
    'stern': ((-150, 0, 10), (0, 0, 1)),
    'bow': ((150, 0, 10), (0, 0, 1)),
    'bottom': ((-30, 45, -130), (1, 0, 0)),
    'cabin': ((35, 75, 30), (0, 0, 1))
}


def main() -> None:
    mesh = pv.read(str(OUT_DIR / 'benchy.stl'))
    for name, (offset, up) in VIEWS.items():
        render_view(mesh, name, offset, up)
    print(f"Wrote {len(VIEWS)} renders to {OUT_DIR}")


def render_view(
    mesh: pv.PolyData,
    name: str,
    offset: tuple[float, float, float],
    up: tuple[float, float, float]
) -> None:
    plotter = pv.Plotter(off_screen=True, window_size=(1100, 850))
    plotter.set_background('white')
    plotter.add_mesh(
        mesh,
        color='#f28c28',
        smooth_shading=True,
        split_sharp_edges=True,
        feature_angle=35,
        specular=0.25
    )
    eye = tuple(f + o for f, o in zip(FOCUS, offset))
    plotter.camera_position = (eye, FOCUS, up)
    plotter.camera.parallel_projection = True
    plotter.reset_camera()
    plotter.camera.zoom(1.25)
    plotter.screenshot(str(OUT_DIR / f'{name}.png'))
    plotter.close()


if __name__ == '__main__':
    main()
