"""Compare the from-memory Benchy against a reference 3DBenchy mesh.

Both meshes are put in one frame (stern at X = 0, centreline on Y = 0,
bottom on Z = 0), then measured every way that seemed telling: surface
distances, F-scores, volume overlap, silhouettes, section-area curves,
shape distributions, and a handful of individual features. Numbers land
in out/compare/metrics.json and the figures alongside it.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import trimesh
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance

HERE = Path(__file__).parent
MINE_PATH = HERE / 'out' / 'benchy.stl'
REF_PATH = HERE.parent.parent / 'reference' / '3DBenchy.stl'
OUT_DIR = HERE / 'out' / 'compare'

SAMPLES = 300_000
BASELINE_SAMPLES = 100_000
DENSE_SAMPLES = 1_500_000
THRESHOLDS = (0.25, 0.5, 1.0, 2.0)
HEAT_LIMIT = 3.0

# Chart colours: reference is series 1, the from-memory model series 2.
REF_COLOR = '#2a78d6'
MINE_COLOR = '#eb6834'
SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_SOFT = '#52514e'
GRID = '#e1e0d9'
AXIS = '#c3c2b7'
NEUTRAL = '#d9d8d2'
DIVERGING = LinearSegmentedColormap.from_list(
    'inside_outside',
    ['#184f95', '#2a78d6', '#f0efec', '#e34948', '#a32626']
)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mine = trimesh.load(MINE_PATH)
    ref, facing = load_reference(mine)
    print(f"Reference placed in the model frame ({facing}).")

    results = {'alignment': {'reference_yaw': facing}}
    results['basics'] = {
        'mine': basic_properties(mine),
        'reference': basic_properties(ref)
    }

    surface, distances = surface_metrics(mine, ref, SAMPLES)
    surface['volume'] = volume_overlap(mine, ref)
    results['mine_vs_reference'] = surface

    fit, moved = best_fit(mine, ref)
    refit, _ = surface_metrics(moved, ref, BASELINE_SAMPLES)
    refit['volume'] = volume_overlap(moved, ref)
    results['alignment']['icp'] = fit
    results['after_icp'] = refit

    results['baselines'] = {
        name: baseline_metrics(shape, ref)
        for name, shape in baselines(ref).items()
    }

    masks = silhouettes(mine, ref)
    results['silhouette_iou'] = {
        view: mask_iou(*pair) for view, pair in masks.items()
    }

    curves = {
        'layers': (area_curve(mine, 2), area_curve(ref, 2)),
        'stations': (area_curve(mine, 0), area_curve(ref, 0))
    }
    results['section_area'] = {
        name: curve_agreement(*pair) for name, pair in curves.items()
    }

    shapes = {'mine': mine, 'reference': ref, **baselines(ref)}
    d2 = {name: d2_distances(shape) for name, shape in shapes.items()}
    results['shape_distribution'] = {
        name: d2_gap(sample, d2['reference'])
        for name, sample in d2.items() if name != 'reference'
    }

    clouds = {
        'mine': dense_cloud(mine),
        'reference': dense_cloud(ref)
    }
    results['features'] = {
        'mine': features(mine, clouds['mine']),
        'reference': features(ref, clouds['reference'])
    }

    plot_curves(distances, curves, d2)
    plot_silhouettes(masks, results['silhouette_iou'])
    plot_profiles(mine, ref, clouds)
    render_heatmaps(mine, ref)

    path = OUT_DIR / 'metrics.json'
    path.write_text(json.dumps(results, indent=2))
    print_summary(results)
    print(f"Wrote metrics and figures to {OUT_DIR}")


# --- Loading and alignment -----------------------------------------------

def load_reference(mine: trimesh.Trimesh) -> tuple[trimesh.Trimesh, str]:
    """Seat the reference in the model's frame, bow the same way round."""
    ref = trimesh.load(REF_PATH)
    low, high = ref.bounds
    ref.apply_translation([-low[0], -(low[1] + high[1]) / 2, -low[2]])

    turned = turned_end_for_end(ref)
    probe = mine.sample(20_000)
    as_is = cKDTree(ref.sample(60_000)).query(probe)[0].mean()
    flipped = cKDTree(turned.sample(60_000)).query(probe)[0].mean()
    if flipped < as_is:
        return turned, 'turned 180 degrees'
    return ref, 'as supplied'


def turned_end_for_end(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    turned = mesh.copy()
    centre = [mesh.bounds[:, 0].mean(), 0.0, 0.0]
    turned.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1], centre)
    )
    return turned


def best_fit(
    mine: trimesh.Trimesh,
    ref: trimesh.Trimesh
) -> tuple[dict, trimesh.Trimesh]:
    """Trimmed rigid ICP of the model onto the reference."""
    source = mine.sample(30_000)
    target = ref.sample(300_000)
    tree = cKDTree(target)
    transform = np.eye(4)
    for _ in range(60):
        gaps, nearest = tree.query(source)
        keep = gaps <= np.quantile(gaps, 0.8)
        step = rigid_fit(source[keep], target[nearest[keep]])
        source = source @ step[:3, :3].T + step[:3, 3]
        transform = step @ transform

    moved = mine.copy()
    moved.apply_transform(transform)
    turn = np.arccos(np.clip((np.trace(transform[:3, :3]) - 1) / 2, -1, 1))
    summary = {
        'shift_mm': np.round(transform[:3, 3], 3).tolist(),
        'rotation_deg': round(float(np.degrees(turn)), 3)
    }
    return summary, moved


def rigid_fit(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Least-squares rotation and shift taking source onto target."""
    source_mid = source.mean(axis=0)
    target_mid = target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_mid).T @ (target - target_mid))
    flip = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, flip]) @ u.T
    step = np.eye(4)
    step[:3, :3] = rotation
    step[:3, 3] = target_mid - rotation @ source_mid
    return step


# --- Surface and volume metrics ------------------------------------------

def surface_metrics(
    mine: trimesh.Trimesh,
    ref: trimesh.Trimesh,
    count: int
) -> tuple[dict, dict]:
    """Chamfer, Hausdorff, F-score and normal agreement.

    Distances are exact point-to-surface, taken from points sampled
    evenly over each mesh. "Accuracy" runs from the model to the
    reference; "completeness" runs the other way.
    """
    mine_pts, mine_faces = trimesh.sample.sample_surface(mine, count, seed=1)
    ref_pts, ref_faces = trimesh.sample.sample_surface(ref, count, seed=2)
    to_ref = signed_distance(mine_pts, ref)
    to_mine = signed_distance(ref_pts, mine)
    accuracy = np.abs(to_ref)
    completeness = np.abs(to_mine)

    nearest = cKDTree(ref_pts).query(mine_pts)[1]
    agreement = np.abs(np.sum(
        mine.face_normals[mine_faces] * ref.face_normals[ref_faces][nearest],
        axis=1
    ))

    metrics = {
        'chamfer_mm': float((accuracy.mean() + completeness.mean()) / 2),
        'accuracy': spread(accuracy),
        'completeness': spread(completeness),
        'hausdorff_mm': float(max(accuracy.max(), completeness.max())),
        'normal_consistency': float(agreement.mean()),
        'fscore': {
            f'{t}mm': fscore(accuracy, completeness, t) for t in THRESHOLDS
        }
    }
    raw = {'to_ref': to_ref, 'to_mine': to_mine}
    return metrics, raw


def signed_distance(points: np.ndarray, mesh: trimesh.Trimesh) -> np.ndarray:
    """Distance from each point to a surface, positive outside it."""
    cloud = pv.PolyData(np.asarray(points, dtype=float))
    measured = cloud.compute_implicit_distance(as_pyvista(mesh))
    return np.asarray(measured['implicit_distance'])


def as_pyvista(mesh: trimesh.Trimesh) -> pv.PolyData:
    corners = np.full((len(mesh.faces), 1), 3)
    return pv.PolyData(
        np.asarray(mesh.vertices, dtype=float),
        np.hstack([corners, mesh.faces]).ravel()
    )


def spread(distances: np.ndarray) -> dict:
    return {
        'mean_mm': float(distances.mean()),
        'rms_mm': float(np.sqrt((distances**2).mean())),
        'median_mm': float(np.median(distances)),
        'p95_mm': float(np.quantile(distances, 0.95)),
        'max_mm': float(distances.max())
    }


def fscore(
    accuracy: np.ndarray,
    completeness: np.ndarray,
    threshold: float
) -> dict:
    precision = float((accuracy < threshold).mean())
    recall = float((completeness < threshold).mean())
    both = precision + recall
    return {
        'precision': precision,
        'recall': recall,
        'f': 2 * precision * recall / both if both else 0.0
    }


def volume_overlap(mine: trimesh.Trimesh, ref: trimesh.Trimesh) -> dict:
    """Solid overlap: IoU, plus what is extra and what is missing."""
    shared = trimesh.boolean.intersection([mine, ref], engine='manifold')
    common = float(shared.volume)
    union = float(mine.volume + ref.volume - common)
    return {
        'iou': common / union,
        'shared_mm3': common,
        'extra_mm3': float(mine.volume - common),
        'missing_mm3': float(ref.volume - common)
    }


# --- Baselines -----------------------------------------------------------

def baselines(ref: trimesh.Trimesh) -> dict[str, trimesh.Trimesh]:
    """Crude stand-ins that show what an uninformative match scores."""
    box = trimesh.creation.box(extents=ref.extents)
    box.apply_translation(ref.bounds.mean(axis=0))
    return {
        'bounding_box': box,
        'convex_hull': ref.convex_hull,
        'reference_reversed': turned_end_for_end(ref)
    }


def baseline_metrics(shape: trimesh.Trimesh, ref: trimesh.Trimesh) -> dict:
    metrics, _ = surface_metrics(shape, ref, BASELINE_SAMPLES)
    metrics['volume'] = volume_overlap(shape, ref)
    return metrics


# --- Silhouettes ---------------------------------------------------------

def silhouettes(mine: trimesh.Trimesh, ref: trimesh.Trimesh) -> dict:
    views = {'side': 1, 'top': 2, 'front': 0}
    return {
        view: (silhouette(mine, axis), silhouette(ref, axis))
        for view, axis in views.items()
    }


def silhouette(
    mesh: trimesh.Trimesh,
    drop_axis: int,
    pixel: float = 0.1
) -> np.ndarray:
    """Orthographic shadow of a mesh along one axis, as a boolean mask."""
    low = np.array([-2.0, -18.0, -2.0])
    high = np.array([62.0, 18.0, 50.0])
    keep = [axis for axis in range(3) if axis != drop_axis]
    size = np.ceil((high[keep] - low[keep]) / pixel).astype(int)
    flat = (mesh.triangles[:, :, keep] - low[keep]) / pixel
    image = Image.new('L', (int(size[0]), int(size[1])), 0)
    pen = ImageDraw.Draw(image)
    for triangle in flat:
        pen.polygon([tuple(corner) for corner in triangle], fill=255)
    return np.asarray(image) > 0


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    return float((first & second).sum() / (first | second).sum())


# --- Section-area curves -------------------------------------------------

def area_curve(
    mesh: trimesh.Trimesh,
    axis: int,
    step: float = 0.25
) -> tuple[np.ndarray, np.ndarray]:
    """Solid cross-section area at even steps along one axis."""
    low, high = mesh.bounds[:, axis]
    positions = np.arange(low + step / 2, high, step)
    slices = mesh.section_multiplane(
        plane_origin=np.zeros(3),
        plane_normal=np.eye(3)[axis],
        heights=positions
    )
    areas = [0.0 if cut is None else float(cut.area) for cut in slices]
    return positions, np.array(areas)


def curve_agreement(mine: tuple, ref: tuple) -> dict:
    count = min(len(mine[1]), len(ref[1]))
    gap = np.abs(mine[1][:count] - ref[1][:count])
    return {
        'mean_abs_gap_mm2': float(gap.mean()),
        'max_abs_gap_mm2': float(gap.max()),
        'correlation': float(
            np.corrcoef(mine[1][:count], ref[1][:count])[0, 1]
        )
    }


# --- Shape distribution --------------------------------------------------

def d2_distances(mesh: trimesh.Trimesh, pairs: int = 300_000) -> np.ndarray:
    """Distances between random pairs of surface points (the D2 shape
    distribution), which ignores pose altogether."""
    points, _ = trimesh.sample.sample_surface(mesh, 2 * pairs, seed=3)
    return np.linalg.norm(points[:pairs] - points[pairs:], axis=1)


def d2_gap(sample: np.ndarray, ref_sample: np.ndarray) -> dict:
    bins = np.linspace(0, 80, 81)
    mine_hist, _ = np.histogram(sample, bins=bins, density=True)
    ref_hist, _ = np.histogram(ref_sample, bins=bins, density=True)
    return {
        'total_variation': float(0.5 * np.abs(mine_hist - ref_hist).sum()),
        'wasserstein_mm': float(wasserstein_distance(sample, ref_sample))
    }


# --- Individual features -------------------------------------------------

def features(mesh: trimesh.Trimesh, cloud: np.ndarray) -> dict:
    """Named dimensions, measured the same way on either mesh."""
    measured = {}
    measured.update(chimney(mesh))
    measured.update(roof(cloud))
    edges, heights = gunwale_profile(cloud)
    for station in (3, 15, 30, 45, 57):
        slot = np.searchsorted(edges, station) - 1
        measured[f'gunwale_z_at_x{station}'] = float(heights[slot])
    measured['bow_tip_z'] = float(cloud[cloud[:, 0] > 59.5][:, 2].max())
    plate = mesh.section(plane_origin=[0, 0, 0.3], plane_normal=[0, 0, 1])
    footprint = np.vstack(plate.discrete)
    measured['bottom_length'] = float(np.ptp(footprint[:, 0]))
    measured['bottom_width'] = float(np.ptp(footprint[:, 1]))
    measured['bottom_bow_end_x'] = float(footprint[:, 0].max())
    return {name: round(value, 2) for name, value in measured.items()}


def chimney(mesh: trimesh.Trimesh) -> dict:
    """Outer and bore diameters from a cut near the top, depth by ray."""
    top = mesh.bounds[1, 2]
    cut = mesh.section(plane_origin=[0, 0, top - 2.0], plane_normal=[0, 0, 1])
    loops = sorted(cut.discrete, key=loop_area)
    outer, bore = loops[-1], loops[0]
    centre = outer[:-1, :2].mean(axis=0)
    hits = mesh.ray.intersects_location(
        ray_origins=[[centre[0], centre[1], top + 5.0]],
        ray_directions=[[0, 0, -1]]
    )[0]
    return {
        'chimney_outer_dia': 2 * np.sqrt(loop_area(outer) / np.pi),
        'chimney_bore_dia': 2 * np.sqrt(loop_area(bore) / np.pi),
        'chimney_bore_depth': top - hits[:, 2].max(),
        'chimney_x': centre[0]
    }


def loop_area(loop: np.ndarray) -> float:
    x, y = loop[:, 0], loop[:, 1]
    return float(0.5 * abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])))


def roof(cloud: np.ndarray) -> dict:
    """Roof extent and tilt from the top edge of the side view."""
    edges = np.arange(0.0, 60.5, 0.5)
    tops = column_max(cloud[:, 0], cloud[:, 2], edges)
    mids = (edges[:-1] + edges[1:]) / 2
    under_roof = tops > 28.0
    start, end = mids[under_roof].min(), mids[under_roof].max()
    flat = under_roof & (tops < tops.max() - 4.0)
    flat &= (mids > start + 1.5) & (mids < end - 1.5)
    slope, level = np.polyfit(mids[flat], tops[flat], 1)
    return {
        'roof_aft_x': start - 0.25,
        'roof_fore_x': end + 0.25,
        'roof_length_along_slope': (end - start + 0.5) / np.cos(np.arctan(slope)),
        'roof_tilt_deg': np.degrees(np.arctan(slope)),
        'roof_top_z_at_mid': slope * (start + end) / 2 + level
    }


def gunwale_profile(cloud: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Height of the hull's top edge along its length.

    At each station only points in the outer 15 percent of the beam, and
    below the roof, are kept, which leaves the bulwark and nothing else.
    """
    edges = np.arange(0.0, 60.5, 0.5)
    low = cloud[cloud[:, 2] < 30.0]
    half = column_max(low[:, 0], np.abs(low[:, 1]), edges)
    slot = np.clip(np.searchsorted(edges, low[:, 0]) - 1, 0, len(half) - 1)
    outboard = np.abs(low[:, 1]) >= 0.85 * half[slot]
    heights = column_max(low[outboard, 0], low[outboard, 2], edges)
    return edges, heights


def column_max(
    keys: np.ndarray,
    values: np.ndarray,
    edges: np.ndarray
) -> np.ndarray:
    """Largest value falling in each bin of the keys."""
    tops = np.full(len(edges) - 1, -np.inf)
    slot = np.searchsorted(edges, keys) - 1
    inside = (slot >= 0) & (slot < len(tops))
    np.maximum.at(tops, slot[inside], values[inside])
    return tops


def dense_cloud(mesh: trimesh.Trimesh) -> np.ndarray:
    points, _ = trimesh.sample.sample_surface(mesh, DENSE_SAMPLES, seed=4)
    return np.asarray(points)


def basic_properties(mesh: trimesh.Trimesh) -> dict:
    return {
        'extents_mm': np.round(mesh.extents, 3).tolist(),
        'volume_cm3': round(float(mesh.volume) / 1000, 3),
        'surface_area_cm2': round(float(mesh.area) / 100, 2),
        'centre_of_mass_mm': np.round(mesh.center_mass, 2).tolist(),
        'faces': int(len(mesh.faces))
    }


# --- Figures -------------------------------------------------------------

def plot_curves(distances: dict, curves: dict, d2: dict) -> None:
    """Section areas, distance spread and the D2 distribution."""
    figure, grid = plt.subplots(2, 2, figsize=(13, 9), facecolor=SURFACE)
    layers, stations, errors, pairs = grid.ravel()

    for axis, key, across in (
        (layers, 'layers', "Height above the bed (mm)"),
        (stations, 'stations', "Distance from the stern (mm)")
    ):
        mine_curve, ref_curve = curves[key]
        axis.plot(*ref_curve, color=REF_COLOR, lw=2, label="Reference")
        axis.plot(*mine_curve, color=MINE_COLOR, lw=2, label="From memory")
        axis.set_xlabel(across)
        axis.set_ylabel("Solid cross-section (mm²)")
    layers.set_title("Material in each printed layer")
    stations.set_title("Material at each station along the length")

    reach = np.linspace(0, 4, 200)
    precise = [(np.abs(distances['to_ref']) < r).mean() for r in reach]
    complete = [(np.abs(distances['to_mine']) < r).mean() for r in reach]
    errors.plot(
        reach,
        complete,
        color=REF_COLOR,
        lw=2,
        label="Reference surface matched (recall)"
    )
    errors.plot(
        reach,
        precise,
        color=MINE_COLOR,
        lw=2,
        label="From-memory surface matched (precision)"
    )
    errors.set_ylim(0, 1)
    errors.set_xlabel("Distance tolerance (mm)")
    errors.set_ylabel("Share of surface within tolerance")
    errors.set_title("How much surface agrees at each tolerance")

    bins = np.linspace(0, 70, 71)
    pairs.hist(
        d2['reference'],
        bins=bins,
        density=True,
        histtype='step',
        color=REF_COLOR,
        lw=2,
        label="Reference"
    )
    pairs.hist(
        d2['mine'],
        bins=bins,
        density=True,
        histtype='step',
        color=MINE_COLOR,
        lw=2,
        label="From memory"
    )
    pairs.set_xlabel("Distance between two random surface points (mm)")
    pairs.set_ylabel("Density")
    pairs.set_title("Shape distribution (D2)")

    for axis in grid.ravel():
        dress(axis)
        axis.legend(frameon=False, labelcolor=INK_SOFT)
    figure.tight_layout()
    figure.savefig(OUT_DIR / 'curves.png', dpi=140)
    plt.close(figure)


def plot_silhouettes(masks: dict, scores: dict) -> None:
    """Overlaid shadows from the side, top and front."""
    figure, row = plt.subplots(
        1,
        3,
        figsize=(15, 5.6),
        facecolor=SURFACE,
        gridspec_kw={'width_ratios': [64, 64, 36]}
    )
    shades = np.array([
        matplotlib.colors.to_rgb(SURFACE),
        matplotlib.colors.to_rgb(MINE_COLOR),
        matplotlib.colors.to_rgb(REF_COLOR),
        matplotlib.colors.to_rgb(NEUTRAL)
    ])
    for axis, (view, (mine_mask, ref_mask)) in zip(row, masks.items()):
        axis.imshow(shades[mine_mask + 2 * ref_mask], origin='lower')
        axis.set_title(f"{view.capitalize()} view, IoU {scores[view]:.3f}")
        axis.set_axis_off()
    keys = [
        plt.Rectangle((0, 0), 1, 1, color=NEUTRAL),
        plt.Rectangle((0, 0), 1, 1, color=REF_COLOR),
        plt.Rectangle((0, 0), 1, 1, color=MINE_COLOR)
    ]
    figure.legend(
        keys,
        ["Both", "Reference only", "From memory only"],
        loc='lower center',
        ncol=3,
        frameon=False,
        labelcolor=INK_SOFT
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(OUT_DIR / 'silhouettes.png', dpi=140)
    plt.close(figure)


def plot_profiles(
    mine: trimesh.Trimesh,
    ref: trimesh.Trimesh,
    clouds: dict
) -> None:
    """Outlines of matching cuts through both models."""
    figure, grid = plt.subplots(2, 3, figsize=(17, 10), facecolor=SURFACE)
    cuts = (
        ("Centreline cut", [0, 0, 0], [0, 1, 0], (0, 2)),
        ("Waterline cut 6 mm up", [0, 0, 6], [0, 0, 1], (0, 1)),
        ("Deck-level cut 14.5 mm up", [0, 0, 14.5], [0, 0, 1], (0, 1)),
        ("Station cut through the box, 9 mm from the stern",
         [9, 0, 0], [1, 0, 0], (1, 2)),
        ("Station cut through the bridge, 30 mm from the stern",
         [30, 0, 0], [1, 0, 0], (1, 2))
    )
    for axis, (title, origin, normal, plane) in zip(grid.ravel(), cuts):
        for mesh, color in ((ref, REF_COLOR), (mine, MINE_COLOR)):
            cut = mesh.section(plane_origin=origin, plane_normal=normal)
            for loop in cut.discrete:
                axis.plot(loop[:, plane[0]], loop[:, plane[1]], color=color, lw=1.6)
        axis.set_title(title)
        axis.set_aspect('equal')
        dress(axis)

    sheer = grid.ravel()[5]
    for name, color in (('reference', REF_COLOR), ('mine', MINE_COLOR)):
        edges, heights = gunwale_profile(clouds[name])
        seen = np.isfinite(heights)
        sheer.plot(
            ((edges[:-1] + edges[1:]) / 2)[seen],
            heights[seen],
            color=color,
            lw=2
        )
    sheer.set_title("Gunwale height along the hull")
    sheer.set_xlabel("Distance from the stern (mm)")
    sheer.set_ylabel("Height (mm)")
    sheer.set_ylim(0, 30)
    dress(sheer)

    keys = [
        plt.Line2D([], [], color=REF_COLOR, lw=2),
        plt.Line2D([], [], color=MINE_COLOR, lw=2)
    ]
    figure.legend(
        keys,
        ["Reference", "From memory"],
        loc='lower center',
        ncol=2,
        frameon=False,
        labelcolor=INK_SOFT
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(OUT_DIR / 'profiles.png', dpi=140)
    plt.close(figure)


def dress(axis: plt.Axes) -> None:
    """Quiet axes: hairline grid, soft labels, no box."""
    axis.set_facecolor(SURFACE)
    axis.grid(color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=INK_SOFT, length=0)
    axis.title.set_color(INK)
    axis.xaxis.label.set_color(INK_SOFT)
    axis.yaxis.label.set_color(INK_SOFT)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        axis.spines[side].set_color(AXIS)


def render_heatmaps(mine: trimesh.Trimesh, ref: trimesh.Trimesh) -> None:
    """Each surface coloured by its signed distance to the other one."""
    panels = (
        (mine, ref, "From memory: red stands proud of the reference"),
        (ref, mine, "Reference: red is material the model lacks")
    )
    eyes = ((120, 110, 75), (-90, -110, 75))
    plotter = pv.Plotter(
        off_screen=True,
        shape=(2, 2),
        window_size=(2000, 1640),
        border=False
    )
    for row, (shown, other, title) in enumerate(panels):
        fine = finely_meshed(shown)
        fine['gap'] = signed_distance(fine.points, other)
        for column, eye in enumerate(eyes):
            plotter.subplot(row, column)
            plotter.set_background('white')
            plotter.add_mesh(
                fine,
                scalars='gap',
                cmap=DIVERGING,
                clim=(-HEAT_LIMIT, HEAT_LIMIT),
                smooth_shading=False,
                show_scalar_bar=False
            )
            if column == 0:
                plotter.add_text(title, font_size=13, color=INK)
            plotter.camera_position = (eye, (30, 0, 20), (0, 0, 1))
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
    plotter.screenshot(str(OUT_DIR / 'heatmap.png'))
    plotter.close()


def finely_meshed(mesh: trimesh.Trimesh) -> pv.PolyData:
    """Split big triangles so vertex colours resolve small features."""
    vertices, faces = trimesh.remesh.subdivide_to_size(
        mesh.vertices,
        mesh.faces,
        max_edge=0.6
    )
    return as_pyvista(trimesh.Trimesh(vertices, faces, process=False))


# --- Console summary -----------------------------------------------------

def print_summary(results: dict) -> None:
    head = results['mine_vs_reference']
    print(f"Chamfer {head['chamfer_mm']:.3f} mm, "
          f"Hausdorff {head['hausdorff_mm']:.2f} mm, "
          f"volume IoU {head['volume']['iou']:.3f}, "
          f"normal consistency {head['normal_consistency']:.3f}")
    for threshold, score in head['fscore'].items():
        print(f"  F-score at {threshold}: {score['f']:.3f} "
              f"(precision {score['precision']:.3f}, "
              f"recall {score['recall']:.3f})")
    print(f"After ICP: {json.dumps(results['alignment']['icp'])}, "
          f"Chamfer {results['after_icp']['chamfer_mm']:.3f} mm, "
          f"IoU {results['after_icp']['volume']['iou']:.3f}")
    for name, base in results['baselines'].items():
        print(f"  Baseline {name}: Chamfer {base['chamfer_mm']:.3f} mm, "
              f"IoU {base['volume']['iou']:.3f}, "
              f"F at 1 mm {base['fscore']['1.0mm']['f']:.3f}")
    print(f"Silhouette IoU: {json.dumps(results['silhouette_iou'])}")
    print(f"Section area: {json.dumps(results['section_area'])}")
    print(f"D2: {json.dumps(results['shape_distribution'])}")
    for name in results['features']['mine']:
        mine = results['features']['mine'][name]
        ref = results['features']['reference'][name]
        print(f"  {name:28s} mine {mine:7.2f}   reference {ref:7.2f}")


if __name__ == '__main__':
    main()
