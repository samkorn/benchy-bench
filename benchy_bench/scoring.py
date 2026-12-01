"""Score a submitted mesh against the reference 3DBenchy.

The submission is seated on the bed (stern at X = 0, centreline on Y = 0,
bottom on Z = 0) and measured: surface distances, volume overlap,
silhouettes and per-region agreement. Those roll up into one index where
a solid bounding box scores 0 and the reference scores 100.

A submission is scored in the pose it was submitted in. If another
axis-aligned pose looks like a better fit, that pose is scored in full
as well, and it replaces the submitted one only when its index is
clearly higher, so turning can never cost a submission points.

Size is never normalised: a Benchy at the wrong scale is a wrong Benchy.

The index, its parts and the reasons for them are described in
docs/scoring.md.

Usage:
    benchy-bench score SUBMISSION.stl
    benchy-bench score SUBMISSION.stl --out score.json
    benchy-bench score --calibrate
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from benchy_bench.config import REFERENCE_DIR

SOURCE_REF_PATH = REFERENCE_DIR / '3DBenchy.stl'
REF_PATH = REFERENCE_DIR / '3DBenchy_canonical.stl'
ANCHOR_PATH = REFERENCE_DIR / 'anchors.json'

SAMPLES = 200_000
F_THRESHOLDS = (0.5, 1.0, 2.0)
INDEX_THRESHOLD = 1.0
WEIGHTS = {'geometry': 0.5, 'silhouette': 0.2, 'regions': 0.3}
MAX_FILE_BYTES = 300 * 1024 * 1024
# Bump when a change can move an index, so old and new scores can be told
# apart. 0.2.0: the pose is chosen by the index, not by a distance check.
SCORER_VERSION = '0.2.0'
# How many turned poses are scored in full, and by how many index points
# one must beat the submitted pose to replace it.
TURN_SHORTLIST = 3
TURN_MARGIN = 1.0
VOXEL_PITCH = 0.75

# Silhouette canvas, generous enough to catch an oversized submission.
CANVAS_LOW = np.array([-12.0, -28.0, -12.0])
CANVAS_HIGH = np.array([72.0, 28.0, 60.0])
SILHOUETTE_VIEWS = {'side': 1, 'top': 2, 'front': 0}

# Regions of the reference, as (x_min, x_max, y_abs_max, z_min, z_max).
# A point belongs to the first region that contains it; the last entry
# catches everything else. Positions come from cuts through the
# reference mesh, in the seated frame.
REGIONS = (
    ('chimney', (20.0, 30.5, 5.5, 38.0, 99.0)),
    ('roof', (18.0, 45.0, 99.0, 31.0, 99.0)),
    ('bridge', (20.0, 43.5, 12.5, 9.0, 31.0)),
    ('cargo_box', (10.5, 21.0, 8.0, 8.0, 31.0)),
    ('bow', (43.5, 999.0, 99.0, -99.0, 99.0)),
    ('stern', (-999.0, 10.5, 99.0, -99.0, 99.0)),
    ('hull', (-999.0, 999.0, 99.0, -99.0, 99.0))
)


def main(argv: list[str] | None = None) -> None:
    """Score a mesh file against the reference 3DBenchy."""
    parser = argparse.ArgumentParser(
        prog='benchy-bench score',
        description=main.__doc__
    )
    parser.add_argument(
        'submission',
        nargs='?',
        type=Path,
        help="mesh file to score (STL, or anything trimesh reads)"
    )
    parser.add_argument(
        '--out',
        type=Path,
        help="write the full result here as JSON and print one line"
    )
    parser.add_argument(
        '--calibrate',
        action='store_true',
        help="measure the index's zero point again from the reference"
    )
    parser.add_argument(
        '--skip-best-fit',
        action='store_true',
        help="skip the best-fit diagnostic, which takes the longest"
    )
    args = parser.parse_args(argv)

    if args.calibrate:
        calibrate()
        return
    if args.submission is None:
        parser.error("give a submission mesh, or --calibrate")
    result = score_file(args.submission, best_fit=not args.skip_best_fit)
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text)
    print(text if not args.out else summary_line(result))


# --- Scoring a file ------------------------------------------------------

def score_file(path: Path, best_fit: bool = True) -> dict:
    """Score one mesh file. Never raises on a bad submission."""
    result = {
        'valid': False,
        'index': 0.0,
        'problems': [],
        'scorer_version': SCORER_VERSION
    }
    try:
        mesh = load_submission(path)
    except Exception as error:
        result['problems'].append(f"could not read a mesh: {error}")
        return result

    result['mesh'] = mesh_facts(mesh)
    extents = np.asarray(mesh.extents, dtype=float)
    if len(mesh.faces) < 4 or not np.all(np.isfinite(extents)):
        result['problems'].append("mesh is empty or not finite")
        return result
    if extents.min() <= 0:
        result['problems'].append("mesh is flat (zero thickness)")
        return result

    ref = load_reference()
    anchors = load_anchors()
    oriented, measured, orientation = best_orientation(mesh, ref, anchors)
    result['orientation'] = orientation
    if not orientation['as_specified']:
        result['problems'].append(
            "scored in a different orientation, which scores higher than "
            f"the one submitted ({orientation['applied']})"
        )
    if not result['mesh']['watertight']:
        result['problems'].append("mesh is not watertight")
    if result['mesh']['bodies'] > 1:
        result['problems'].append(
            f"mesh has {result['mesh']['bodies']} separate bodies"
        )

    result['metrics'] = measured
    result['components'] = components(measured, anchors)
    result['index'] = index_from(result['components'])
    result['valid'] = True

    if best_fit:
        try:
            fit, moved = icp_fit(oriented, ref)
            refit = measure(moved, ref, samples=SAMPLES // 2)
            result['best_fit'] = {
                'transform': fit,
                'index': index_from(components(refit, anchors)),
                'chamfer_mm': refit['chamfer_mm'],
                'volume_iou': refit['volume']['iou']
            }
        except Exception as error:
            result['best_fit'] = {'error': str(error)}
    return result


def load_submission(path: Path) -> trimesh.Trimesh:
    """Read a mesh file and tidy it without changing its shape.

    Raises:
        ValueError: If the file is too large or holds no triangles.
    """
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("file is larger than 300 MB")
    mesh = trimesh.load(path, force='mesh', process=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("file holds no triangles")
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()
    return mesh


def mesh_facts(mesh: trimesh.Trimesh) -> dict:
    """Basic facts about a mesh, as submitted."""
    watertight = bool(mesh.is_watertight)
    volume_cm3 = round(float(mesh.volume) / 1000, 3) if watertight else None
    return {
        'faces': int(len(mesh.faces)),
        'watertight': watertight,
        'bodies': int(mesh.body_count),
        'extents_mm': np.round(mesh.extents, 3).tolist(),
        'bounds_mm': np.round(mesh.bounds, 3).tolist(),
        'volume_cm3': volume_cm3,
        'surface_area_cm2': round(float(mesh.area) / 100, 2)
    }


def summary_line(result: dict) -> str:
    """A result in one line: the index and its three parts."""
    if not result['valid']:
        return f"index 0.0 (invalid: {'; '.join(result['problems'])})"
    parts = result['components']
    return (
        f"index {result['index']:.1f} "
        f"(geometry {100 * parts['geometry']:.0f}, "
        f"silhouette {100 * parts['silhouette']:.0f}, "
        f"regions {100 * parts['regions']:.0f})"
    )


# --- Reference and anchors -----------------------------------------------

def load_reference() -> trimesh.Trimesh:
    """The reference mesh in the task's frame, built on first use."""
    if not REF_PATH.exists():
        build_canonical_reference()
    return trimesh.load(REF_PATH, force='mesh')


def build_canonical_reference() -> None:
    """Seat the stock mesh and point its bow along +X.

    The bow is the tall, narrow end: of the two ends, it is the one whose
    outer 15 percent of length reaches higher.
    """
    mesh = trimesh.load(SOURCE_REF_PATH, force='mesh')
    seat(mesh)
    length = mesh.extents[0]
    low_end = mesh.vertices[mesh.vertices[:, 0] < 0.15 * length][:, 2].max()
    high_end = mesh.vertices[mesh.vertices[:, 0] > 0.85 * length][:, 2].max()
    if low_end > high_end:
        mesh.apply_transform(
            trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1])
        )
        seat(mesh)
    mesh.export(REF_PATH)


def load_anchors() -> dict:
    """The index's zero point for each part, measured on first use."""
    if not ANCHOR_PATH.exists():
        calibrate()
    return json.loads(ANCHOR_PATH.read_text())


def calibrate() -> None:
    """Measure the zero point of the index: the reference's bounding box.

    Also reports where the reference's convex hull lands, as a feel for
    what "right outline, no detail" is worth.
    """
    ref = load_reference()
    box = trimesh.creation.box(extents=ref.extents)
    box.apply_translation(ref.bounds.mean(axis=0))
    measured = measure(box, ref)
    anchors = {
        'f1': measured['fscore'][f'{INDEX_THRESHOLD}mm']['f'],
        'iou': measured['volume']['iou'],
        'chamfer_mm': measured['chamfer_mm'],
        'silhouette': measured['silhouette']['mean'],
        'regions': measured['regions']['mean']
    }
    ANCHOR_PATH.write_text(json.dumps(anchors, indent=2))
    print(f"Anchors (bounding box): {json.dumps(anchors)}")
    for name, shape in (('convex hull', ref.convex_hull), ('reference', ref)):
        parts = components(measure(shape, ref), anchors)
        print(f"{name}: index {index_from(parts):.1f} {json.dumps(parts)}")


# --- Seating and orientation ---------------------------------------------

def seat(mesh: trimesh.Trimesh) -> None:
    """Translate so the stern is at X = 0, Y is centred and Z starts at 0."""
    low, high = mesh.bounds
    mesh.apply_translation([-low[0], -(low[1] + high[1]) / 2, -low[2]])


def best_orientation(
    mesh: trimesh.Trimesh,
    ref: trimesh.Trimesh,
    anchors: dict
) -> tuple[trimesh.Trimesh, dict, dict]:
    """Score the submission as submitted, and turned if that looks better.

    The pose from the task statement is the default. A turned pose
    replaces it only by earning a clearly higher index, measured in full,
    so the choice can never lower a submission's score. Returns the mesh
    in the pose that was kept, its measurements and a record of the
    choice.
    """
    poses = []
    for rotation in candidate_rotations(mesh, ref):
        posed = turned_and_seated(mesh, rotation)
        measured = measure(posed, ref)
        index = index_from(components(measured, anchors))
        poses.append((index, rotation, posed, measured))

    submitted = poses[0]
    rival = max(poses, key=lambda pose: pose[0])
    kept = rival if rival[0] > submitted[0] + TURN_MARGIN else submitted
    _, rotation, posed, measured = kept
    return posed, measured, {
        'as_specified': kept is submitted,
        'applied': describe_rotation(rotation),
        'index_as_submitted': submitted[0],
        'poses_scored': [
            {'turn': describe_rotation(pose[1]), 'index': pose[0]}
            for pose in poses
        ]
    }


def candidate_rotations(
    mesh: trimesh.Trimesh,
    ref: trimesh.Trimesh
) -> list[np.ndarray]:
    """The submitted pose, then the few turns worth scoring in full.

    A quick surface-distance check ranks the 24 axis-aligned poses. Only
    turns that beat the submitted pose on that check are passed on, best
    first, and at most TURN_SHORTLIST of them. The check only nominates;
    the index decides.
    """
    probe = np.asarray(mesh.sample(8000, seed=11))
    ref_probe = np.asarray(ref.sample(30000, seed=12))
    ref_tree = cKDTree(ref_probe)
    rotations = axis_rotations()
    costs = []
    for rotation in rotations:
        turned = probe @ rotation.T
        corners = trimesh.bounds.corners(mesh.bounds) @ rotation.T
        low, high = corners.min(axis=0), corners.max(axis=0)
        turned = turned - [low[0], (low[1] + high[1]) / 2, low[2]]
        forward = ref_tree.query(turned)[0].mean()
        back = cKDTree(turned).query(ref_probe[::6])[0].mean()
        costs.append(forward + back)

    nominated = [
        number for number in np.argsort(costs)
        if number != 0 and costs[number] < costs[0]
    ]
    turns = [rotations[number] for number in nominated[:TURN_SHORTLIST]]
    return [rotations[0], *turns]


def turned_and_seated(
    mesh: trimesh.Trimesh,
    rotation: np.ndarray
) -> trimesh.Trimesh:
    """A copy of the mesh, rotated and then seated on the bed."""
    posed = mesh.copy()
    transform = np.eye(4)
    transform[:3, :3] = rotation
    posed.apply_transform(transform)
    seat(posed)
    return posed


def axis_rotations() -> list[np.ndarray]:
    """The 24 proper rotations that map axes onto axes, identity first."""
    found = [np.eye(3)]
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            matrix = np.zeros((3, 3))
            pairs = zip(order, signs, strict=True)
            for row, (column, sign) in enumerate(pairs):
                matrix[row, column] = sign
            is_identity = np.allclose(matrix, np.eye(3))
            if np.linalg.det(matrix) > 0 and not is_identity:
                found.append(matrix)
    return found


def describe_rotation(rotation: np.ndarray) -> str:
    """Name a rotation by where each axis came from.

    `X<--X Y<--Y Z<-+Z` reads: the new X is the old -X, the new Y is the
    old -Y and Z is unchanged, which is a half turn about Z.
    """
    if np.allclose(rotation, np.eye(3)):
        return 'none'
    names = 'XYZ'
    parts = []
    for row in range(3):
        column = int(np.argmax(np.abs(rotation[row])))
        sign = '+' if rotation[row, column] > 0 else '-'
        parts.append(f'{names[row]}<-{sign}{names[column]}')
    return ' '.join(parts)


def icp_fit(
    mesh: trimesh.Trimesh,
    ref: trimesh.Trimesh
) -> tuple[dict, trimesh.Trimesh]:
    """Trimmed rigid ICP of the submission onto the reference."""
    source = np.asarray(mesh.sample(30000, seed=13))
    target = np.asarray(ref.sample(300000, seed=14))
    tree = cKDTree(target)
    transform = np.eye(4)
    for _ in range(60):
        gaps, nearest = tree.query(source)
        keep = gaps <= np.quantile(gaps, 0.8)
        step = rigid_step(source[keep], target[nearest[keep]])
        source = source @ step[:3, :3].T + step[:3, 3]
        transform = step @ transform
    moved = mesh.copy()
    moved.apply_transform(transform)
    turn = np.arccos(np.clip((np.trace(transform[:3, :3]) - 1) / 2, -1, 1))
    summary = {
        'shift_mm': np.round(transform[:3, 3], 3).tolist(),
        'rotation_deg': round(float(np.degrees(turn)), 3)
    }
    return summary, moved


def rigid_step(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The rigid transform that best maps paired points onto each other."""
    source_mid = source.mean(axis=0)
    target_mid = target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_mid).T @ (target - target_mid))
    flip = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, flip]) @ u.T
    step = np.eye(4)
    step[:3, :3] = rotation
    step[:3, 3] = target_mid - rotation @ source_mid
    return step


# --- Measurement ---------------------------------------------------------

def measure(
    mesh: trimesh.Trimesh,
    ref: trimesh.Trimesh,
    samples: int = SAMPLES
) -> dict:
    """Every metric, with the submission already in the reference frame."""
    sub_pts, sub_faces = trimesh.sample.sample_surface(mesh, samples, seed=1)
    ref_pts, ref_faces = trimesh.sample.sample_surface(ref, samples, seed=2)
    sub_pts, ref_pts = np.asarray(sub_pts), np.asarray(ref_pts)
    accuracy = np.abs(signed_distance(sub_pts, ref))
    completeness = np.abs(signed_distance(ref_pts, mesh))

    nearest = cKDTree(ref_pts).query(sub_pts)[1]
    agreement = np.abs(np.sum(
        mesh.face_normals[sub_faces] * ref.face_normals[ref_faces][nearest],
        axis=1
    ))
    return {
        'chamfer_mm': float((accuracy.mean() + completeness.mean()) / 2),
        'accuracy': spread(accuracy),
        'completeness': spread(completeness),
        'hausdorff_mm': float(max(accuracy.max(), completeness.max())),
        'normal_consistency': float(agreement.mean()),
        'fscore': {
            f'{t}mm': fscore(accuracy < t, completeness < t)
            for t in F_THRESHOLDS
        },
        'regions': region_scores(sub_pts, accuracy, ref_pts, completeness),
        'silhouette': silhouette_scores(mesh, ref),
        'volume': volume_overlap(mesh, ref)
    }


def signed_distance(points: np.ndarray, mesh: trimesh.Trimesh) -> np.ndarray:
    """Exact distance from points to a surface, negative inside it."""
    cloud = pv.PolyData(np.asarray(points, dtype=float))
    measured = cloud.compute_implicit_distance(as_pyvista(mesh))
    return np.asarray(measured['implicit_distance'])


def as_pyvista(mesh: trimesh.Trimesh) -> pv.PolyData:
    """The same triangles as a PyVista surface."""
    corners = np.full((len(mesh.faces), 1), 3)
    return pv.PolyData(
        np.asarray(mesh.vertices, dtype=float),
        np.hstack([corners, mesh.faces]).ravel()
    )


def spread(distances: np.ndarray) -> dict:
    """Mean, median, 95th percentile and maximum of a set of distances."""
    return {
        'mean_mm': float(distances.mean()),
        'median_mm': float(np.median(distances)),
        'p95_mm': float(np.quantile(distances, 0.95)),
        'max_mm': float(distances.max())
    }


def fscore(precise: np.ndarray, complete: np.ndarray) -> dict:
    """Precision, recall and their harmonic mean.

    Args:
        precise: For each sample on the submission, whether it lies
            within the threshold of the reference.
        complete: For each sample on the reference, whether it lies
            within the threshold of the submission.
    """
    precision = float(precise.mean()) if len(precise) else 0.0
    recall = float(complete.mean()) if len(complete) else 0.0
    both = precision + recall
    return {
        'precision': precision,
        'recall': recall,
        'f': 2 * precision * recall / both if both else 0.0
    }


def region_scores(
    sub_pts: np.ndarray,
    accuracy: np.ndarray,
    ref_pts: np.ndarray,
    completeness: np.ndarray
) -> dict:
    """F-score inside each named region of the reference.

    Regions are fixed boxes in the reference frame, so a feature built in
    the wrong place scores as missing where it belongs and as surplus
    where it sits.
    """
    sub_region = region_of(sub_pts)
    ref_region = region_of(ref_pts)
    scores = {}
    for number, (name, _) in enumerate(REGIONS):
        scores[name] = fscore(
            accuracy[sub_region == number] < INDEX_THRESHOLD,
            completeness[ref_region == number] < INDEX_THRESHOLD
        )['f']
    scores['mean'] = float(np.mean(list(scores.values())))
    return scores


def region_of(points: np.ndarray) -> np.ndarray:
    """The number of the region each point falls in."""
    labels = np.full(len(points), len(REGIONS) - 1)
    for number in reversed(range(len(REGIONS))):
        x_low, x_high, y_reach, z_low, z_high = REGIONS[number][1]
        inside = (
            (points[:, 0] >= x_low) & (points[:, 0] < x_high)
            & (np.abs(points[:, 1]) <= y_reach)
            & (points[:, 2] >= z_low) & (points[:, 2] < z_high)
        )
        labels[inside] = number
    return labels


def silhouette_scores(mesh: trimesh.Trimesh, ref: trimesh.Trimesh) -> dict:
    """Overlap (intersection over union) of the outlines from each side."""
    scores = {}
    for view, axis in SILHOUETTE_VIEWS.items():
        first, second = silhouette(mesh, axis), silhouette(ref, axis)
        scores[view] = float((first & second).sum() / (first | second).sum())
    scores['mean'] = float(np.mean(list(scores.values())))
    return scores


def silhouette(
    mesh: trimesh.Trimesh,
    drop_axis: int,
    pixel: float = 0.1
) -> np.ndarray:
    """Orthographic shadow of a mesh along one axis, as a boolean mask."""
    keep = [axis for axis in range(3) if axis != drop_axis]
    size = np.ceil((CANVAS_HIGH[keep] - CANVAS_LOW[keep]) / pixel).astype(int)
    flat = (mesh.triangles[:, :, keep] - CANVAS_LOW[keep]) / pixel
    flat = np.clip(flat, -10.0, size.max() + 10.0)
    image = Image.new('L', (int(size[0]), int(size[1])), 0)
    pen = ImageDraw.Draw(image)
    for triangle in flat:
        pen.polygon([tuple(corner) for corner in triangle], fill=255)
    return np.asarray(image) > 0


def volume_overlap(mesh: trimesh.Trimesh, ref: trimesh.Trimesh) -> dict:
    """Solid overlap with the reference.

    A clean boolean is used when the submission is a proper solid. When
    it is not, occupancy is sampled on a grid, which still gives a fair
    number for a leaky or self-intersecting mesh.
    """
    if mesh.is_watertight:
        try:
            shared = trimesh.boolean.intersection(
                [mesh, ref],
                engine='manifold'
            )
            common = float(shared.volume)
            union = float(mesh.volume + ref.volume - common)
            if union > 0 and 0 <= common <= union:
                return {
                    'iou': common / union,
                    'extra_mm3': float(mesh.volume - common),
                    'missing_mm3': float(ref.volume - common),
                    'method': 'boolean'
                }
        except Exception:
            pass
    return voxel_overlap(mesh, ref)


def voxel_overlap(mesh: trimesh.Trimesh, ref: trimesh.Trimesh) -> dict:
    """Solid overlap estimated by sampling occupancy on a regular grid."""
    low = np.maximum(np.minimum(mesh.bounds[0], ref.bounds[0]), CANVAS_LOW)
    high = np.minimum(np.maximum(mesh.bounds[1], ref.bounds[1]), CANVAS_HIGH)
    axes = [np.arange(low[i], high[i], VOXEL_PITCH) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    in_mesh = signed_distance(grid, mesh) < 0
    in_ref = signed_distance(grid, ref) < 0
    union = int((in_mesh | in_ref).sum())
    cell = VOXEL_PITCH**3
    return {
        'iou': float((in_mesh & in_ref).sum() / union) if union else 0.0,
        'extra_mm3': float((in_mesh & ~in_ref).sum() * cell),
        'missing_mm3': float((in_ref & ~in_mesh).sum() * cell),
        'method': 'voxel'
    }


# --- Index ---------------------------------------------------------------

def components(measured: dict, anchors: dict) -> dict:
    """Rescale each part so the bounding box is 0 and the reference is 1."""
    f1 = above_anchor(
        measured['fscore'][f'{INDEX_THRESHOLD}mm']['f'],
        anchors['f1']
    )
    iou = above_anchor(measured['volume']['iou'], anchors['iou'])
    chamfer = float(np.clip(
        1.0 - measured['chamfer_mm'] / anchors['chamfer_mm'],
        0.0,
        1.0
    ))
    return {
        'geometry': float(np.mean([f1, iou, chamfer])),
        'silhouette': above_anchor(
            measured['silhouette']['mean'],
            anchors['silhouette']
        ),
        'regions': above_anchor(
            measured['regions']['mean'],
            anchors['regions']
        ),
        'f1': f1,
        'iou': iou,
        'chamfer': chamfer
    }


def above_anchor(value: float, anchor: float) -> float:
    """Rescale so the anchor maps to 0 and a perfect 1 stays at 1."""
    return float(np.clip((value - anchor) / (1.0 - anchor), 0.0, 1.0))


def index_from(parts: dict) -> float:
    """The weighted sum of the three parts, on a 0 to 100 scale."""
    total = sum(weight * parts[name] for name, weight in WEIGHTS.items())
    return round(100.0 * total, 2)


if __name__ == '__main__':
    main()
