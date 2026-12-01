"""The scorer's fixed points and its handling of bad submissions.

These run the real measurements against the real reference mesh, so the
module takes a minute or two.
"""

import hashlib

import numpy as np
import pytest
import trimesh

from benchy_bench.scoring import (
    SOURCE_REF_PATH,
    axis_rotations,
    best_orientation,
    components,
    describe_rotation,
    index_from,
    load_anchors,
    load_reference,
    measure,
    score_file,
    seat,
)

FAST_SAMPLES = 40_000
# The file described in reference/README.md. Every score depends on it.
REFERENCE_SHA256 = (
    'bda2c80f10195078cbca11753584087341ec13d530ac9282482bcebf6de9c59b'
)


@pytest.fixture(scope='module')
def reference() -> trimesh.Trimesh:
    """The reference 3DBenchy in the task's frame."""
    return load_reference()


@pytest.fixture(scope='module')
def anchors() -> dict:
    """The index's zero point for each part."""
    return load_anchors()


def quick_index(mesh, reference, anchors) -> float:
    """The index of a mesh already in the reference frame."""
    measured = measure(mesh, reference, samples=FAST_SAMPLES)
    return index_from(components(measured, anchors))


def test_reference_file_is_the_documented_one(reference):
    """The reference is the documented file, and it is a clean solid."""
    digest = hashlib.sha256(SOURCE_REF_PATH.read_bytes()).hexdigest()
    assert digest == REFERENCE_SHA256
    assert reference.is_watertight
    assert np.allclose(reference.extents, (60.0, 31.0, 48.0), atol=0.01)


def test_reference_scores_100(reference, anchors):
    """The real Benchy, compared with itself, is a perfect score."""
    assert quick_index(reference, reference, anchors) > 99.5


def test_bounding_box_scores_0(reference, anchors):
    """A solid block the size of the Benchy is the zero point."""
    box = trimesh.creation.box(extents=reference.extents)
    box.apply_translation(reference.bounds.mean(axis=0))
    assert quick_index(box, reference, anchors) < 1.5


def test_convex_hull_sits_in_between(reference, anchors):
    """The right outline with no detail is worth roughly 40 points."""
    index = quick_index(reference.convex_hull, reference, anchors)
    assert 35.0 < index < 45.0


def test_wrong_size_is_penalised(reference, anchors):
    """Size is never normalised: a Benchy at 1.5 times scale scores low."""
    big = reference.copy()
    big.apply_scale(1.5)
    seat(big)
    assert quick_index(big, reference, anchors) < 40.0


def test_backwards_boat_is_turned(reference, anchors):
    """A perfect boat facing -X is scored turned, and still scores 100."""
    backwards = reference.copy()
    half_turn = trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1])
    backwards.apply_transform(half_turn)
    _, measured, record = best_orientation(backwards, reference, anchors)
    assert not record['as_specified']
    assert record['applied'] == 'X<--X Y<--Y Z<-+Z'
    assert index_from(components(measured, anchors)) > 99.5
    assert record['index_as_submitted'] < 90.0


def test_correct_pose_is_kept(reference, anchors):
    """A submission in the specified pose is scored as submitted."""
    _, _, record = best_orientation(reference, reference, anchors)
    assert record['as_specified']
    assert record['applied'] == 'none'


def test_axis_rotations_are_the_24_proper_ones():
    """Identity first, then 23 more, all distinct proper rotations."""
    rotations = axis_rotations()
    assert len(rotations) == 24
    assert describe_rotation(rotations[0]) == 'none'
    assert all(np.isclose(np.linalg.det(r), 1.0) for r in rotations)
    assert len({r.tobytes() for r in rotations}) == 24


def test_unreadable_file_scores_0(tmp_path):
    """A file that is not a mesh is invalid, not an exception."""
    junk = tmp_path / 'benchy.stl'
    junk.write_text("this is not a mesh")
    result = score_file(junk)
    assert result['valid'] is False
    assert result['index'] == 0.0
    assert result['problems']


def test_score_file_reports_every_part(tmp_path):
    """A real mesh comes back valid, with the index and its three parts."""
    path = tmp_path / 'benchy.stl'
    trimesh.creation.box(extents=(60.0, 31.0, 48.0)).export(path)
    result = score_file(path, best_fit=False)
    assert result['valid'] is True
    assert 0.0 <= result['index'] <= 10.0
    assert set(result['components']) >= {'geometry', 'silhouette', 'regions'}
    assert result['mesh']['watertight'] is True
