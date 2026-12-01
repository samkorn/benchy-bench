"""Building the scoring reference from the official 3DBenchy file."""

import hashlib

import numpy as np
import pytest

from benchy_bench import reference
from benchy_bench.reference import (
    COLLAPSED_FACES,
    EXPECTED_FACES,
    EXPECTED_VERTICES,
    OFFICIAL_PATH,
    OFFICIAL_SHA256,
    build_reference,
    clean,
    difference_from_committed,
    to_task_frame,
)


@pytest.fixture(scope='module')
def built():
    """The reference, freshly built from the official file."""
    return build_reference()


def test_official_file_is_unmodified():
    """The file in the repository is the official one, byte for byte."""
    digest = hashlib.sha256(OFFICIAL_PATH.read_bytes()).hexdigest()
    assert digest == OFFICIAL_SHA256


def test_clean_up_removes_only_collapsed_triangles(built):
    """Exactly 552 triangles go, and what is left is one closed solid."""
    official_triangles = (OFFICIAL_PATH.stat().st_size - 84) // 50
    assert official_triangles - len(built.faces) == COLLAPSED_FACES
    assert len(built.faces) == EXPECTED_FACES
    assert len(built.vertices) == EXPECTED_VERTICES
    assert built.is_watertight
    assert built.body_count == 1


def test_reference_sits_in_the_task_frame(built):
    """Stern at X = 0, centred on Y = 0, bottom on Z = 0, true size."""
    low, high = built.bounds
    assert low[0] == 0.0
    assert low[2] == 0.0
    assert low[1] == pytest.approx(-high[1])
    assert np.allclose(built.extents, (60.0, 31.0, 48.0), atol=0.01)


def test_committed_reference_is_what_the_build_produces(built):
    """The mesh scores are measured against is the documented build."""
    assert difference_from_committed(built) is None


def test_clean_merges_corners_and_drops_collapsed_triangles():
    """Shared corners become one vertex; a collapsed triangle is dropped."""
    corners = np.array(
        [
            [0, 0, 0], [1, 0, 0], [0, 1, 0],
            [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [1, 0, 0], [1, 0, 0], [0, 1, 0]
        ],
        dtype=np.float32
    )
    faces = np.arange(9).reshape(3, 3)
    vertices, kept = clean(corners, faces)
    assert len(vertices) == 4
    assert len(kept) == 2


def test_clean_keeps_flat_triangles_with_distinct_corners():
    """Three distinct corners on one line are kept: they close edges."""
    corners = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32)
    vertices, kept = clean(corners, np.array([[0, 1, 2]]))
    assert len(vertices) == 3
    assert len(kept) == 1


def test_backwards_mesh_is_turned_exactly():
    """A mesh whose tall end is at -X is turned half a turn about Z."""
    points = np.array(
        [[0, -1, 0], [0, 1, 5], [10, -1, 0], [10, 2, 1]],
        dtype=np.float64
    )
    placed = to_task_frame(points)
    assert placed[:, 0].min() == 0.0
    assert placed[:, 2].min() == 0.0
    tall_end = placed[np.argmax(placed[:, 2])]
    assert tall_end[0] == 10.0
    assert placed[:, 1].min() == -placed[:, 1].max()


def test_a_different_official_file_is_refused(tmp_path, monkeypatch):
    """Building from anything but the documented file is an error."""
    impostor = tmp_path / '3DBenchy.stl'
    impostor.write_bytes(b"not the official file")
    monkeypatch.setattr(reference, 'OFFICIAL_PATH', impostor)
    with pytest.raises(ValueError, match="not the official file"):
        build_reference()
