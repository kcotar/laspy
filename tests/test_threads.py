"""Point record copies and the COPC octree, on more points than one thread's share."""

import numpy as np
import pytest

import laspy
from laspy import copcwriter, threads

NUM_POINTS = 5 * threads.CHUNK_SIZE + 7


@pytest.fixture(autouse=True)
def four_threads(monkeypatch):
    monkeypatch.setenv("LASPY_NUM_THREADS", "4")


@pytest.fixture
def las():
    """A sloping surface with some height, in file order, no point like another"""
    rng = np.random.default_rng(554)
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = [0.01, 0.01, 0.01]
    header.offsets = [500_000.0, 100_000.0, 0.0]
    header.add_extra_dim(
        laspy.ExtraBytesParams(
            "height", "i2", scales=np.array([0.1]), offsets=np.array([0.0])
        )
    )
    las = laspy.LasData(
        header, laspy.ScaleAwarePointRecord.zeros(NUM_POINTS, header=header)
    )
    las.X = rng.integers(0, 40_000, NUM_POINTS)
    las.Y = rng.integers(0, 50_000, NUM_POINTS)
    las.Z = las.X // 10 + rng.integers(0, 1000, NUM_POINTS)
    las.points.array["height"] = np.arange(NUM_POINTS) % 30_000
    las.number_of_returns = np.arange(NUM_POINTS) % 5 + 1
    las.return_number = np.ones(NUM_POINTS, np.uint8)
    las.withheld = np.arange(NUM_POINTS) % 2
    las.classification = np.arange(NUM_POINTS) % 7
    las.gps_time = np.arange(NUM_POINTS) / 4
    return las


def test_number_of_threads(monkeypatch):
    assert threads.get_num_threads() == 4
    monkeypatch.delenv("LASPY_NUM_THREADS")
    assert threads.get_num_threads() >= 1


@pytest.mark.parametrize("point_format", [6, 7])
def test_a_copied_record_keeps_every_value(las, point_format):
    if point_format != 6:
        las = laspy.convert(las, point_format_id=point_format)
    las.add_extra_dim(laspy.ExtraBytesParams("order", "u4"))

    index = np.arange(NUM_POINTS)
    assert las.point_format.id == point_format
    assert np.array_equal(las.points.array["height"], index % 30_000)
    assert np.array_equal(las.number_of_returns, index % 5 + 1)
    assert np.all(las.return_number == 1)
    assert np.array_equal(las.withheld, index % 2)
    assert not np.any(las.synthetic)
    assert np.array_equal(las.classification, index % 7)
    assert np.array_equal(las.gps_time, index / 4)
    assert not np.any(las.order)


def test_morton_order_keeps_equal_codes_in_file_order():
    codes = (
        np.random.default_rng(1).integers(0, 1000, NUM_POINTS).astype(np.uint64) << 50
    )
    order = copcwriter._morton_order(codes, np.int32)
    assert np.array_equal(order, np.argsort(codes, kind="stable"))


def test_octree_nodes_hold_what_they_should(las):
    octree = copcwriter._build_octree(
        las.points, las.header, target_points_per_node=20_000
    )

    indices = np.concatenate([chunk.point_indices for chunk in octree.chunks])
    assert np.array_equal(np.sort(indices), np.arange(NUM_POINTS))

    keys = [chunk.key for chunk in octree.chunks]
    assert len(set(keys)) == len(keys)
    assert max(key.level for key in keys) >= 3
    xyz = np.column_stack([las.x, las.y, las.z])
    for chunk in octree.chunks:
        key = chunk.key
        side = 2 * octree.halfsize / 2**key.level
        corner = (
            octree.center - octree.halfsize + np.array([key.x, key.y, key.z]) * side
        )
        in_node = xyz[chunk.point_indices] - corner
        assert in_node.min() >= -1e-6 and in_node.max() <= side + 1e-6
        if any(child in keys for child in key.childs()):
            # an inner node keeps one point per grid cell
            cells = np.floor(in_node / side * (148 if key.level == 0 else 222))
            assert len(np.unique(cells, axis=0)) == len(cells)
        else:
            assert len(in_node) <= 20_000
