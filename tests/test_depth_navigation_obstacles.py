"""Characterization tests for C12, obstacle avoidance.

Covers aibox/resources/depth_navigation_functions.py: map_obstacles,
check_obstacles_between_points, find_obstacle_target_point, plus one
simple-grid test each for the pathfinding helpers aibox doesn't call
(astar, dijkstra, fast_pathfinding, smooth_path).

The functions open OpenCV windows inside their logic, so the GUI calls are
patched to no-ops.
"""

import cv2
import numpy as np
import pytest

from resources import depth_navigation_functions as dnf


@pytest.fixture(autouse=True)
def no_gui(monkeypatch):
    monkeypatch.setattr(dnf.cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(dnf.cv2, "waitKey", lambda *a, **k: -1)
    monkeypatch.setattr(dnf.cv2, "setWindowProperty", lambda *a, **k: None)


def bb(x, y, w=10, h=10, depth=1.0):
    """A bounding box as bracelet.py passes it: [x, y, w, h, id, cls, conf, depth]."""
    return [x, y, w, h, 0, 0, 0.9, depth]


# Hand bottom-left, target top-right, both far from the image edges.
HAND = bb(20, 80)
TARGET = bb(80, 20)


# --- map_obstacles ---------------------------------------------------------


def test_map_obstacles_returns_uint8_mask_with_depth_map_shape():
    mask = dnf.map_obstacles(HAND, TARGET, np.full((100, 120), 1.0), metric=True)

    assert mask.dtype == np.uint8
    assert mask.shape == (100, 120)


@pytest.mark.parametrize("metric", [True, False])
def test_map_obstacles_flat_depth_map_gives_empty_mask(metric):
    hand = bb(20, 80, depth=2.0)
    mask = dnf.map_obstacles(hand, TARGET, np.full((100, 100), 2.0), metric)

    assert not mask.any()


def test_map_obstacles_metric_marks_pixels_closer_than_hand():
    depth = np.full((100, 100), 2.0)  # background behind the hand
    depth[45:55, 45:55] = 0.5  # closer than the hand
    mask = dnf.map_obstacles(bb(20, 80, depth=1.0), TARGET, depth, metric=True)

    assert mask[50, 50] == 1
    assert mask[5, 95] == 0


def test_map_obstacles_disparity_marks_pixels_with_larger_disparity():
    # metric=False: values are disparity, so larger means closer.
    depth = np.full((100, 100), 50.0)
    depth[45:55, 45:55] = 200.0
    mask = dnf.map_obstacles(bb(20, 80, depth=100.0), TARGET, depth, metric=False)

    assert mask[50, 50] == 1
    assert mask[5, 95] == 0


def test_map_obstacles_dilates_each_obstacle_pixel_to_3x3():
    depth = np.full((100, 100), 2.0)
    depth[50, 50] = 0.5
    mask = dnf.map_obstacles(bb(20, 80, depth=1.0), TARGET, depth, metric=True)

    expected = np.zeros((100, 100), np.uint8)
    expected[49:52, 49:52] = 1
    np.testing.assert_array_equal(mask, expected)


def test_map_obstacles_clears_hand_and_target_boxes_with_10px_margin():
    depth = np.full((100, 100), 0.5)  # everything closer than the hand
    mask = dnf.map_obstacles(bb(20, 80, depth=1.0), TARGET, depth, metric=True)

    # Hand box spans x 15..25, y 75..85; cleared 10 px beyond that.
    assert mask[80, 20] == 0
    assert mask[80, 7] == 0  # inside margin, 1 px from dilation edge
    assert mask[20, 80] == 0  # target centre
    assert mask[50, 50] == 1  # between them: obstacle


def test_map_obstacles_box_at_top_left_edge_is_not_cleared():
    depth = np.full((100, 100), 0.5)
    hand = bb(5, 5, depth=1.0)
    mask = dnf.map_obstacles(hand, TARGET, depth, metric=True)

    # QUIRK: hand_top - 10 is negative, so the slice start wraps to the end of
    # the array, the slice is empty and the hand box is left marked as obstacle.
    assert mask[5, 5] == 1


# --- check_obstacles_between_points ----------------------------------------


def test_check_obstacles_wall_between_hand_and_target_is_true():
    mask = np.zeros((100, 100), np.uint8)
    mask[:, 50] = 1  # vertical wall
    assert dnf.check_obstacles_between_points(HAND, TARGET, mask, 1) is True


def test_check_obstacles_clear_path_is_false():
    mask = np.zeros((100, 100), np.uint8)
    mask[:, 95] = 1  # wall outside the hand-target rectangle
    assert dnf.check_obstacles_between_points(HAND, TARGET, mask, 1) is False


def test_check_obstacles_horizontally_aligned_ignores_wall():
    mask = np.zeros((100, 100), np.uint8)
    mask[:, 50] = 1
    hand, target = bb(20, 50), bb(80, 50)

    # QUIRK: hand and target on the same row (or column) always return False,
    # even with a wall between them ("TO EXPAND" in the code).
    assert dnf.check_obstacles_between_points(hand, target, mask, 1) is False


@pytest.mark.parametrize(
    "metric, hand_depth, background, wall",
    [
        (True, 1.0, 2.0, 0.5),  # metres: smaller is closer
        (False, 100.0, 50.0, 200.0),  # disparity: larger is closer
    ],
)
def test_check_obstacles_on_map_obstacles_mask(metric, hand_depth, background, wall):
    # The way bracelet.navigate_hand chains them: mask, then threshold 1.
    hand = bb(20, 80, depth=hand_depth)
    depth = np.full((100, 100), background)
    assert dnf.check_obstacles_between_points(
        hand, TARGET, dnf.map_obstacles(hand, TARGET, depth, metric), 1
    ) is False

    depth[:, 48:52] = wall
    assert dnf.check_obstacles_between_points(
        hand, TARGET, dnf.map_obstacles(hand, TARGET, depth, metric), 1
    ) is True


# --- find_obstacle_target_point --------------------------------------------


def block_mask():
    """Obstacle block at image rows 40..59, cols 30..69."""
    mask = np.zeros((100, 100), np.uint8)
    mask[40:60, 30:70] = 1
    return mask


def test_find_obstacle_target_point_moving_right_picks_left_corner():
    # Hand (20, 90) up-right to target (80, 10): ROI is rows 10..89, cols 20..79,
    # so the block sits at ROI rows 30..49, cols 10..49.
    point, roi_min_y = dnf.find_obstacle_target_point(bb(20, 90), bb(80, 10), block_mask())

    # QUIRK: the point is in ROI coordinates, not image coordinates; the caller
    # (bracelet.navigate_hand) uses it as an image point.
    # QUIRK: leeway is always added, so moving right the left corner (x 9)
    # is shifted right, into the obstacle, instead of away from it.
    assert point == [19, 39]
    assert roi_min_y == 30  # QUIRK: ROI row, image row is 40


def test_find_obstacle_target_point_moving_left_picks_right_corner():
    point, roi_min_y = dnf.find_obstacle_target_point(bb(80, 90), bb(20, 10), block_mask())

    # Right corner at ROI x 51, plus leeway.
    assert point == [61, 39]
    assert roi_min_y == 30


def test_find_obstacle_target_point_custom_leeway():
    point, _ = dnf.find_obstacle_target_point(bb(20, 90), bb(80, 10), block_mask(), leeway=0)
    assert point == [9, 29]


def test_find_obstacle_target_point_roi_min_y_is_top_obstacle_row_in_roi():
    mask = np.zeros((100, 100), np.uint8)
    mask[13:16, 40:60] = 1
    _, roi_min_y = dnf.find_obstacle_target_point(bb(20, 90), bb(80, 10), mask)

    assert roi_min_y == 3  # image row 13 minus ROI top 10; navigate_hand says "Move back!" at <= 5


def test_find_obstacle_target_point_no_corners_returns_target():
    # A fully filled ROI has no Harris corners.
    full = np.ones((100, 100), np.uint8)
    point, roi_min_y = dnf.find_obstacle_target_point(bb(20, 90), bb(80, 10), full)

    assert point == [80, 10]
    assert roi_min_y == 0


def test_find_obstacle_target_point_no_obstacle_in_roi_raises():
    empty = np.zeros((100, 100), np.uint8)

    # QUIRK: np.min of an empty argwhere raises instead of returning the target.
    with pytest.raises(ValueError):
        dnf.find_obstacle_target_point(bb(20, 90), bb(80, 10), empty)


# --- pathfinding helpers (not called by aibox) ------------------------------


GRID = np.ones((5, 5))  # all traversable at threshold 0.5
STRAIGHT = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]


def test_astar_straight_line_on_open_grid():
    assert dnf.astar((0, 0), (4, 0), GRID, 0.5, 10) == STRAIGHT


def test_astar_truncates_to_stop_condition():
    assert dnf.astar((0, 0), (4, 0), GRID, 0.5, 2) == STRAIGHT[:2]


def test_astar_goes_around_blocked_cells():
    grid = np.ones((5, 5))
    grid[0:4, 2] = 0  # wall at x=2, open only at y=4
    path = dnf.astar((0, 0), (4, 0), grid, 0.5, 100)

    assert path[0] == (0, 0) and path[-1] == (4, 0)
    assert all(grid[y, x] >= 0.5 for x, y in path[1:])
    assert (2, 4) in path


def test_dijkstra_straight_line_truncated_to_stop_condition():
    assert dnf.dijkstra((0, 0), (4, 0), GRID, 0.5, 3) == STRAIGHT[:3]


def test_fast_pathfinding_x_1_returns_only_start():
    assert dnf.fast_pathfinding((0, 0), (4, 0), GRID, 0.5, 1) == [(0, 0)]


def test_fast_pathfinding_x_2_returns_empty():
    # QUIRK: x is both the number of times the goal must be reached and the
    # path length returned; the goal is reached once, so any x >= 2 gives [].
    assert dnf.fast_pathfinding((0, 0), (4, 0), GRID, 0.5, 2) == []


def test_smooth_path_long_segment_returns_first_segment_only():
    assert dnf.smooth_path([(0, 0), (10, 0), (20, 0)], 5) == [(0, 0), (10, 0)]


def test_smooth_path_short_segments_returns_last_point_only():
    # QUIRK: when no segment is longer than step_size the start point is
    # dropped and only the last point is returned.
    assert dnf.smooth_path([(0, 0), (1, 0), (2, 0)], 5) == [(2, 0)]
