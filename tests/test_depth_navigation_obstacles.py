"""Characterization tests for C12, obstacle avoidance.

Covers aibox/resources/depth_navigation_functions.py: map_obstacles,
check_obstacles_between_points, find_obstacle_target_point, plus one
simple-grid test each for the pathfinding helpers aibox doesn't call
(astar, dijkstra, fast_pathfinding, smooth_path).

The functions open OpenCV windows inside their logic, so the GUI calls are
patched to no-ops.
"""

import numpy as np
import pytest

from resources import depth_navigation_functions as navigation


def do_nothing(*args, **kwargs):
    return None


def no_key_pressed(*args, **kwargs):
    return -1


@pytest.fixture(autouse=True)
def no_gui(monkeypatch):
    monkeypatch.setattr(navigation.cv2, "imshow", do_nothing)
    monkeypatch.setattr(navigation.cv2, "setWindowProperty", do_nothing)
    monkeypatch.setattr(navigation.cv2, "waitKey", no_key_pressed)


def bounding_box(center_x, center_y, width=10, height=10, depth=1.0):
    """A bounding box as bracelet.py passes it: [x, y, w, h, id, cls, conf, depth]."""
    track_id = 0
    class_id = 0
    confidence = 0.9
    return [center_x, center_y, width, height, track_id, class_id, confidence, depth]


IMAGE_SIZE = 100
OBSTACLE_THRESHOLD = 1  # as bracelet.navigate_hand passes it
CLEARING_MARGIN = 10  # bbs_dilation in map_obstacles

# Hand bottom-left, target top-right, both far from the image edges.
HAND_DEPTH = 1.0
HAND = bounding_box(20, 80, depth=HAND_DEPTH)
TARGET = bounding_box(80, 20)


def depth_map_filled_with(value, height=IMAGE_SIZE, width=IMAGE_SIZE):
    return np.full((height, width), value)


def empty_mask():
    return np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.uint8)


# --- map_obstacles ---------------------------------------------------------


def test_map_obstacles_returns_uint8_mask_with_depth_map_shape():
    depth_map = depth_map_filled_with(1.0, height=100, width=120)

    mask = navigation.map_obstacles(HAND, TARGET, depth_map, metric=True)

    assert mask.dtype == np.uint8
    assert mask.shape == (100, 120)


@pytest.mark.parametrize("metric", [True, False])
def test_map_obstacles_flat_depth_map_gives_empty_mask(metric):
    flat_depth_map = depth_map_filled_with(HAND_DEPTH)

    mask = navigation.map_obstacles(HAND, TARGET, flat_depth_map, metric)

    assert not mask.any()


def test_map_obstacles_metric_marks_pixels_closer_than_hand():
    depth_map = depth_map_filled_with(2.0)  # background behind the hand
    depth_map[45:55, 45:55] = 0.5  # closer than the hand

    mask = navigation.map_obstacles(HAND, TARGET, depth_map, metric=True)

    assert mask[50, 50] == 1
    assert mask[5, 95] == 0


def test_map_obstacles_disparity_marks_pixels_with_larger_disparity():
    # metric=False: values are disparity, so larger means closer.
    hand_disparity = 100.0
    hand = bounding_box(20, 80, depth=hand_disparity)
    depth_map = depth_map_filled_with(50.0)
    depth_map[45:55, 45:55] = 200.0

    mask = navigation.map_obstacles(hand, TARGET, depth_map, metric=False)

    assert mask[50, 50] == 1
    assert mask[5, 95] == 0


def test_map_obstacles_dilates_each_obstacle_pixel_to_3x3():
    depth_map = depth_map_filled_with(2.0)
    depth_map[50, 50] = 0.5
    expected = empty_mask()
    expected[49:52, 49:52] = 1

    mask = navigation.map_obstacles(HAND, TARGET, depth_map, metric=True)

    np.testing.assert_array_equal(mask, expected)


def test_map_obstacles_clears_hand_box_with_10px_margin():
    everything_closer = depth_map_filled_with(0.5)
    hand_center_x, hand_center_y, hand_width = HAND[:3]
    hand_left_edge = int(hand_center_x - hand_width / 2)
    first_cleared_column = hand_left_edge - CLEARING_MARGIN

    mask = navigation.map_obstacles(HAND, TARGET, everything_closer, metric=True)

    # The obstacle just left of the cleared area dilates one pixel into it.
    assert mask[hand_center_y, first_cleared_column] == 1
    assert mask[hand_center_y, first_cleared_column + 1] == 0


def test_map_obstacles_clears_target_box():
    everything_closer = depth_map_filled_with(0.5)
    target_center_x, target_center_y = TARGET[:2]

    mask = navigation.map_obstacles(HAND, TARGET, everything_closer, metric=True)

    assert mask[target_center_y, target_center_x] == 0


def test_map_obstacles_marks_closer_pixels_between_hand_and_target():
    everything_closer = depth_map_filled_with(0.5)

    mask = navigation.map_obstacles(HAND, TARGET, everything_closer, metric=True)

    assert mask[50, 50] == 1


def test_map_obstacles_box_at_top_left_edge_is_not_cleared():
    everything_closer = depth_map_filled_with(0.5)
    hand_in_corner = bounding_box(5, 5, depth=HAND_DEPTH)

    mask = navigation.map_obstacles(hand_in_corner, TARGET, everything_closer, metric=True)

    # QUIRK: hand_top - 10 is negative, so the slice start wraps to the end of
    # the array, the slice is empty and the hand box is left marked as obstacle.
    assert mask[5, 5] == 1


# --- check_obstacles_between_points ----------------------------------------


def test_check_obstacles_wall_between_hand_and_target_is_true():
    mask = empty_mask()
    mask[:, 50] = 1  # vertical wall

    has_obstacle = navigation.check_obstacles_between_points(HAND, TARGET, mask, OBSTACLE_THRESHOLD)

    assert has_obstacle is True


def test_check_obstacles_clear_path_is_false():
    mask = empty_mask()
    mask[:, 95] = 1  # wall outside the hand-target rectangle

    has_obstacle = navigation.check_obstacles_between_points(HAND, TARGET, mask, OBSTACLE_THRESHOLD)

    assert has_obstacle is False


def test_check_obstacles_horizontally_aligned_ignores_wall():
    mask = empty_mask()
    mask[:, 50] = 1
    hand_left = bounding_box(20, 50)
    target_right_same_row = bounding_box(80, 50)

    has_obstacle = navigation.check_obstacles_between_points(
        hand_left, target_right_same_row, mask, OBSTACLE_THRESHOLD
    )

    # QUIRK: hand and target on the same row (or column) always return False,
    # even with a wall between them ("TO EXPAND" in the code).
    assert has_obstacle is False


# The way bracelet.navigate_hand chains them: map_obstacles, then the check.
DEPTH_UNITS = pytest.mark.parametrize(
    "metric, hand_depth, background_depth, wall_depth",
    [
        (True, 1.0, 2.0, 0.5),  # metres: smaller is closer
        (False, 100.0, 50.0, 200.0),  # disparity: larger is closer
    ],
)


@DEPTH_UNITS
def test_check_obstacles_on_mapped_depth_without_wall_is_false(
    metric, hand_depth, background_depth, wall_depth
):
    hand = bounding_box(20, 80, depth=hand_depth)
    depth_map = depth_map_filled_with(background_depth)

    obstacle_mask = navigation.map_obstacles(hand, TARGET, depth_map, metric)
    has_obstacle = navigation.check_obstacles_between_points(
        hand, TARGET, obstacle_mask, OBSTACLE_THRESHOLD
    )

    assert has_obstacle is False


@DEPTH_UNITS
def test_check_obstacles_on_mapped_depth_with_wall_is_true(
    metric, hand_depth, background_depth, wall_depth
):
    hand = bounding_box(20, 80, depth=hand_depth)
    depth_map = depth_map_filled_with(background_depth)
    depth_map[:, 48:52] = wall_depth

    obstacle_mask = navigation.map_obstacles(hand, TARGET, depth_map, metric)
    has_obstacle = navigation.check_obstacles_between_points(
        hand, TARGET, obstacle_mask, OBSTACLE_THRESHOLD
    )

    assert has_obstacle is True


# --- find_obstacle_target_point --------------------------------------------

# Hand (20, 90) and target (80, 10) span the ROI rows 10..89, cols 20..79.
HAND_BELOW_LEFT = bounding_box(20, 90)
TARGET_ABOVE_RIGHT = bounding_box(80, 10)
HAND_BELOW_RIGHT = bounding_box(80, 90)
TARGET_ABOVE_LEFT = bounding_box(20, 10)
ROI_TOP = 10
ROI_LEFT = 20

DEFAULT_LEEWAY = 10

# The block below sits at ROI rows 30..49, cols 10..49. Harris corners, after
# dilation, are found one pixel outside it.
BLOCK_TOP_ROW_IN_ROI = 30
LEFT_CORNER_X_IN_ROI = 9
RIGHT_CORNER_X_IN_ROI = 51
TOP_CORNER_Y_IN_ROI = 29


def block_mask():
    """Obstacle block at image rows 40..59, cols 30..69."""
    mask = empty_mask()
    mask[40:60, 30:70] = 1
    return mask


def region_of_interest(mask):
    return mask[ROI_TOP:90, ROI_LEFT:80]


def test_find_obstacle_target_point_moving_right_picks_left_corner_plus_leeway():
    expected_point = [LEFT_CORNER_X_IN_ROI + DEFAULT_LEEWAY, TOP_CORNER_Y_IN_ROI + DEFAULT_LEEWAY]

    point, _ = navigation.find_obstacle_target_point(HAND_BELOW_LEFT, TARGET_ABOVE_RIGHT, block_mask())

    assert point == expected_point


def test_find_obstacle_target_point_moving_left_picks_right_corner_plus_leeway():
    expected_point = [RIGHT_CORNER_X_IN_ROI + DEFAULT_LEEWAY, TOP_CORNER_Y_IN_ROI + DEFAULT_LEEWAY]

    point, _ = navigation.find_obstacle_target_point(HAND_BELOW_RIGHT, TARGET_ABOVE_LEFT, block_mask())

    assert point == expected_point


def test_find_obstacle_target_point_leeway_lands_on_the_obstacle():
    roi = region_of_interest(block_mask())

    point, _ = navigation.find_obstacle_target_point(HAND_BELOW_LEFT, TARGET_ABOVE_RIGHT, block_mask())
    point_x, point_y = point

    # QUIRK: leeway is always added, so moving right the left corner is shifted
    # right and down, onto the obstacle, instead of away from it.
    assert roi[point_y, point_x] == 1


def test_find_obstacle_target_point_leeway_zero_returns_raw_corner():
    point, _ = navigation.find_obstacle_target_point(
        HAND_BELOW_LEFT, TARGET_ABOVE_RIGHT, block_mask(), leeway=0
    )

    assert point == [LEFT_CORNER_X_IN_ROI, TOP_CORNER_Y_IN_ROI]


def test_find_obstacle_target_point_returns_roi_coordinates():
    corner_in_image = [LEFT_CORNER_X_IN_ROI + ROI_LEFT, TOP_CORNER_Y_IN_ROI + ROI_TOP]

    point, _ = navigation.find_obstacle_target_point(
        HAND_BELOW_LEFT, TARGET_ABOVE_RIGHT, block_mask(), leeway=0
    )

    # QUIRK: the point is in ROI coordinates, not image coordinates; the caller
    # (bracelet.navigate_hand) uses it as an image point.
    assert point == [LEFT_CORNER_X_IN_ROI, TOP_CORNER_Y_IN_ROI]
    assert point != corner_in_image


def test_find_obstacle_target_point_roi_min_y_is_top_obstacle_row_in_roi():
    _, roi_min_y = navigation.find_obstacle_target_point(HAND_BELOW_LEFT, TARGET_ABOVE_RIGHT, block_mask())

    # Distance from the ROI top; navigate_hand says "Move back!" at <= 5.
    assert roi_min_y == BLOCK_TOP_ROW_IN_ROI


def test_find_obstacle_target_point_no_corners_returns_target():
    full_roi_without_corners = np.ones((IMAGE_SIZE, IMAGE_SIZE), np.uint8)
    target_center = TARGET_ABOVE_RIGHT[:2]

    point, roi_min_y = navigation.find_obstacle_target_point(
        HAND_BELOW_LEFT, TARGET_ABOVE_RIGHT, full_roi_without_corners
    )

    assert point == target_center
    assert roi_min_y == 0


def test_find_obstacle_target_point_no_obstacle_in_roi_raises():
    no_obstacles = empty_mask()

    # QUIRK: np.min of an empty argwhere raises instead of returning the target.
    with pytest.raises(ValueError):
        navigation.find_obstacle_target_point(HAND_BELOW_LEFT, TARGET_ABOVE_RIGHT, no_obstacles)


# --- pathfinding helpers (not called by aibox) ------------------------------

TRAVERSABLE = 0.5  # depth_threshold: cells at or above it can be entered
START = (0, 0)
GOAL = (4, 0)
STRAIGHT_PATH = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
LONGER_THAN_ANY_PATH = 100


def open_grid():
    """A 5x5 depth map where every cell is traversable."""
    return np.ones((5, 5))


def test_astar_straight_line_on_open_grid():
    path = navigation.astar(START, GOAL, open_grid(), TRAVERSABLE, LONGER_THAN_ANY_PATH)

    assert path == STRAIGHT_PATH


def test_astar_truncates_to_stop_condition():
    stop_condition = 2

    path = navigation.astar(START, GOAL, open_grid(), TRAVERSABLE, stop_condition)

    assert path == STRAIGHT_PATH[:stop_condition]


def test_astar_goes_around_blocked_cells():
    grid = open_grid()
    grid[0:4, 2] = 0  # wall at x=2, open only at y=4
    gap_in_wall = (2, 4)

    path = navigation.astar(START, GOAL, grid, TRAVERSABLE, LONGER_THAN_ANY_PATH)
    blocked_cells_on_path = [(x, y) for x, y in path if grid[y, x] < TRAVERSABLE]

    assert path[0] == START
    assert path[-1] == GOAL
    assert gap_in_wall in path
    assert blocked_cells_on_path == []


def test_dijkstra_straight_line_truncated_to_stop_condition():
    stop_condition = 3

    path = navigation.dijkstra(START, GOAL, open_grid(), TRAVERSABLE, stop_condition)

    assert path == STRAIGHT_PATH[:stop_condition]


def test_fast_pathfinding_x_1_returns_only_start():
    steps = 1

    path = navigation.fast_pathfinding(START, GOAL, open_grid(), TRAVERSABLE, steps)

    assert path == [START]


def test_fast_pathfinding_x_2_returns_empty():
    steps = 2

    path = navigation.fast_pathfinding(START, GOAL, open_grid(), TRAVERSABLE, steps)

    # QUIRK: x is both the number of times the goal must be reached and the
    # path length returned; the goal is reached once, so any x >= 2 gives [].
    assert path == []


def test_smooth_path_long_segment_returns_first_segment_only():
    path = [(0, 0), (10, 0), (20, 0)]
    step_size = 5

    smoothed = navigation.smooth_path(path, step_size)

    assert smoothed == [(0, 0), (10, 0)]


def test_smooth_path_short_segments_returns_last_point_only():
    path = [(0, 0), (1, 0), (2, 0)]
    step_size = 5

    smoothed = navigation.smooth_path(path, step_size)

    # QUIRK: when no segment is longer than step_size the start point is
    # dropped and only the last point is returned.
    assert smoothed == [(2, 0)]
