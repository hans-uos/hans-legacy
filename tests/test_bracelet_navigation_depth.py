"""Characterization tests for C13, the navigation state machine, with depth.

`BraceletController.navigate_hand` with a synthetic depth map. With depth,
it looks for obstacles between hand and target (C12) and then either guides
to the target as usual, guides to a detour point next to the obstacle, or
tells the user to move back.

The guide/grasp/search/stop states without depth are covered in
test_bracelet_navigation.py.
"""

import numpy as np
import pytest

from bracelet import BeltOrientationType, BeltVibrationTimerOption, BraceletController
from helpers.depth_maps import DEPTH_UNITS, depth_map_filled_with
from helpers.fake_belt import FakeBelt
from resources import depth_navigation_functions as obstacle_avoidance

HAND_CLSS = [80, 81]
TARGET_CLS = 39
INTENSITIES = {"right": 70, "left": 40, "top": 60, "bottom": 30}

# The scene: a 400 × 600 image. The hand is at the bottom left, the target at
# the top right, so without obstacles the hand is guided up and to the right.
IMAGE_HEIGHT = 600
IMAGE_WIDTH = 400
HAND_POSITION = (100, 500)
TARGET_POSITION = (300, 100)
# The region between the hand and target centers starts at the target's
# center row; roi_min_y counts rows from there.
ROI_TOP_ROW = 100
# Obstacle pixels are dilated by one pixel, so an obstacle starting at image
# row r gives roi_min_y = r - 1 - ROI_TOP_ROW.
OBSTACLE_DILATION = 1
# navigate_hand says "Move back!" when roi_min_y is at most this.
MOVE_BACK_ROI_MIN_Y = 5


def detection(x, y, w, h, cls, depth):
    """One detection in the 8-field layout: [xc, yc, w, h, id, cls, conf, depth]."""
    track_id = -1
    confidence = 0.9
    return np.array([x, y, w, h, track_id, cls, confidence, depth], dtype=float)


def hand_with_depth(depth):
    x, y = HAND_POSITION
    return detection(x, y, 50, 50, HAND_CLSS[0], depth)


def target():
    x, y = TARGET_POSITION
    return detection(x, y, 100, 100, TARGET_CLS, depth=-1)


def scene_without_obstacle(background_depth):
    return depth_map_filled_with(background_depth, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)


def scene_with_obstacle_from_row(first_row, background_depth, wall_depth):
    """A 30-row block, between hand and target, that starts at `first_row`.

    Its columns 150..229 stay clear of the hand and target boxes, which
    map_obstacles never marks as obstacles.
    """
    depth_map = scene_without_obstacle(background_depth)
    depth_map[first_row : first_row + 30, 150:230] = wall_depth
    return depth_map


def first_obstacle_row_for(roi_min_y):
    return ROI_TOP_ROW + roi_min_y + OBSTACLE_DILATION


# Most tests use metric depth (metres): the hand at 1 m, the background
# behind it at 2 m, the obstacle in front of it at 0.5 m. The tests marked
# with DEPTH_UNITS also run with disparity.
METRIC = True
HAND_DEPTH_M = 1.0
BACKGROUND_DEPTH_M = 2.0
WALL_DEPTH_M = 0.5


def metric_hand():
    return hand_with_depth(HAND_DEPTH_M)


def metric_scene_with_obstacle_from_row(first_row):
    return scene_with_obstacle_from_row(first_row, BACKGROUND_DEPTH_M, WALL_DEPTH_M)


def metric_scene_without_obstacle():
    return scene_without_obstacle(BACKGROUND_DEPTH_M)


# Far from the target, so navigate_hand guides around the obstacle.
DETOUR_ROI_MIN_Y = 150
DETOUR_FIRST_ROW = first_obstacle_row_for(DETOUR_ROI_MIN_Y)
# Right at the top of the region between hand and target: move back.
MOVE_BACK_FIRST_ROW = ROI_TOP_ROW


@pytest.fixture(autouse=True)
def no_opencv_windows(monkeypatch):
    """The obstacle functions open OpenCV debug windows; make those no-ops."""

    def do_nothing(*args, **kwargs):
        return None

    def no_key_pressed(*args, **kwargs):
        return -1

    monkeypatch.setattr(obstacle_avoidance.cv2, "imshow", do_nothing)
    monkeypatch.setattr(obstacle_avoidance.cv2, "setWindowProperty", do_nothing)
    monkeypatch.setattr(obstacle_avoidance.cv2, "waitKey", no_key_pressed)


@pytest.fixture
def controller():
    return BraceletController(vibration_intensities=dict(INTENSITIES))


@pytest.fixture
def belt():
    return FakeBelt()


def navigate(controller, belt, detections, depth_img, metric=False):
    return controller.navigate_hand(belt, detections, TARGET_CLS, HAND_CLSS, depth_img, metric=metric)


def vibration_intensities_sent(belt):
    """The (right, left, top, bottom) intensities of the only guidance frame."""
    right, left, top, bottom = belt.calls_to("send_vibration_command")
    return right["intensity"], left["intensity"], top["intensity"], bottom["intensity"]


def detour_point_for(hand, target_box, depth_map, metric):
    """The detour point C12 computes for this scene, as navigate_hand does."""
    obstacles_mask = obstacle_avoidance.map_obstacles(hand, target_box, depth_map, metric)
    detour_point, _ = obstacle_avoidance.find_obstacle_target_point(hand, target_box, obstacles_mask)
    return detour_point


# --------------------------------------------------------------- no obstacle


@DEPTH_UNITS
def test_no_obstacle_sends_the_same_commands_as_without_depth(
    metric, hand_depth, background_depth, wall_depth
):
    hand = hand_with_depth(hand_depth)
    belt_with_depth = FakeBelt()
    belt_without_depth = FakeBelt()
    depth_map = scene_without_obstacle(background_depth)

    navigate(BraceletController(dict(INTENSITIES)), belt_with_depth, [hand, target()], depth_map, metric)
    navigate(BraceletController(dict(INTENSITIES)), belt_without_depth, [hand, target()], None)

    assert belt_with_depth.calls == belt_without_depth.calls


@DEPTH_UNITS
def test_no_obstacle_guides_up_and_to_the_right(
    controller, belt, metric, hand_depth, background_depth, wall_depth
):
    depth_map = scene_without_obstacle(background_depth)

    navigate(controller, belt, [hand_with_depth(hand_depth), target()], depth_map, metric)

    right, left, top, bottom = vibration_intensities_sent(belt)
    assert right > 0
    assert left == 0
    assert top == INTENSITIES["top"]
    assert bottom == 0


@DEPTH_UNITS
def test_no_obstacle_returns_not_grasped_with_the_target(
    controller, belt, metric, hand_depth, background_depth, wall_depth
):
    hand = hand_with_depth(hand_depth)
    the_target = target()
    depth_map = scene_without_obstacle(background_depth)

    grasped, returned_target = navigate(controller, belt, [hand, the_target], depth_map, metric)

    assert grasped is False
    assert returned_target is the_target


def test_no_obstacle_clears_a_remembered_detour_point(controller, belt):
    hand = metric_hand()
    obstacle_scene = metric_scene_with_obstacle_from_row(DETOUR_FIRST_ROW)
    navigate(controller, belt, [hand, target()], obstacle_scene, METRIC)

    navigate(controller, belt, [hand, target()], metric_scene_without_obstacle(), METRIC)

    assert controller.obstacle_target is None


def test_after_the_obstacle_is_gone_navigation_without_depth_works(controller, belt):
    hand = metric_hand()
    obstacle_scene = metric_scene_with_obstacle_from_row(DETOUR_FIRST_ROW)
    navigate(controller, belt, [hand, target()], obstacle_scene, METRIC)
    navigate(controller, belt, [hand, target()], metric_scene_without_obstacle(), METRIC)
    belt.clear()

    navigate(controller, belt, [hand, target()], None)

    assert belt.method_names == ["send_vibration_command"] * 4


# -------------------------------------------------------------------- detour


@DEPTH_UNITS
def test_obstacle_far_from_target_remembers_roi_min_y(
    controller, belt, metric, hand_depth, background_depth, wall_depth
):
    obstacle_scene = scene_with_obstacle_from_row(DETOUR_FIRST_ROW, background_depth, wall_depth)

    navigate(controller, belt, [hand_with_depth(hand_depth), target()], obstacle_scene, metric)

    assert controller.roi_min_y == DETOUR_ROI_MIN_Y


@DEPTH_UNITS
def test_obstacle_far_from_target_remembers_the_detour_point(
    controller, belt, metric, hand_depth, background_depth, wall_depth
):
    hand = hand_with_depth(hand_depth)
    obstacle_scene = scene_with_obstacle_from_row(DETOUR_FIRST_ROW, background_depth, wall_depth)

    navigate(controller, belt, [hand, target()], obstacle_scene, metric)

    assert controller.obstacle_target == detour_point_for(hand, target(), obstacle_scene, metric)


@DEPTH_UNITS
def test_obstacle_far_from_target_guides_to_the_detour_point(
    controller, belt, metric, hand_depth, background_depth, wall_depth
):
    hand = hand_with_depth(hand_depth)
    obstacle_scene = scene_with_obstacle_from_row(DETOUR_FIRST_ROW, background_depth, wall_depth)
    detour_point = detour_point_for(hand, target(), obstacle_scene, metric)
    expected_right, expected_left, expected_top, expected_bottom, _ = BraceletController().get_intensity(
        hand, detour_point, INTENSITIES
    )

    navigate(controller, belt, [hand, target()], obstacle_scene, metric)

    assert vibration_intensities_sent(belt) == (expected_right, expected_left, expected_top, expected_bottom)


def test_obstacle_far_from_target_guides_up_and_to_the_left(controller, belt):
    obstacle_scene = metric_scene_with_obstacle_from_row(DETOUR_FIRST_ROW)

    navigate(controller, belt, [metric_hand(), target()], obstacle_scene, METRIC)

    right, left, top, bottom = vibration_intensities_sent(belt)
    # QUIRK (hans-study-project#43): the detour point is in ROI coordinates
    # (about x=58), but is used as an image point. It lands left of the hand
    # (x=100), so the belt guides up-left although the obstacle's left corner
    # (image x≈158) and the target are both to the right.
    assert right == 0
    assert left > 0
    assert top == INTENSITIES["top"]
    assert bottom == 0


def test_obstacle_far_from_target_returns_not_grasped_with_the_target(controller, belt):
    obstacle_scene = metric_scene_with_obstacle_from_row(DETOUR_FIRST_ROW)
    the_target = target()

    grasped, returned_target = navigate(controller, belt, [metric_hand(), the_target], obstacle_scene, METRIC)

    assert grasped is False
    assert returned_target is the_target


# ----------------------------------------------------------------- move back


@DEPTH_UNITS
def test_move_back_stops_then_pulses(controller, belt, metric, hand_depth, background_depth, wall_depth):
    obstacle_scene = scene_with_obstacle_from_row(MOVE_BACK_FIRST_ROW, background_depth, wall_depth)

    navigate(controller, belt, [hand_with_depth(hand_depth), target()], obstacle_scene, metric)

    assert belt.method_names == ["stop_vibration", "send_pulse_command"]


@DEPTH_UNITS
def test_move_back_pulse_command(controller, belt, metric, hand_depth, background_depth, wall_depth):
    obstacle_scene = scene_with_obstacle_from_row(MOVE_BACK_FIRST_ROW, background_depth, wall_depth)

    navigate(controller, belt, [hand_with_depth(hand_depth), target()], obstacle_scene, metric)

    (pulse,) = belt.calls_to("send_pulse_command")
    assert pulse == dict(
        channel_index=1,
        orientation_type=BeltOrientationType.BINARY_MASK,
        orientation=0b101000,
        intensity=30,
        on_duration_ms=150,
        pulse_period=300,
        pulse_iterations=5,
        series_period=5000,
        series_iterations=1,
        timer_option=BeltVibrationTimerOption.RESET_TIMER,
        exclusive_channel=False,
        clear_other_channels=False,
    )


@DEPTH_UNITS
def test_move_back_returns_not_grasped_without_a_target(
    controller, belt, metric, hand_depth, background_depth, wall_depth
):
    obstacle_scene = scene_with_obstacle_from_row(MOVE_BACK_FIRST_ROW, background_depth, wall_depth)
    hand = hand_with_depth(hand_depth)

    grasped, returned_target = navigate(controller, belt, [hand, target()], obstacle_scene, metric)

    assert grasped is False
    assert returned_target is None


def test_move_back_arms_the_search_pulse(controller, belt):
    obstacle_scene = metric_scene_with_obstacle_from_row(MOVE_BACK_FIRST_ROW)

    _, returned_target = navigate(controller, belt, [metric_hand(), target()], obstacle_scene, METRIC)

    assert returned_target is None  # only move back returns None here
    assert controller.searching is True


def test_move_back_still_remembers_hand_and_target(controller, belt):
    obstacle_scene = metric_scene_with_obstacle_from_row(MOVE_BACK_FIRST_ROW)
    hand = metric_hand()
    the_target = target()

    _, returned_target = navigate(controller, belt, [hand, the_target], obstacle_scene, METRIC)

    assert returned_target is None  # only move back returns None here
    assert controller.prev_hand is hand
    assert controller.prev_target is the_target


def test_move_back_without_belt_returns_not_grasped_without_a_target(controller):
    obstacle_scene = metric_scene_with_obstacle_from_row(MOVE_BACK_FIRST_ROW)

    grasped, returned_target = navigate(controller, None, [metric_hand(), target()], obstacle_scene, METRIC)

    assert grasped is False
    assert returned_target is None


def test_move_back_after_a_grasp_sends_nothing(controller, belt):
    obstacle_scene = metric_scene_with_obstacle_from_row(MOVE_BACK_FIRST_ROW)
    controller.vibrate = False  # what a grasp leaves behind

    _, returned_target = navigate(controller, belt, [metric_hand(), target()], obstacle_scene, METRIC)

    assert returned_target is None  # only move back returns None here
    assert belt.calls == []


@pytest.mark.parametrize(
    "roi_min_y, expected_first_command",
    [
        (0, "stop_vibration"),
        (MOVE_BACK_ROI_MIN_Y, "stop_vibration"),
        (MOVE_BACK_ROI_MIN_Y + 1, "send_vibration_command"),
        (DETOUR_ROI_MIN_Y, "send_vibration_command"),
    ],
    ids=["touching-the-target-row", "last-move-back-row", "first-detour-row", "far-from-target"],
)
def test_move_back_up_to_roi_min_y_5_then_detour(controller, belt, roi_min_y, expected_first_command):
    obstacle_scene = metric_scene_with_obstacle_from_row(first_obstacle_row_for(roi_min_y))

    navigate(controller, belt, [metric_hand(), target()], obstacle_scene, METRIC)

    assert controller.roi_min_y == roi_min_y
    assert belt.method_names[0] == expected_first_command


# ------------------------------------------------- detour point, then no depth


@pytest.mark.parametrize(
    "first_obstacle_row",
    [DETOUR_FIRST_ROW, MOVE_BACK_FIRST_ROW],
    ids=["after-detour", "after-move-back"],
)
def test_frame_without_depth_after_an_obstacle_raises(controller, belt, first_obstacle_row):
    hand = metric_hand()
    obstacle_scene = metric_scene_with_obstacle_from_row(first_obstacle_row)
    navigate(controller, belt, [hand, target()], obstacle_scene, METRIC)

    # QUIRK (hans-study-project#80): without depth, navigate_hand checks
    # `self.obstacle_target != target[:2]`. The detour point is a list and
    # target[:2] a numpy array, so `!=` gives an array of two booleans and
    # `if` on it raises instead of comparing the points.
    with pytest.raises(ValueError, match="truth value of an array"):
        navigate(controller, belt, [hand, target()], None)
