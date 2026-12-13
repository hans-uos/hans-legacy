"""Characterization tests for C10 guidance geometry.

`BraceletController.get_intensity` turns the hand -> target direction into
four motor intensities; `get_bb_bounds` turns a centre xywh box into edges.
Image coordinates: y grows downwards, so "target above hand" = smaller y.
Angles: 0° = target to the right, 90° = target above, counter-clockwise.
"""

import math

import numpy as np
import pytest

from bracelet import BraceletController

MAX_50_ON_EVERY_MOTOR = {"bottom": 50, "top": 50, "left": 50, "right": 50}
MAX_100_ON_EVERY_MOTOR = {"bottom": 100, "top": 100, "left": 100, "right": 100}
DIFFERENT_MAX_PER_MOTOR = {"bottom": 20, "top": 40, "left": 60, "right": 80}

HAND = [500, 500]
DISTANCE_TO_TARGET = 1000


@pytest.fixture
def controller():
    return BraceletController()


def target_at(angle_deg):
    """Target centre at `angle_deg` from HAND, rounded to whole pixels.

    Rounding keeps the octant boundaries exact (45° lands on 707, 707).
    """
    angle_rad = math.radians(angle_deg)
    x = HAND[0] + round(DISTANCE_TO_TARGET * math.cos(angle_rad))
    y = HAND[1] - round(DISTANCE_TO_TARGET * math.sin(angle_rad))
    return [x, y]


def motors(right=0, left=0, top=0, bottom=0):
    return {"right": right, "left": left, "top": top, "bottom": bottom}


def motor_intensities(result):
    """The four motor values of a get_intensity result, by name (depth left out)."""
    right, left, top, bottom, _depth = result
    return motors(right=right, left=left, top=top, bottom=bottom)


def edges(right, left, top, bottom):
    return {"right": right, "left": left, "top": top, "bottom": bottom}


def bb_edges(result):
    right, left, top, bottom = result
    return edges(right=right, left=left, top=top, bottom=bottom)


# --- Direction -------------------------------------------------------------

@pytest.mark.parametrize(
    "hand, target, expected",
    [
        ([100, 300], [500, 300], motors(right=50)),   # hand left of target -> move right
        ([500, 300], [100, 300], motors(left=50)),    # hand right of target -> move left
        ([300, 500], [300, 100], motors(top=50)),     # hand below target -> move up
        ([300, 100], [300, 500], motors(bottom=50)),  # hand above target -> move down
    ],
)
def test_direction_gives_only_that_motor_the_max(controller, hand, target, expected):
    result = controller.get_intensity(hand, target, MAX_50_ON_EVERY_MOTOR)

    assert motor_intensities(result) == expected


# --- Octant boundaries -----------------------------------------------------

@pytest.mark.parametrize(
    "angle, expected",
    [
        (0, motors(right=100)),
        (45, motors(right=100, top=100)),
        (90, motors(top=100)),
        (135, motors(top=100, left=100)),
        (180, motors(left=100)),
        (225, motors(left=100, bottom=100)),
        (270, motors(bottom=100)),
        (315, motors(bottom=100, right=100)),
    ],
)
def test_on_an_octant_boundary_both_adjacent_motors_get_their_max(controller, angle, expected):
    result = controller.get_intensity(HAND, target_at(angle), MAX_100_ON_EVERY_MOTOR)

    assert motor_intensities(result) == expected


# --- Inside each octant ----------------------------------------------------

@pytest.mark.parametrize(
    "angle, expected",
    [
        # Neighbour ramps up away from the dominant direction: 20/45 * 100 = 44.4
        (20, motors(right=100, top=44)),
        (110, motors(top=100, left=44)),
        (200, motors(left=100, bottom=44)),
        (290, motors(bottom=100, right=44)),
        # Neighbour ramps down towards the next direction: (90-65)/45 * 100 = 55.6
        (65, motors(top=100, right=55)),
        (155, motors(left=100, top=55)),
        (245, motors(bottom=100, left=55)),
        (335, motors(right=100, bottom=55)),
    ],
)
def test_inside_an_octant_dominant_motor_gets_max_and_neighbour_is_linear(controller, angle, expected):
    result = controller.get_intensity(HAND, target_at(angle), MAX_100_ON_EVERY_MOTOR)

    assert motor_intensities(result) == expected


def test_neighbour_value_is_truncated_not_rounded(controller):
    # 35° -> top = 35/45 * 50 = 38.9, int() makes it 38 (rounding would give 39)
    result = controller.get_intensity(HAND, target_at(35), MAX_50_ON_EVERY_MOTOR)

    assert motor_intensities(result) == motors(right=50, top=38)


# --- Custom calibration ----------------------------------------------------

@pytest.mark.parametrize(
    "angle, expected",
    [
        (0, motors(right=80)),
        (90, motors(top=40)),
        (180, motors(left=60)),
        (270, motors(bottom=20)),
        (45, motors(right=80, top=40)),
        (225, motors(left=60, bottom=20)),
    ],
)
def test_custom_vibration_intensities_set_the_max_per_motor(controller, angle, expected):
    result = controller.get_intensity(HAND, target_at(angle), DIFFERENT_MAX_PER_MOTOR)

    assert motor_intensities(result) == expected


def test_custom_max_scales_the_neighbour(controller):
    # 20° -> top = 20/45 * 40 = 17.8 -> 17
    result = controller.get_intensity(HAND, target_at(20), DIFFERENT_MAX_PER_MOTOR)

    assert motor_intensities(result) == motors(right=80, top=17)


def test_intensities_stored_on_the_controller_are_not_used(controller):
    controller.vibration_intensities = {"bottom": 1, "top": 1, "left": 1, "right": 1}

    result = controller.get_intensity(HAND, target_at(0), MAX_50_ON_EVERY_MOTOR)

    assert motor_intensities(result) == motors(right=50)


# --- Only bb[:2] matters ---------------------------------------------------

# Hand at (100, 400), target at (400, 150): angle = atan2(250, 300) = 39.8°
# -> right = 50, top = 39.8/45 * 50 = 44.2 -> 44
@pytest.mark.parametrize(
    "hand, target",
    [
        # only the centres
        ([100, 400], [400, 150]),
        # centre + width, height
        ([100, 400, 10, 20], [400, 150, 300, 400]),
        # full bb: x, y, w, h, track id, class, confidence 0.9 / 0.5, depth 1500 / 200
        ([100, 400, 10, 20, 7, 0, 0.9, 1500.0], [400, 150, 300, 400, 3, 39, 0.5, 200.0]),
        # odd sizes and an unknown (nan) hand depth
        ([100, 400, 999, 1, 0, 0, 0.0, float("nan")], [400, 150, 1, 999, 0, 0, 0.0, -5.0]),
    ],
)
def test_only_the_box_centres_are_used(controller, hand, target):
    result = controller.get_intensity(hand, target, MAX_50_ON_EVERY_MOTOR)

    assert motor_intensities(result) == motors(right=50, top=44)


def test_depth_img_does_not_change_the_result(controller):
    hand = [100, 400, 50, 50]
    target = [400, 150, 50, 50]
    depth_img = np.full((480, 640), 7.0)

    with_depth = controller.get_intensity(hand, target, MAX_50_ON_EVERY_MOTOR, depth_img=depth_img)
    without_depth = controller.get_intensity(hand, target, MAX_50_ON_EVERY_MOTOR)

    assert with_depth == without_depth  # QUIRK: depth_img is unused, see hans-study-project#29


# --- Degenerate input ------------------------------------------------------

def test_hand_on_target_drives_right_motor_at_max(controller):
    # atan2(0, 0) = 0°, so "on the target" is treated as "target to the right".
    result = controller.get_intensity(HAND, HAND, MAX_50_ON_EVERY_MOTOR)

    assert motor_intensities(result) == motors(right=50)  # QUIRK: no movement needed, yet right motor at max (hans-study-project#31)


# --- Return value ----------------------------------------------------------

def test_returns_a_tuple_of_five_ints(controller):
    result = controller.get_intensity(HAND, target_at(20), DIFFERENT_MAX_PER_MOTOR)

    assert isinstance(result, tuple)
    assert len(result) == 5
    right, left, top, bottom, depth = result
    assert type(right) is int
    assert type(left) is int
    assert type(top) is int
    assert type(bottom) is int
    assert type(depth) is int


@pytest.mark.parametrize(
    "intensities",
    [
        MAX_50_ON_EVERY_MOTOR,
        MAX_100_ON_EVERY_MOTOR,
        DIFFERENT_MAX_PER_MOTOR,
        {"bottom": 5, "top": 5, "left": 5, "right": 5},
    ],
)
def test_depth_intensity_is_always_50(controller, intensities):
    # bb fields: x, y, w, h, track id, class, confidence, depth (field 7)
    hand_close = [0, 0, 10, 10, 1, 0, 0.9, 100.0]
    target_far = [5, 5, 10, 10, 2, 39, 0.9, 900.0]
    depth_img = np.full((480, 640), 500.0)

    right, left, top, bottom, depth = controller.get_intensity(hand_close, target_far, intensities, depth_img=depth_img)

    assert depth == 50  # QUIRK: hard-coded; the depth code after the first `return` is dead (hans-study-project#29)


# --- get_bb_bounds ---------------------------------------------------------

@pytest.mark.parametrize(
    "bb, expected",
    [
        # bb = x_centre, y_centre, width, height, ...
        ([100, 200, 40, 60], edges(right=120, left=80, top=170, bottom=230)),
        # odd sizes: w // 2 floors, so 41 behaves like 40
        ([100, 200, 41, 61], edges(right=120, left=80, top=170, bottom=230)),
        ([0, 0, 0, 0], edges(right=0, left=0, top=0, bottom=0)),
        # fields after h are ignored
        ([100, 200, 40, 60, 7, 0, 0.9, 1500.0], edges(right=120, left=80, top=170, bottom=230)),
        # floats: 5.0 // 2 = 2.0
        ([10.5, 20.5, 5.0, 3.0], edges(right=12.5, left=8.5, top=19.5, bottom=21.5)),
    ],
)
def test_bb_bounds_are_centre_plus_or_minus_half_size(controller, bb, expected):
    result = controller.get_bb_bounds(bb)

    assert bb_edges(result) == expected
