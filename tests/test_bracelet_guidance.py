"""Characterization tests for C10 guidance geometry.

`BraceletController.get_intensity` turns the hand -> target direction into
four motor intensities; `get_bb_bounds` turns a centre xywh box into edges.
Image coordinates: y grows downwards, so "target above hand" = smaller y.
"""

import math

import pytest

from bracelet import BraceletController

EQUAL = {"bottom": 50, "top": 50, "left": 50, "right": 50}
HUNDRED = {"bottom": 100, "top": 100, "left": 100, "right": 100}
RADIUS = 1000
HAND = [500.0, 500.0]


@pytest.fixture
def controller():
    return BraceletController()


def target_at(angle_deg, hand=HAND):
    """Target box centre at `angle_deg` from the hand (0 = right, 90 = up)."""
    rad = math.radians(angle_deg)
    return [hand[0] + RADIUS * math.cos(rad), hand[1] - RADIUS * math.sin(rad)]


def as_dict(result):
    right, left, top, bottom, depth = result
    return {"right": right, "left": left, "top": top, "bottom": bottom, "depth": depth}


# --- Direction -------------------------------------------------------------

@pytest.mark.parametrize(
    "hand, target, motor",
    [
        ([100, 300], [500, 300], "right"),   # hand left of target -> move right
        ([500, 300], [100, 300], "left"),    # hand right of target -> move left
        ([300, 500], [300, 100], "top"),     # hand below target -> move up
        ([300, 100], [300, 500], "bottom"),  # hand above target -> move down
    ],
)
def test_direction_gives_only_that_motor_the_max(controller, hand, target, motor):
    result = as_dict(controller.get_intensity(hand, target, EQUAL))

    expected = {"right": 0, "left": 0, "top": 0, "bottom": 0, "depth": 50}
    expected[motor] = 50
    assert result == expected


# --- Octant boundaries -----------------------------------------------------

@pytest.mark.parametrize(
    "dx, dy, expected",
    [
        # dx, dy = target - hand in image coordinates; expected (right, left, top, bottom)
        (1, 0, (100, 0, 0, 0)),       # 0°
        (1, -1, (100, 0, 100, 0)),    # 45°
        (0, -1, (0, 0, 100, 0)),      # 90°
        (-1, -1, (0, 100, 100, 0)),   # 135°
        (-1, 0, (0, 100, 0, 0)),      # 180°
        (-1, 1, (0, 100, 0, 100)),    # 225°
        (0, 1, (0, 0, 0, 100)),       # 270°
        (1, 1, (100, 0, 0, 100)),     # 315°
    ],
)
def test_octant_boundaries(controller, dx, dy, expected):
    hand = [300, 300]
    target = [300 + 200 * dx, 300 + 200 * dy]

    assert controller.get_intensity(hand, target, HUNDRED)[:4] == expected


# --- Inside each octant ----------------------------------------------------

@pytest.mark.parametrize(
    "angle, dominant, neighbour, neighbour_value",
    [
        # Neighbour ramps up from the octant's dominant direction ...
        (20, "right", "top", 44),        # 20/45*100 = 44.4
        (110, "top", "left", 44),
        (200, "left", "bottom", 44),
        (290, "bottom", "right", 44),
        # ... or ramps down towards the next one.
        (65, "top", "right", 55),        # (90-65)/45*100 = 55.6
        (155, "left", "top", 55),
        (245, "bottom", "left", 55),
        (335, "right", "bottom", 55),
    ],
)
def test_inside_octant_dominant_max_neighbour_linear(controller, angle, dominant, neighbour, neighbour_value):
    result = as_dict(controller.get_intensity(HAND, target_at(angle), HUNDRED))

    assert result[dominant] == 100
    assert result[neighbour] == neighbour_value
    others = {"right", "left", "top", "bottom"} - {dominant, neighbour}
    assert all(result[m] == 0 for m in others)


@pytest.mark.parametrize("angle", [5, 10, 15, 25, 30, 35, 40])
def test_neighbour_is_linear_in_angle_within_octant(controller, angle):
    # Octant 0°-45°: top = angle / 45 * max, truncated by int().
    result = as_dict(controller.get_intensity(HAND, target_at(angle), {**HUNDRED, "top": 90}))

    assert result["right"] == 100
    assert result["top"] == pytest.approx(angle / 45 * 90, abs=1)


def test_neighbour_value_is_truncated_not_rounded(controller):
    # atan2(1, 2) = 26.565°, top = 26.565 / 45 * 50 = 29.5 -> 29
    assert controller.get_intensity([0, 0], [2, -1], EQUAL) == (50, 0, 29, 0, 50)


# --- Custom calibration ----------------------------------------------------

CUSTOM = {"bottom": 20, "top": 40, "left": 60, "right": 80}


@pytest.mark.parametrize(
    "dx, dy, expected",
    [
        (1, 0, (80, 0, 0, 0)),
        (0, -1, (0, 0, 40, 0)),
        (-1, 0, (0, 60, 0, 0)),
        (0, 1, (0, 0, 0, 20)),
        (1, -1, (80, 0, 40, 0)),
        (-1, 1, (0, 60, 0, 20)),
    ],
)
def test_custom_vibration_intensities_set_max_per_motor(controller, dx, dy, expected):
    hand = [300, 300]
    target = [300 + 100 * dx, 300 + 100 * dy]

    assert controller.get_intensity(hand, target, CUSTOM)[:4] == expected


def test_custom_max_scales_neighbour(controller):
    # 20°: top = 20/45 * 40 = 17.8 -> 17
    result = as_dict(controller.get_intensity(HAND, target_at(20), CUSTOM))

    assert (result["right"], result["top"]) == (80, 17)


def test_instance_intensities_are_not_used(controller):
    controller.vibration_intensities = {"bottom": 1, "top": 1, "left": 1, "right": 1}

    assert controller.get_intensity([0, 0], [1, 0], EQUAL)[0] == 50


# --- Only bb[:2] matters ---------------------------------------------------

@pytest.mark.parametrize(
    "hand_tail, target_tail",
    [
        ([], []),
        ([10, 20], [300, 400]),
        ([10, 20, 7, 0, 0.9, 1500.0], [300, 400, 3, 39, 0.5, 200.0]),
        ([999, 1, 0, 0, 0.0, float("nan")], [1, 999, 0, 0, 0.0, -5.0]),
    ],
)
def test_only_centre_is_used(controller, hand_tail, target_tail):
    hand = [100, 400] + hand_tail
    target = [400, 150] + target_tail

    assert controller.get_intensity(hand, target, EQUAL) == controller.get_intensity([100, 400], [400, 150], EQUAL)


def test_depth_img_is_ignored(controller):
    import numpy as np

    depth = np.full((480, 640), 7.0)

    assert controller.get_intensity([100, 400, 50, 50], [400, 150, 50, 50], EQUAL, depth_img=depth) == \
        controller.get_intensity([100, 400, 50, 50], [400, 150, 50, 50], EQUAL)


# --- Degenerate input ------------------------------------------------------

def test_hand_on_target(controller):
    # atan2(0, 0) = 0 -> treated as "target to the right".
    # QUIRK: hand exactly on the target still drives the right motor at full intensity
    assert controller.get_intensity([300, 300], [300, 300], EQUAL) == (50, 0, 0, 0, 50)


# --- Return value ----------------------------------------------------------

@pytest.mark.parametrize("angle", [0, 20, 45, 65, 135, 200, 245, 315, 335])
def test_returns_five_ints(controller, angle):
    result = controller.get_intensity(HAND, target_at(angle), CUSTOM)

    assert isinstance(result, tuple)
    assert len(result) == 5
    assert all(type(v) is int for v in result)


@pytest.mark.parametrize("intensities", [EQUAL, HUNDRED, CUSTOM, {"bottom": 5, "top": 5, "left": 5, "right": 5}])
def test_fifth_value_is_always_50(controller, intensities):
    # QUIRK: depth intensity is hard-coded 50; the depth code after the first `return` is dead
    assert controller.get_intensity([0, 0, 10, 10, 0, 0, 1, 100.0], [5, 5, 10, 10, 0, 0, 1, 900.0], intensities)[4] == 50


# --- get_bb_bounds ---------------------------------------------------------

@pytest.mark.parametrize(
    "bb, expected",
    [
        # (x, y, w, h) -> (right, left, top, bottom)
        ([100, 200, 40, 60], (120, 80, 170, 230)),
        ([100, 200, 41, 61], (120, 80, 170, 230)),        # odd sizes: w // 2 floors
        ([0, 0, 0, 0], (0, 0, 0, 0)),
        ([100, 200, 40, 60, 7, 0, 0.9, 1500.0], (120, 80, 170, 230)),  # extra fields ignored
        ([10.5, 20.5, 5.0, 3.0], (12.5, 8.5, 19.5, 21.5)),  # floats: 5.0 // 2 = 2.0
    ],
)
def test_get_bb_bounds(controller, bb, expected):
    assert controller.get_bb_bounds(bb) == expected
