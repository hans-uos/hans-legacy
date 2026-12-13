"""C11 Overlap / grasp check: BraceletController.check_overlap in aibox/bracelet.py.

check_overlap(handBB, targetBB, frozen) returns (grasp, x, y, w, h, frozen) and writes
controller.is_touched and controller.is_inside.
"""

import pytest

from bracelet import BraceletController

# Boxes are [x_center, y_center, w, h, ...] in pixels.
# The target spans x 80..120 and y 80..120.
TARGET = [100, 100, 40, 40]

# The target as the detector sees it when the hand occludes it: x 90..110, y 90..110.
SHRUNK_TARGET = [100, 100, 20, 20]

HAND_WIDTH = 20
HAND_HEIGHT = 20

FAR_AWAY = 300


def hand_at(x, y, w=HAND_WIDTH, h=HAND_HEIGHT):
    return [x, y, w, h]


def returned_box(result):
    """The target box (x, y, w, h) that check_overlap returns, as a list."""
    grasp, x, y, w, h, frozen = result
    return [x, y, w, h]


def state_other_than_overlap_flags(controller):
    """A copy of the controller's fields without is_touched and is_inside."""
    state = dict(vars(controller))
    del state["is_touched"]
    del state["is_inside"]
    return state


@pytest.fixture
def controller():
    return BraceletController()


def test_no_overlap_returns_no_grasp_and_clears_flags(controller):
    grasp, x, y, w, h, frozen = controller.check_overlap(hand_at(200, 200), TARGET)

    assert grasp is False
    assert [x, y, w, h] == TARGET
    assert frozen is False
    assert controller.is_touched is False
    assert controller.is_inside is False


@pytest.mark.parametrize(
    "hand",
    [
        # hand x 65..85 crosses the target's left edge (80)
        pytest.param(hand_at(75, 100), id="left"),
        # hand x 115..135 crosses the target's right edge (120)
        pytest.param(hand_at(125, 100), id="right"),
        # hand y 65..85 crosses the target's top edge (80)
        pytest.param(hand_at(100, 75), id="top"),
        # hand y 115..135 crosses the target's bottom edge (120)
        pytest.param(hand_at(100, 125), id="bottom"),
    ],
)
def test_touching_a_side_sets_is_touched_without_grasp(controller, hand):
    grasp, x, y, w, h, frozen = controller.check_overlap(hand, TARGET)

    # The hand centre is outside the target, so no grasp even though the boxes overlap.
    assert grasp is False
    assert [x, y, w, h] == TARGET
    assert frozen is True
    assert controller.is_touched is True
    assert controller.is_inside is False


@pytest.mark.parametrize(
    "hand",
    [
        # hand right edge == target left edge (80)
        pytest.param(hand_at(70, 100), id="left"),
        # hand left edge == target right edge (120)
        pytest.param(hand_at(130, 100), id="right"),
        # hand bottom edge == target top edge (80)
        pytest.param(hand_at(100, 70), id="top"),
        # hand top edge == target bottom edge (120)
        pytest.param(hand_at(100, 130), id="bottom"),
    ],
)
def test_edges_that_just_meet_count_as_touching(controller, hand):
    grasp, x, y, w, h, frozen = controller.check_overlap(hand, TARGET)

    assert grasp is False
    assert frozen is True
    assert controller.is_touched is True


@pytest.mark.parametrize(
    "hand",
    [
        # hand right edge 79, one pixel left of the target
        pytest.param(hand_at(69, 100), id="left"),
        # hand left edge 121, one pixel right of the target
        pytest.param(hand_at(131, 100), id="right"),
        # hand bottom edge 79, one pixel above the target
        pytest.param(hand_at(100, 69), id="top"),
        # hand top edge 121, one pixel below the target
        pytest.param(hand_at(100, 131), id="bottom"),
    ],
)
def test_one_pixel_gap_is_not_touching(controller, hand):
    grasp, x, y, w, h, frozen = controller.check_overlap(hand, TARGET)

    assert grasp is False
    assert frozen is False
    assert controller.is_touched is False
    assert controller.is_inside is False


def test_corners_that_just_meet_count_as_touching(controller):
    # hand x 60..80, y 60..80: only the corner (80, 80) is shared.
    grasp, x, y, w, h, frozen = controller.check_overlap(hand_at(70, 70), TARGET)

    assert grasp is False
    assert frozen is True
    assert controller.is_touched is True


def test_hand_fully_inside_sets_is_inside_and_grasp(controller):
    grasp, x, y, w, h, frozen = controller.check_overlap(hand_at(100, 100), TARGET)

    assert grasp is True
    assert [x, y, w, h] == TARGET
    assert frozen is True
    assert controller.is_inside is True
    assert controller.is_touched is False


def test_hand_inside_touching_the_edge_from_within_is_inside_and_touched(controller):
    # hand x 80..100: the left edges coincide.
    grasp, x, y, w, h, frozen = controller.check_overlap(hand_at(90, 100), TARGET)

    assert grasp is True
    assert controller.is_inside is True
    assert controller.is_touched is True


def test_grasp_when_centre_inside_but_hand_crosses_edge(controller):
    # hand x 75..95 crosses the left edge; its centre (85) is inside the target.
    grasp, x, y, w, h, frozen = controller.check_overlap(hand_at(85, 100), TARGET)

    assert grasp is True
    assert frozen is True
    assert controller.is_touched is True
    assert controller.is_inside is False


@pytest.mark.parametrize(
    "hand",
    [
        # hand centre x == target left edge (80)
        pytest.param(hand_at(80, 100), id="left"),
        # hand centre x == target right edge (120)
        pytest.param(hand_at(120, 100), id="right"),
        # hand centre y == target top edge (80)
        pytest.param(hand_at(100, 80), id="top"),
        # hand centre y == target bottom edge (120)
        pytest.param(hand_at(100, 120), id="bottom"),
    ],
)
def test_grasp_when_centre_lies_exactly_on_target_edge(controller, hand):
    grasp, x, y, w, h, frozen = controller.check_overlap(hand, TARGET)

    assert grasp is True


@pytest.mark.parametrize(
    "hand",
    [
        # hand x 64..94 overlaps; its centre is one pixel left of the target
        pytest.param(hand_at(79, 100, w=30), id="left"),
        # hand y 106..136 overlaps; its centre is one pixel below the target
        pytest.param(hand_at(100, 121, h=30), id="bottom"),
        # hand x/y 63..93 overlaps the top-left corner; its centre is outside
        pytest.param(hand_at(78, 78, w=30, h=30), id="top_left_corner"),
    ],
)
def test_no_grasp_when_boxes_overlap_but_centre_is_outside(controller, hand):
    grasp, x, y, w, h, frozen = controller.check_overlap(hand, TARGET)

    assert grasp is False
    assert frozen is True
    assert controller.is_touched is True


def test_hand_enclosing_target_is_touched_not_inside_and_grasps(controller):
    # hand x/y 50..150 covers the whole target.
    hand_enclosing_target = hand_at(100, 100, w=100, h=100)

    grasp, x, y, w, h, frozen = controller.check_overlap(hand_enclosing_target, TARGET)

    assert grasp is True
    assert frozen is True
    assert controller.is_touched is True
    assert controller.is_inside is False


def test_extra_box_fields_are_ignored(controller):
    hand_track_id, hand_class_id, hand_confidence, hand_depth = 7, 1, 0.9, 0.5
    target_track_id, target_class_id, target_confidence, target_depth = 3, 39, 0.8, 1.2
    hand = hand_at(100, 100) + [hand_track_id, hand_class_id, hand_confidence, hand_depth]
    target = TARGET + [target_track_id, target_class_id, target_confidence, target_depth]

    grasp, x, y, w, h, frozen = controller.check_overlap(hand, target)

    assert grasp is True
    assert [x, y, w, h] == TARGET
    assert frozen is True


def test_half_widths_use_floor_division(controller):
    # 41 // 2 == 20, so this box also spans 80..120, like the 40 wide TARGET.
    target_41_wide = [100, 100, 41, 41]
    # 19 // 2 == 9, so this hand spans 61..79 and stops one pixel short of 80.
    hand_19_wide = hand_at(70, 100, w=19)

    controller.check_overlap(hand_19_wide, target_41_wide)

    assert controller.is_touched is False


def test_frozen_box_fed_back_keeps_first_touch_size(controller):
    """The caller keeps the first-touch box, so a shrunk detection does not cost the grasp.

    The freezing itself happens in navigate_hand (bracelet.py:417-425): it stores the box
    returned at the first touch and passes it back as targetBB while frozen. check_overlap
    only judges the box it is given.
    """
    # hand x 75..95, centre 85: inside the first-touch box (80..120),
    # outside SHRUNK_TARGET (90..110).
    hand = hand_at(85, 100)
    first_touch = controller.check_overlap(hand, TARGET)
    first_touch_box = returned_box(first_touch)

    # While frozen, the caller passes first_touch_box instead of SHRUNK_TARGET.
    grasp, x, y, w, h, frozen = controller.check_overlap(hand, first_touch_box, frozen=True)

    assert grasp is True
    assert [x, y, w, h] == first_touch_box
    assert first_touch_box == TARGET
    assert frozen is True


def test_frozen_flag_does_not_keep_size_by_itself(controller):
    # hand x 75..95, centre 85: inside TARGET (80..120), outside SHRUNK_TARGET (90..110).
    # No state carries over between calls, so a first touch beforehand would change nothing.
    hand = hand_at(85, 100)

    grasp, x, y, w, h, frozen = controller.check_overlap(hand, SHRUNK_TARGET, frozen=True)

    assert [x, y, w, h] == SHRUNK_TARGET  # QUIRK: frozen=True is never read (#32)
    assert grasp is False  # QUIRK: judged against the shrunk box despite frozen=True (#32)
    assert frozen is True


@pytest.mark.parametrize(
    "first_hand, touched_at_first, inside_at_first",
    [
        # hand x/y 90..110, fully inside the target
        pytest.param(hand_at(100, 100), False, True, id="inside"),
        # hand x 65..85, across the target's left edge
        pytest.param(hand_at(75, 100), True, False, id="touching_left"),
    ],
)
def test_moving_away_after_touch_clears_state(
    controller, first_hand, touched_at_first, inside_at_first
):
    first_touch = controller.check_overlap(first_hand, TARGET)
    first_touch_box = returned_box(first_touch)
    assert controller.is_touched is touched_at_first
    assert controller.is_inside is inside_at_first

    far_hand = hand_at(FAR_AWAY, FAR_AWAY)
    grasp, x, y, w, h, frozen = controller.check_overlap(far_hand, first_touch_box, frozen=True)

    assert grasp is False
    assert frozen is False
    assert controller.is_touched is False
    assert controller.is_inside is False


def test_only_is_touched_and_is_inside_are_written(controller):
    state_before = state_other_than_overlap_flags(controller)

    controller.check_overlap(hand_at(100, 100), TARGET, frozen=True)

    state_after = state_other_than_overlap_flags(controller)
    assert state_after == state_before


def test_input_boxes_are_not_modified(controller):
    hand = hand_at(85, 100)
    target = list(TARGET)

    controller.check_overlap(hand, target)

    assert hand == [85, 100, HAND_WIDTH, HAND_HEIGHT]
    assert target == TARGET
