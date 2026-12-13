"""C11 Overlap / grasp check: BraceletController.check_overlap in aibox/bracelet.py."""

import pytest

from bracelet import BraceletController

# Boxes are [x_center, y_center, w, h, ...] in pixels.
# Target spans x 80..120, y 80..120.
TARGET = [100, 100, 40, 40]
HAND_W = HAND_H = 20


def hand_at(x, y, w=HAND_W, h=HAND_H):
    return [x, y, w, h]


@pytest.fixture
def bc():
    return BraceletController()


def test_no_overlap_returns_no_grasp_and_clears_flags(bc):
    result = bc.check_overlap(hand_at(200, 200), TARGET)

    assert result == (False, 100, 100, 40, 40, False)
    assert bc.is_touched is False
    assert bc.is_inside is False


@pytest.mark.parametrize(
    "side, hand",
    [
        ("left", hand_at(75, 100)),    # hand x 65..85 crosses target left edge 80
        ("right", hand_at(125, 100)),  # hand x 115..135 crosses target right edge 120
        ("top", hand_at(100, 75)),     # hand y 65..85 crosses target top edge 80
        ("bottom", hand_at(100, 125)), # hand y 115..135 crosses target bottom edge 120
    ],
)
def test_touching_a_side_sets_is_touched_without_grasp(bc, side, hand):
    grasp, x, y, w, h, frozen = bc.check_overlap(hand, TARGET)

    # Hand centre is outside the target, so no grasp even though the boxes overlap.
    assert grasp is False
    assert (x, y, w, h) == (100, 100, 40, 40)
    assert frozen is True
    assert bc.is_touched is True
    assert bc.is_inside is False


@pytest.mark.parametrize(
    "hand",
    [
        hand_at(70, 100),   # hand right == target left (80)
        hand_at(130, 100),  # hand left == target right (120)
        hand_at(100, 70),   # hand bottom == target top (80)
        hand_at(100, 130),  # hand top == target bottom (120)
    ],
)
def test_edges_that_just_meet_count_as_touching(bc, hand):
    grasp, *_, frozen = bc.check_overlap(hand, TARGET)

    assert bc.is_touched is True
    assert frozen is True
    assert grasp is False


@pytest.mark.parametrize(
    "hand",
    [
        hand_at(69, 100),   # 1 px left of target
        hand_at(131, 100),  # 1 px right
        hand_at(100, 69),   # 1 px above
        hand_at(100, 131),  # 1 px below
    ],
)
def test_one_pixel_gap_is_not_touching(bc, hand):
    grasp, *_, frozen = bc.check_overlap(hand, TARGET)

    assert (grasp, frozen, bc.is_touched, bc.is_inside) == (False, False, False, False)


def test_corners_that_just_meet_count_as_touching(bc):
    # hand x 60..80, y 60..80: only the corner (80, 80) is shared.
    grasp, *_, frozen = bc.check_overlap(hand_at(70, 70), TARGET)

    assert bc.is_touched is True
    assert frozen is True
    assert grasp is False


def test_hand_fully_inside_sets_is_inside_and_grasp(bc):
    grasp, x, y, w, h, frozen = bc.check_overlap(hand_at(100, 100), TARGET)

    assert grasp is True
    assert (x, y, w, h) == (100, 100, 40, 40)
    assert frozen is True
    assert bc.is_inside is True
    assert bc.is_touched is False


def test_hand_inside_touching_the_edge_from_within_is_inside_and_touched(bc):
    # hand x 80..100: left edges coincide.
    grasp, *_ = bc.check_overlap(hand_at(90, 100), TARGET)

    assert grasp is True
    assert bc.is_inside is True
    assert bc.is_touched is True


def test_grasp_when_centre_inside_but_hand_crosses_edge(bc):
    # hand x 75..95: crosses left edge, centre 85 is inside the target.
    grasp, *_, frozen = bc.check_overlap(hand_at(85, 100), TARGET)

    assert grasp is True
    assert frozen is True
    assert bc.is_touched is True
    assert bc.is_inside is False


@pytest.mark.parametrize("hand", [hand_at(80, 100), hand_at(120, 100), hand_at(100, 80), hand_at(100, 120)])
def test_grasp_when_centre_lies_exactly_on_target_edge(bc, hand):
    grasp, *_ = bc.check_overlap(hand, TARGET)

    assert grasp is True


@pytest.mark.parametrize(
    "hand",
    [
        hand_at(79, 100, w=30),  # hand x 64..94 overlaps, centre 1 px left of target
        hand_at(100, 121, h=30), # hand y 106..136 overlaps, centre 1 px below target
        hand_at(78, 78, 30, 30), # overlaps the top-left corner, centre outside
    ],
)
def test_no_grasp_when_boxes_overlap_but_centre_is_outside(bc, hand):
    grasp, *_, frozen = bc.check_overlap(hand, TARGET)

    assert grasp is False
    assert frozen is True
    assert bc.is_touched is True


def test_hand_enclosing_target_is_touched_not_inside_and_grasps(bc):
    # hand x/y 50..150 covers the whole target.
    grasp, *_, frozen = bc.check_overlap(hand_at(100, 100, 100, 100), TARGET)

    assert grasp is True
    assert frozen is True
    assert bc.is_touched is True
    assert bc.is_inside is False


def test_extra_box_fields_are_ignored(bc):
    hand = hand_at(100, 100) + [0.9, 1, 7, 0.5]
    target = TARGET + [0.8, 39, 3, 1.2]

    assert bc.check_overlap(hand, target) == (True, 100, 100, 40, 40, True)


def test_half_widths_use_floor_division(bc):
    # Odd sizes: target 41 wide -> half 20, so bounds are 80..120 like a 40 wide box.
    # A hand with right edge 79 (x 70, w 19 -> half 9) does not touch.
    bc.check_overlap(hand_at(70, 100, w=19), [100, 100, 41, 41])

    assert bc.is_touched is False


def test_frozen_box_fed_back_keeps_first_touch_size(bc):
    # The caller (navigate_hand) stores the box returned at the first touch and
    # passes it back as targetBB while frozen, so its size stays fixed.
    _, *frozen_box, frozen = bc.check_overlap(hand_at(85, 100), TARGET)
    assert (frozen_box, frozen) == ([100, 100, 40, 40], True)

    grasp, *box, frozen = bc.check_overlap(hand_at(95, 100), frozen_box, frozen)

    assert grasp is True
    assert box == [100, 100, 40, 40]
    assert frozen is True


def test_frozen_flag_does_not_keep_size_by_itself(bc):
    bc.check_overlap(hand_at(85, 100), TARGET)

    # Occlusion shrinks the detected target to 20x20 while frozen=True.
    # Hand x 75..95, centre 85: inside the first-touch box (80..120), outside the shrunk one (90..110).
    grasp, *box, frozen = bc.check_overlap(hand_at(85, 100), [100, 100, 20, 20], frozen=True)

    # QUIRK (hans-uos/hans-study-project#32): the `frozen` argument is never read; the box given is returned as is
    # and grasp is judged against it, so freezing only works because navigate_hand
    # feeds back the stored box.
    assert box == [100, 100, 20, 20]
    assert grasp is False
    assert frozen is True


@pytest.mark.parametrize("frozen_in", [True, False])
def test_frozen_argument_does_not_change_result(bc, frozen_in):
    # QUIRK: the `frozen` argument is never read; output only depends on the boxes (hans-uos/hans-study-project#32).
    assert bc.check_overlap(hand_at(200, 200), TARGET, frozen=frozen_in) == (False, 100, 100, 40, 40, False)
    assert bc.check_overlap(hand_at(100, 100), TARGET, frozen=frozen_in) == (True, 100, 100, 40, 40, True)


@pytest.mark.parametrize("first_hand", [hand_at(100, 100), hand_at(75, 100)])
def test_moving_away_after_touch_clears_state(bc, first_hand):
    _, *box, frozen = bc.check_overlap(first_hand, TARGET)
    assert frozen is True
    assert bc.is_touched or bc.is_inside

    grasp, *box, frozen = bc.check_overlap(hand_at(300, 300), box, frozen)

    assert grasp is False
    assert frozen is False
    assert bc.is_touched is False
    assert bc.is_inside is False


def test_only_is_touched_and_is_inside_are_written(bc):
    before = {k: v for k, v in vars(bc).items() if k not in ("is_touched", "is_inside")}

    bc.check_overlap(hand_at(100, 100), TARGET, frozen=True)

    after = {k: v for k, v in vars(bc).items() if k not in ("is_touched", "is_inside")}
    assert after == before
    assert bc.frozen is False  # the instance flag is the caller's job


def test_input_boxes_are_not_modified(bc):
    hand, target = hand_at(85, 100), list(TARGET)

    bc.check_overlap(hand, target)

    assert hand == [85, 100, 20, 20]
    assert target == TARGET
