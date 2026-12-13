"""C9 target / hand selection: BraceletController.choose_detection.

How a box is scored (see choose_detection):
    score = track_bonus * confidence_score * distance_factor
    track_bonus      = 1000 if the box's track ID equals the previous box's, else 1
                       (with no previous box, the previous track ID counts as -1)
    confidence_score = 2**conf - 1
    distance_factor  = 1 without a previous box; otherwise 100 (the code's
                       distance_weight) when the box is less than 100 px from
                       the previous box, else 1 / distance
A box centred beyond the image (x > w or y > h) scores 0.
"""

import numpy as np
import pytest

from bracelet import BraceletController

HAND_CLASS = 80
TARGET_CLASS = 39
UNTRACKED = -1


def make_box(x=100, y=100, track_id=UNTRACKED, conf=0.5, cls=TARGET_CLASS, width=10, height=10):
    """An 8-field box [xc, yc, w, h, track_id, cls, conf, depth] as np.ndarray."""
    depth = -1.0
    return np.array([x, y, width, height, track_id, cls, conf, depth], dtype=float)


@pytest.fixture
def controller():
    return BraceletController()


# --- empty / single -------------------------------------------------------


@pytest.mark.parametrize("hand", [True, False])
def test_empty_list_returns_none(controller, hand):
    chosen = controller.choose_detection([], hand=hand)

    assert chosen is None


@pytest.mark.parametrize("hand", [True, False])
def test_single_candidate_is_chosen(controller, hand):
    only_box = make_box()

    chosen = controller.choose_detection([only_box], hand=hand)

    assert chosen is only_box


# --- confidence -----------------------------------------------------------


@pytest.mark.parametrize("high_conf_first", [True, False])
def test_higher_conf_wins_without_previous_box(controller, high_conf_first):
    low_conf_box = make_box(conf=0.3)
    high_conf_box = make_box(conf=0.9)
    if high_conf_first:
        boxes = [high_conf_box, low_conf_box]
    else:
        boxes = [low_conf_box, high_conf_box]

    chosen = controller.choose_detection(boxes)

    assert chosen is high_conf_box


def test_conf_zero_scores_zero_so_the_first_box_wins_the_tie(controller):
    # 2**0 - 1 == 0, so both boxes score 0 and argmax picks the first.
    first_box = make_box(x=10, conf=0.0)
    second_box = make_box(x=20, conf=0.0)

    chosen = controller.choose_detection([first_box, second_box])

    assert chosen is first_box


def test_without_tracker_an_untracked_box_gets_the_track_bonus(controller):
    # QUIRK: with no previous box the previous track ID defaults to -1, which
    # equals the -1 every box has without a tracker, so untracked boxes get the
    # x1000 bonus. A low-conf untracked box beats a full-conf tracked one.
    untracked_low_conf = make_box(track_id=UNTRACKED, conf=0.1)  # 1000 * (2**0.1 - 1) ≈ 72
    tracked_full_conf = make_box(track_id=7, conf=1.0)  # 1 * (2**1 - 1) = 1

    chosen = controller.choose_detection([tracked_full_conf, untracked_low_conf])

    assert chosen is untracked_low_conf


# --- track ID -------------------------------------------------------------


def test_same_track_id_beats_higher_conf(controller):
    previous_box = make_box(x=500, y=500, track_id=5)
    same_track_low_conf = make_box(x=500, y=500, track_id=5, conf=0.2)
    other_track_full_conf = make_box(x=500, y=500, track_id=6, conf=1.0)

    chosen = controller.choose_detection(
        [other_track_full_conf, same_track_low_conf], previous_bbox=previous_box
    )

    assert chosen is same_track_low_conf


def test_track_id_bonus_does_not_beat_a_much_closer_box(controller):
    previous_box = make_box(x=0, y=0, track_id=5)
    same_track_1000px_away = make_box(x=1000, y=0, track_id=5, conf=1.0)  # 1000 * 1 * 1/1000 = 1
    other_track_on_top = make_box(x=0, y=0, track_id=6, conf=1.0)  # 1 * 1 * 100 = 100

    chosen = controller.choose_detection(
        [same_track_1000px_away, other_track_on_top], previous_bbox=previous_box
    )

    assert chosen is other_track_on_top


# --- distance -------------------------------------------------------------


def test_equal_conf_closer_box_wins(controller):
    previous_box = make_box(x=0, y=0, track_id=1)
    near_box = make_box(x=200, y=0, track_id=2)
    far_box = make_box(x=800, y=0, track_id=3)

    chosen = controller.choose_detection([far_box, near_box], previous_bbox=previous_box)

    assert chosen is near_box


def test_within_100px_all_distances_tie(controller):
    # QUIRK: below the 100 px distance_weight threshold the distance factor is
    # a flat 100, so a box 99 px away ties with one at 0 px and list order wins.
    previous_box = make_box(x=0, y=0, track_id=1)
    box_99px_away = make_box(x=99, y=0, track_id=2)
    box_on_top = make_box(x=0, y=0, track_id=3)

    chosen = controller.choose_detection([box_99px_away, box_on_top], previous_bbox=previous_box)

    assert chosen is box_99px_away


def test_distance_factor_drops_at_the_100px_threshold(controller):
    # At 99 px the factor is 100 (distance_weight); at 100 px it is 1/100.
    previous_box = make_box(x=0, y=0, track_id=1)
    full_conf_at_100px = make_box(x=100, y=0, track_id=2, conf=1.0)  # 1 * 1/100 = 0.01
    low_conf_at_99px = make_box(x=99, y=0, track_id=3, conf=0.1)  # (2**0.1 - 1) * 100 ≈ 7.2

    chosen = controller.choose_detection(
        [full_conf_at_100px, low_conf_at_99px], previous_bbox=previous_box
    )

    assert chosen is low_conf_at_99px


# --- image bounds ---------------------------------------------------------


@pytest.mark.parametrize("x, y", [(1921, 100), (100, 1081), (5000, 5000)])
def test_box_centred_beyond_image_loses_to_inside_box(controller, x, y):
    outside_full_conf = make_box(x=x, y=y, conf=1.0)
    inside_low_conf = make_box(x=100, y=100, conf=0.1)

    chosen = controller.choose_detection([outside_full_conf, inside_low_conf])

    assert chosen is inside_low_conf


def test_box_centred_exactly_on_image_edge_counts_as_inside(controller):
    on_edge_full_conf = make_box(x=1920, y=1080, conf=1.0)
    inside_low_conf = make_box(x=100, y=100, conf=0.1)

    chosen = controller.choose_detection([on_edge_full_conf, inside_low_conf])

    assert chosen is on_edge_full_conf


def test_box_centred_at_negative_coordinates_counts_as_inside(controller):
    # QUIRK: only x <= w and y <= h are checked; there is no lower bound, so a
    # centre left of / above the image still counts as inside.
    negative_full_conf = make_box(x=-50, y=-50, conf=1.0)
    inside_low_conf = make_box(x=100, y=100, conf=0.1)

    chosen = controller.choose_detection([negative_full_conf, inside_low_conf])

    assert chosen is negative_full_conf


def test_box_outside_image_is_still_returned_when_it_is_the_only_one(controller):
    # QUIRK: an out-of-image box scores 0, but argmax over [0] still picks it,
    # so it is returned instead of None.
    outside_box = make_box(x=5000, y=5000)

    chosen = controller.choose_detection([outside_box])

    assert chosen is outside_box


def test_custom_image_size_moves_the_bounds(controller):
    outside_640x480 = make_box(x=700, y=100, conf=1.0)
    inside_low_conf = make_box(x=100, y=100, conf=0.1)

    chosen = controller.choose_detection([outside_640x480, inside_low_conf], w=640, h=480)

    assert chosen is inside_low_conf


# --- hand flag and touching / inside state --------------------------------


@pytest.mark.parametrize("is_inside, is_touched", [(True, False), (False, True), (True, True)])
def test_target_touching_or_inside_with_nothing_detected_keeps_previous(
    controller, is_inside, is_touched
):
    controller.is_inside = is_inside
    controller.is_touched = is_touched
    previous_box = make_box(track_id=4)

    chosen = controller.choose_detection([], previous_bbox=previous_box, hand=False)

    assert chosen is previous_box


@pytest.mark.parametrize("is_inside, is_touched", [(True, False), (False, True), (True, True)])
def test_hand_touching_or_inside_with_nothing_detected_returns_none(
    controller, is_inside, is_touched
):
    controller.is_inside = is_inside
    controller.is_touched = is_touched
    previous_box = make_box(cls=HAND_CLASS)

    chosen = controller.choose_detection([], previous_bbox=previous_box, hand=True)

    assert chosen is None


def test_target_not_touching_with_nothing_detected_returns_none(controller):
    previous_box = make_box()

    chosen = controller.choose_detection([], previous_bbox=previous_box, hand=False)

    assert chosen is None


def test_hand_true_can_choose_a_non_hand_class_box(controller):
    # The hand flag does not filter by class; navigate_hand filters before the call.
    hand_low_conf = make_box(cls=HAND_CLASS, conf=0.3)
    target_high_conf = make_box(cls=TARGET_CLASS, conf=0.9)

    chosen = controller.choose_detection([hand_low_conf, target_high_conf], hand=True)

    assert chosen is target_high_conf


def test_hand_false_can_choose_a_hand_class_box(controller):
    target_low_conf = make_box(cls=TARGET_CLASS, conf=0.3)
    hand_high_conf = make_box(cls=HAND_CLASS, conf=0.9)

    chosen = controller.choose_detection([target_low_conf, hand_high_conf], hand=False)

    assert chosen is hand_high_conf


def test_touching_with_detections_picks_best_not_previous(controller):
    controller.is_touched = True
    previous_box = make_box(x=0, y=0, track_id=4)
    new_box = make_box(x=1000, y=0, track_id=9)

    chosen = controller.choose_detection([new_box], previous_bbox=previous_box)

    assert chosen is new_box


# --- input types ----------------------------------------------------------


def test_plain_lists_with_previous_box_raise_type_error(controller):
    # QUIRK: boxes as plain lists fail because it subtracts bb[:2] (list - list).
    previous_box = [0, 0, 10, 10, 1, TARGET_CLASS, 0.5, -1]
    list_box = [100, 100, 10, 10, 2, TARGET_CLASS, 0.5, -1]

    with pytest.raises(TypeError, match="unsupported operand type"):
        controller.choose_detection([list_box], previous_bbox=previous_box)


def test_plain_lists_without_previous_box_work(controller):
    # No subtraction happens without a previous box, so lists pass there.
    list_box = [100, 100, 10, 10, 2, TARGET_CLASS, 0.5, -1]

    chosen = controller.choose_detection([list_box])

    assert chosen is list_box


def test_does_not_change_controller_state(controller):
    state_before = dict(vars(controller))
    boxes = [make_box(), make_box(x=300)]
    previous_box = make_box(track_id=3)

    controller.choose_detection(boxes, previous_bbox=previous_box)

    assert vars(controller) == state_before
