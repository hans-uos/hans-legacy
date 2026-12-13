"""C9 target / hand selection: BraceletController.choose_detection."""

import numpy as np
import pytest

from bracelet import BraceletController


def bb(x=100, y=100, track_id=-1, conf=0.5, cls=0, w=10, h=10):
    """An 8-field box [xc, yc, w, h, track_id, cls, conf, depth] as np.ndarray."""
    return np.array([x, y, w, h, track_id, cls, conf, -1.0], dtype=float)


@pytest.fixture
def ctrl():
    return BraceletController()


def same(a, b):
    return a is b


# --- empty / single -------------------------------------------------------


@pytest.mark.parametrize("hand", [True, False])
def test_empty_list_returns_none(ctrl, hand):
    assert ctrl.choose_detection([], hand=hand) is None


@pytest.mark.parametrize("hand", [True, False])
def test_single_candidate_is_chosen(ctrl, hand):
    box = bb()
    assert same(ctrl.choose_detection([box], hand=hand), box)


# --- confidence -----------------------------------------------------------


def test_higher_conf_wins_without_previous(ctrl):
    low, high = bb(conf=0.3), bb(conf=0.9)
    assert same(ctrl.choose_detection([low, high]), high)
    assert same(ctrl.choose_detection([high, low]), high)


def test_conf_zero_scores_zero_so_first_box_wins_tie(ctrl):
    # 2**0 - 1 == 0, so both score 0 and argmax picks the first.
    a, b = bb(conf=0.0, x=10), bb(conf=0.0, x=20)
    assert same(ctrl.choose_detection([a, b]), a)


def test_without_tracker_every_box_gets_track_bonus(ctrl, monkeypatch):
    # QUIRK: with no previous box, previous_track_id defaults to -1; without a
    # tracker every box also has track_id -1, so -1 == -1 gives every box the
    # x1000 bonus. Ranking is unchanged (all get it), but the bonus is meaningless.
    # Observe the score via np.argmax's input.
    seen = {}
    real_argmax = np.argmax

    def spy(candidates):
        seen["candidates"] = list(candidates)
        return real_argmax(candidates)

    monkeypatch.setattr(np, "argmax", spy)
    ctrl.choose_detection([bb(track_id=-1, conf=1.0), bb(track_id=7, conf=1.0)])
    assert seen["candidates"] == pytest.approx([1000.0, 1.0])


# --- track ID -------------------------------------------------------------


def test_same_track_id_beats_higher_conf(ctrl):
    prev = bb(track_id=5, x=500, y=500)
    tracked = bb(track_id=5, conf=0.2, x=500, y=500)
    other = bb(track_id=6, conf=1.0, x=500, y=500)
    assert same(ctrl.choose_detection([other, tracked], previous_bbox=prev), tracked)


def test_track_id_bonus_does_not_beat_a_much_closer_box(ctrl):
    # Tracked box 1000 px away: 1000 * 1 * 1/1000 = 1.
    # Other box within 100 px: 1 * 1 * 100 = 100.
    prev = bb(track_id=5, x=0, y=0)
    tracked_far = bb(track_id=5, conf=1.0, x=1000, y=0)  # 1000 * 1 * 1/1000 = 1
    near_other = bb(track_id=6, conf=1.0, x=0, y=0)  # 1 * 1 * 100 = 100
    assert same(ctrl.choose_detection([tracked_far, near_other], previous_bbox=prev), near_other)


# --- distance -------------------------------------------------------------


def test_equal_conf_closer_box_wins(ctrl):
    prev = bb(track_id=1, x=0, y=0)
    near = bb(track_id=2, x=200, y=0)
    far = bb(track_id=3, x=800, y=0)
    assert same(ctrl.choose_detection([far, near], previous_bbox=prev), near)


def test_within_100px_all_distances_tie(ctrl):
    # QUIRK: below 100 px the distance term is a flat 100, so a box 99 px away
    # ties with one at 0 px and the first in the list wins.
    prev = bb(track_id=1, x=0, y=0)
    at_99 = bb(track_id=2, x=99, y=0)
    at_0 = bb(track_id=3, x=0, y=0)
    assert same(ctrl.choose_detection([at_99, at_0], previous_bbox=prev), at_99)


def test_distance_term_jumps_at_100px(ctrl):
    # 99 px -> factor 100; 100 px -> factor 1/100. A low-conf box at 99 px
    # beats a full-conf box at 100 px.
    prev = bb(track_id=1, x=0, y=0)
    at_100 = bb(track_id=2, conf=1.0, x=100, y=0)  # 1 * 1 * 0.01
    at_99 = bb(track_id=3, conf=0.1, x=99, y=0)  # (2**0.1-1)*100 ~ 7.2
    assert same(ctrl.choose_detection([at_100, at_99], previous_bbox=prev), at_99)


# --- image bounds ---------------------------------------------------------


@pytest.mark.parametrize("x, y", [(1921, 100), (100, 1081), (5000, 5000)])
def test_box_centred_beyond_image_loses_to_inside_box(ctrl, x, y):
    outside = bb(x=x, y=y, conf=1.0)
    inside = bb(x=100, y=100, conf=0.1)
    assert same(ctrl.choose_detection([outside, inside]), inside)


@pytest.mark.parametrize("x, y", [(1920, 1080), (-50, -50)])
def test_bounds_check_is_inclusive_and_has_no_lower_limit(ctrl, x, y):
    # Only x <= w and y <= h are checked; the edge and negative centres count.
    edge = bb(x=x, y=y, conf=1.0)
    inside = bb(x=100, y=100, conf=0.1)
    assert same(ctrl.choose_detection([edge, inside]), edge)


def test_box_outside_image_is_still_returned_when_it_is_the_only_one(ctrl):
    # QUIRK: an out-of-image box scores 0, but argmax over [0] still picks it,
    # so it is returned instead of None.
    outside = bb(x=5000, y=5000)
    assert same(ctrl.choose_detection([outside]), outside)


def test_custom_image_size(ctrl):
    box = bb(x=700, y=100, conf=1.0)
    inside = bb(x=100, y=100, conf=0.1)
    assert same(ctrl.choose_detection([box, inside], w=640, h=480), inside)


# --- hand flag and touching / inside state --------------------------------


@pytest.mark.parametrize("is_inside, is_touched", [(True, False), (False, True), (True, True)])
def test_target_touching_or_inside_with_nothing_detected_keeps_previous(ctrl, is_inside, is_touched):
    ctrl.is_inside, ctrl.is_touched = is_inside, is_touched
    prev = bb(track_id=4)
    assert same(ctrl.choose_detection([], previous_bbox=prev, hand=False), prev)


@pytest.mark.parametrize("is_inside, is_touched", [(True, False), (False, True)])
def test_hand_touching_or_inside_with_nothing_detected_returns_none(ctrl, is_inside, is_touched):
    ctrl.is_inside, ctrl.is_touched = is_inside, is_touched
    assert ctrl.choose_detection([], previous_bbox=bb(), hand=True) is None


def test_target_not_touching_with_nothing_detected_returns_none(ctrl):
    assert ctrl.choose_detection([], previous_bbox=bb(), hand=False) is None


@pytest.mark.parametrize("is_inside", [True, False])
def test_hand_flag_does_not_filter_boxes(ctrl, is_inside):
    # The hand flag only changes the empty-list fallback; it does not filter by
    # class. navigate_hand filters by class before calling.
    ctrl.is_inside = is_inside
    target_cls, hand_cls = bb(cls=39, conf=0.9), bb(cls=80, conf=0.3)
    boxes = [hand_cls, target_cls]
    assert same(ctrl.choose_detection(boxes, hand=True), target_cls)
    assert same(ctrl.choose_detection(boxes, hand=False), target_cls)


def test_touching_with_detections_picks_best_not_previous(ctrl):
    ctrl.is_touched = True
    prev = bb(track_id=4, x=0, y=0)
    new = bb(track_id=9, x=1000, y=0)
    assert same(ctrl.choose_detection([new], previous_bbox=prev), new)


# --- input types ----------------------------------------------------------


def test_plain_lists_with_previous_raise_type_error(ctrl):
    # QUIRK: boxes as plain lists fail because it subtracts bb[:2] (list - list).
    prev = [0, 0, 10, 10, 1, 0, 0.5, -1]
    box = [100, 100, 10, 10, 2, 0, 0.5, -1]
    with pytest.raises(TypeError):
        ctrl.choose_detection([box], previous_bbox=prev)


def test_plain_lists_without_previous_work(ctrl):
    # No subtraction happens without a previous box, so lists pass there.
    box = [100, 100, 10, 10, 2, 0, 0.5, -1]
    assert ctrl.choose_detection([box]) is box


def test_does_not_change_state(ctrl):
    before = dict(vars(ctrl))
    ctrl.choose_detection([bb(), bb(x=300)], previous_bbox=bb(track_id=3))
    assert vars(ctrl) == before
