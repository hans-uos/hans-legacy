"""Characterization tests for C8, BB depth assignment.

`controller.bbs_to_depth` (pure) and `TaskController.get_depth`.
A box is `[xc, yc, w, h, track_id, cls, conf, depth]`; depth `-1` means "not set".
"""

import numpy as np
import pytest

from controller import TaskController, bbs_to_depth

H, W = 50, 100


def bb(xc, yc, w, h, track_id=-1, cls=0, conf=0.9, depth=-1.0):
    return np.array([xc, yc, w, h, track_id, cls, conf, depth], dtype=float)


def gradient_x():
    """Depth equals the column index: the mean over a box is the mean of its columns."""
    return np.tile(np.arange(W, dtype=float), (H, 1))


def constant(value):
    return np.full((H, W), value, dtype=np.float32)


# --- bbs_to_depth ---------------------------------------------------------


@pytest.mark.parametrize("value", [0.5, 2.0, 7.25])
def test_constant_map_gives_that_value_per_box(value):
    boxes = [bb(10, 10, 6, 6), bb(60, 30, 20, 10)]

    out = bbs_to_depth(None, constant(value), boxes)

    assert [b[7] for b in out] == pytest.approx([value, value])


def test_gradient_gives_mean_inside_box():
    # w=10 at xc=50 covers columns 45..54
    out = bbs_to_depth(None, gradient_x(), [bb(50, 20, 10, 6)])

    assert out[0][7] == pytest.approx(np.mean(np.arange(45, 55)))


def test_odd_width_drops_last_column():
    # QUIRK: w=5 at xc=10 covers columns 8..11 (4 px, not 5) because x2 = xc + w//2; mean 9.5, not 10; hans-uos/hans-study-project#35
    out = bbs_to_depth(None, gradient_x(), [bb(10, 10, 5, 4)])

    assert out[0][7] == pytest.approx(9.5)


def test_other_fields_kept_and_float_array_returned():
    box = [10, 10, 4, 4, 3, 41, 0.8, -1]  # plain list in

    out = bbs_to_depth(None, constant(1.0), [box])

    assert isinstance(out[0], np.ndarray)
    assert out[0].dtype == float
    assert list(out[0][:7]) == [10, 10, 4, 4, 3, 41, 0.8]
    assert box[7] == -1  # input not mutated


def test_existing_depth_is_not_recomputed():
    out = bbs_to_depth(None, constant(1.0), [bb(10, 10, 4, 4, depth=3.3)])

    assert out[0][7] == pytest.approx(3.3)


def test_no_finite_pixels_gives_minus_one():
    depth = constant(1.0)
    depth[0:20, 0:20] = np.nan
    depth[0:20, 20:40] = np.inf

    out = bbs_to_depth(None, depth, [bb(10, 10, 6, 6), bb(30, 10, 6, 6)])

    assert [b[7] for b in out] == [-1.0, -1.0]


def test_non_finite_pixels_are_ignored_in_mean():
    depth = constant(4.0)
    depth[8:10, 8:12] = np.nan  # top half of the box below

    out = bbs_to_depth(None, depth, [bb(10, 10, 4, 4)])

    assert out[0][7] == pytest.approx(4.0)


def test_box_partly_outside_is_clipped_to_image():
    # w=10 at xc=2 would cover columns -3..6; clipped to 0..6
    out = bbs_to_depth(None, gradient_x(), [bb(2, 10, 10, 4)])

    assert out[0][7] == pytest.approx(np.mean(np.arange(0, 7)))


@pytest.mark.parametrize("xc, yc", [(200, 10), (50, 200)])
def test_box_fully_past_right_or_bottom_gives_minus_one(xc, yc):
    out = bbs_to_depth(None, gradient_x(), [bb(xc, yc, 20, 4)])

    assert out[0][7] == -1.0


def test_box_fully_past_left_edge_reads_wrapped_columns():
    # QUIRK: x2 = -40 is negative, so depth[:, 0:-40] reads columns 0..59 instead of an empty ROI (-1.0); hans-uos/hans-study-project#34
    out = bbs_to_depth(None, gradient_x(), [bb(-50, 10, 20, 4)])

    assert out[0][7] == pytest.approx(np.mean(np.arange(0, 60)))


def test_box_fully_past_top_edge_reads_wrapped_rows():
    # QUIRK: y2 = -40 is negative, so rows 0..9 are read instead of an empty ROI (-1.0); hans-uos/hans-study-project#34
    depth = np.tile(np.arange(H, dtype=float)[:, None], (1, W))  # depth = row index

    out = bbs_to_depth(None, depth, [bb(10, -50, 4, 20)])

    assert out[0][7] == pytest.approx(np.mean(np.arange(0, 10)))


@pytest.mark.parametrize("bbs", [None, []])
def test_no_boxes_gives_empty_list(bbs):
    assert bbs_to_depth(None, constant(1.0), bbs) == []


def test_no_depth_map_returns_boxes_unchanged():
    boxes = [[10, 10, 4, 4, -1, 0, 0.9, -1]]

    out = bbs_to_depth(None, None, boxes)

    assert out == boxes
    assert out is not boxes


# --- TaskController.get_depth ---------------------------------------------


class FakeDepth:
    """Stands in for `_predict_and_normalize_depth`: returns `maps` in turn, counts calls."""

    def __init__(self, *maps):
        self.maps = list(maps)
        self.calls = 0

    def __call__(self, im0):
        m = self.maps[min(self.calls, len(self.maps) - 1)]
        self.calls += 1
        return m


def make_controller(*maps):
    controller = TaskController(run_depth_estimator=True)
    fake = FakeDepth(*maps)
    controller._predict_and_normalize_depth = fake
    return controller, fake


IM0 = np.zeros((H, W, 3), dtype=np.uint8)
EMPTY_PREV = np.empty((0, 8))


def test_recompute_frame_uses_new_map():
    controller, fake = make_controller(constant(2.0))

    depthmap, out = controller.get_depth(IM0, 0, [bb(10, 10, 4, 4)], EMPTY_PREV, depthmap=None)

    assert fake.calls == 1
    assert depthmap is fake.maps[0]
    assert out[0][7] == pytest.approx(2.0)


def test_map_recomputed_only_every_tenth_frame():
    controller, fake = make_controller(constant(1.0))
    depthmap, prev = None, EMPTY_PREV
    calls_at = []

    for frame in range(25):
        before = fake.calls
        depthmap, out = controller.get_depth(IM0, frame, [bb(10, 10, 4, 4)], prev, depthmap=depthmap)
        prev = np.array(out)
        if fake.calls > before:
            calls_at.append(frame)

    assert calls_at == [0, 10, 20]


def test_map_recomputed_when_no_cached_map():
    controller, fake = make_controller(constant(1.0))

    controller.get_depth(IM0, 7, [bb(10, 10, 4, 4)], EMPTY_PREV, depthmap=None)

    assert fake.calls == 1


@pytest.mark.parametrize("frame_factor, frame, recomputed", [(5, 5, True), (5, 7, False), (1, 3, True)])
def test_frame_factor_sets_recompute_period(frame_factor, frame, recomputed):
    controller, fake = make_controller(constant(1.0))

    controller.get_depth(IM0, frame, [], EMPTY_PREV, depthmap=constant(0.0), frame_factor=frame_factor)

    assert fake.calls == (1 if recomputed else 0)


def test_between_recomputes_depth_copied_by_track_id():
    controller, fake = make_controller()
    prev = np.array([bb(10, 10, 4, 4, track_id=7, cls=0, depth=5.0), bb(60, 30, 4, 4, track_id=8, cls=0, depth=9.0)])
    cached = constant(1.0)

    depthmap, out = controller.get_depth(IM0, 3, [bb(80, 40, 4, 4, track_id=8, cls=0)], prev, depthmap=cached)

    assert fake.calls == 0
    assert depthmap is cached
    assert out[0][7] == pytest.approx(9.0)  # from track 8, not from the cached map


def test_between_recomputes_untracked_box_copies_by_class():
    controller, _ = make_controller()
    prev = np.array([bb(10, 10, 4, 4, cls=39, depth=5.0), bb(60, 30, 4, 4, cls=41, depth=9.0)])

    _, out = controller.get_depth(IM0, 3, [bb(80, 40, 4, 4, cls=41)], prev, depthmap=constant(1.0))

    assert out[0][7] == pytest.approx(9.0)


def test_untracked_boxes_of_same_class_all_copy_first_match():
    controller, _ = make_controller()
    prev = np.array([bb(10, 10, 4, 4, cls=39, depth=5.0), bb(60, 30, 4, 4, cls=39, depth=9.0)])
    outputs = [bb(10, 10, 4, 4, cls=39), bb(60, 30, 4, 4, cls=39)]

    _, out = controller.get_depth(IM0, 3, outputs, prev, depthmap=constant(1.0))

    # QUIRK: class match takes the first previous box of that class, so both boxes get 5.0 (second should be 9.0); hans-uos/hans-study-project#36
    assert [b[7] for b in out] == [5.0, 5.0]


def test_tracked_box_without_id_match_does_not_fall_back_to_class():
    controller, _ = make_controller()
    prev = np.array([bb(10, 10, 4, 4, track_id=7, cls=39, depth=5.0)])

    _, out = controller.get_depth(IM0, 3, [bb(10, 10, 4, 4, track_id=99, cls=39)], prev, depthmap=constant(1.0))

    assert out[0][7] == pytest.approx(1.0)  # from the cached map


def test_unmatched_box_gets_depth_from_cached_map():
    controller, fake = make_controller()
    prev = np.array([bb(10, 10, 4, 4, cls=39, depth=5.0)])

    _, out = controller.get_depth(IM0, 3, [bb(60, 30, 4, 4, cls=41)], prev, depthmap=constant(2.5))

    assert fake.calls == 0
    assert out[0][7] == pytest.approx(2.5)


def test_copied_minus_one_is_recomputed_from_cached_map():
    controller, _ = make_controller()
    prev = np.array([bb(10, 10, 4, 4, track_id=7, depth=-1.0)])

    _, out = controller.get_depth(IM0, 3, [bb(10, 10, 4, 4, track_id=7)], prev, depthmap=constant(2.5))

    assert out[0][7] == pytest.approx(2.5)


def test_copy_mutates_caller_boxes():
    controller, _ = make_controller()
    prev = np.array([bb(10, 10, 4, 4, track_id=7, depth=5.0)])
    outputs = [bb(10, 10, 4, 4, track_id=7)]

    controller.get_depth(IM0, 3, outputs, prev, depthmap=constant(1.0))

    assert outputs[0][7] == 5.0


@pytest.mark.parametrize("prev", [np.empty((0, 8)), np.array([])])
def test_empty_prev_outputs_uses_cached_map(prev):
    controller, fake = make_controller()

    depthmap, out = controller.get_depth(IM0, 3, [bb(10, 10, 4, 4)], prev, depthmap=constant(3.0))

    assert fake.calls == 0
    assert out[0][7] == pytest.approx(3.0)


def test_no_boxes_gives_empty_list():
    controller, _ = make_controller()
    prev = np.array([bb(10, 10, 4, 4, track_id=7, depth=5.0)])

    _, out = controller.get_depth(IM0, 3, [], prev, depthmap=constant(1.0))

    assert out == []
