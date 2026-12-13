"""Characterization tests for C8, BB depth assignment.

`controller.bbs_to_depth` (pure) and `TaskController.get_depth`.
A box is `[x_center, y_center, width, height, track_id, cls, conf, depth]`;
depth `-1` means "not set yet".
"""

import numpy as np
import pytest

from controller import TaskController, bbs_to_depth

IMAGE_HEIGHT = 50
IMAGE_WIDTH = 100
BLANK_IMAGE = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)

DEPTH = 7  # index of the depth field in a box
NOT_SET = -1.0
UNTRACKED = -1

NO_PREVIOUS_BOXES = np.empty((0, 8))
FRAME_BETWEEN_RECOMPUTES = 3  # not a multiple of the default frame_factor 10


def box(x_center, y_center, width, height, track_id=UNTRACKED, cls=0, conf=0.9, depth=NOT_SET):
    return np.array([x_center, y_center, width, height, track_id, cls, conf, depth], dtype=float)


def depth_of(a_box):
    return a_box[DEPTH]


def constant_map(value):
    """Depth map with the same value everywhere."""
    return np.full((IMAGE_HEIGHT, IMAGE_WIDTH), value, dtype=np.float32)


def gradient_x():
    """Depth map whose value is the column index: a box's mean depth is the mean of its columns."""
    column_indices = np.arange(IMAGE_WIDTH, dtype=float)
    return np.tile(column_indices, (IMAGE_HEIGHT, 1))


def gradient_y():
    """Depth map whose value is the row index: a box's mean depth is the mean of its rows."""
    row_indices = np.arange(IMAGE_HEIGHT, dtype=float)[:, np.newaxis]
    return np.tile(row_indices, (1, IMAGE_WIDTH))


def mean_of_range(start, stop):
    return np.mean(np.arange(start, stop))


# --- bbs_to_depth ---------------------------------------------------------


@pytest.mark.parametrize("value", [0.5, 2.0, 7.25])
def test_constant_map_gives_that_value_per_box(value):
    boxes = [box(10, 10, 6, 6), box(60, 30, 20, 10)]

    boxes_with_depth = bbs_to_depth(None, constant_map(value), boxes)

    depths = [depth_of(b) for b in boxes_with_depth]
    assert depths == pytest.approx([value, value])


def test_gradient_gives_mean_inside_box():
    box_over_columns_45_to_54 = box(50, 20, 10, 6)

    boxes_with_depth = bbs_to_depth(None, gradient_x(), [box_over_columns_45_to_54])

    assert depth_of(boxes_with_depth[0]) == pytest.approx(mean_of_range(45, 55))


def test_odd_width_drops_last_column():
    box_five_wide_at_column_10 = box(10, 10, 5, 4)

    boxes_with_depth = bbs_to_depth(None, gradient_x(), [box_five_wide_at_column_10])

    # QUIRK: w=5 at xc=10 covers columns 8..11 (4 px, not 5) because x2 = xc + w//2;
    # mean 9.5, not 10

    # hans-uos/hans-study-project#35
    assert depth_of(boxes_with_depth[0]) == pytest.approx(mean_of_range(8, 12))


def test_returns_float_numpy_arrays():
    plain_list_box = [10, 10, 4, 4, 3, 41, 0.8, -1]

    boxes_with_depth = bbs_to_depth(None, constant_map(1.0), [plain_list_box])

    assert isinstance(boxes_with_depth[0], np.ndarray)
    assert boxes_with_depth[0].dtype == float


def test_fields_other_than_depth_are_kept():
    plain_list_box = [10, 10, 4, 4, 3, 41, 0.8, -1]

    boxes_with_depth = bbs_to_depth(None, constant_map(1.0), [plain_list_box])

    fields_before_depth = list(boxes_with_depth[0][:DEPTH])
    assert fields_before_depth == [10, 10, 4, 4, 3, 41, 0.8]


def test_input_box_is_not_mutated():
    plain_list_box = [10, 10, 4, 4, 3, 41, 0.8, -1]

    bbs_to_depth(None, constant_map(1.0), [plain_list_box])

    assert plain_list_box[DEPTH] == NOT_SET


def test_existing_depth_is_not_recomputed():
    box_with_depth = box(10, 10, 4, 4, depth=3.3)

    boxes_with_depth = bbs_to_depth(None, constant_map(1.0), [box_with_depth])

    assert depth_of(boxes_with_depth[0]) == pytest.approx(3.3)


@pytest.mark.parametrize("non_finite", [np.nan, np.inf, -np.inf])
def test_box_without_finite_pixels_gives_minus_one(non_finite):
    depth_map = constant_map(1.0)
    depth_map[0:20, 0:20] = non_finite
    box_inside_non_finite_patch = box(10, 10, 6, 6)

    boxes_with_depth = bbs_to_depth(None, depth_map, [box_inside_non_finite_patch])

    assert depth_of(boxes_with_depth[0]) == NOT_SET


def test_non_finite_pixels_are_left_out_of_the_mean():
    depth_map = gradient_x()
    depth_map[:, 45:48] = np.nan
    box_over_columns_45_to_54 = box(50, 20, 10, 6)

    boxes_with_depth = bbs_to_depth(None, depth_map, [box_over_columns_45_to_54])

    finite_columns_mean = mean_of_range(48, 55)
    assert depth_of(boxes_with_depth[0]) == pytest.approx(finite_columns_mean)


def test_box_partly_outside_is_clipped_to_image():
    box_over_columns_minus_3_to_6 = box(2, 10, 10, 4)

    boxes_with_depth = bbs_to_depth(None, gradient_x(), [box_over_columns_minus_3_to_6])

    inside_columns_mean = mean_of_range(0, 7)
    assert depth_of(boxes_with_depth[0]) == pytest.approx(inside_columns_mean)


@pytest.mark.parametrize(
    "x_center, y_center",
    [(200, 10), (50, 200)],
    ids=["past right", "past bottom"],
)
def test_box_fully_past_right_or_bottom_gives_minus_one(x_center, y_center):
    box_outside_image = box(x_center, y_center, 20, 4)

    boxes_with_depth = bbs_to_depth(None, gradient_x(), [box_outside_image])

    assert depth_of(boxes_with_depth[0]) == NOT_SET


def test_box_fully_past_left_edge_reads_wrapped_columns():
    box_over_columns_minus_60_to_minus_41 = box(-50, 10, 20, 4)

    boxes_with_depth = bbs_to_depth(None, gradient_x(), [box_over_columns_minus_60_to_minus_41])

    # QUIRK: x2 = -40 is negative, so depth[:, 0:-40] reads columns 0..59
    # instead of an empty ROI (-1.0)

    # hans-uos/hans-study-project#34
    assert depth_of(boxes_with_depth[0]) == pytest.approx(mean_of_range(0, 60))


def test_box_fully_past_top_edge_reads_wrapped_rows():
    box_over_rows_minus_60_to_minus_41 = box(10, -50, 4, 20)

    boxes_with_depth = bbs_to_depth(None, gradient_y(), [box_over_rows_minus_60_to_minus_41])

    # QUIRK: y2 = -40 is negative, so rows 0..9 are read instead of an empty ROI (-1.0)

    # hans-uos/hans-study-project#34
    assert depth_of(boxes_with_depth[0]) == pytest.approx(mean_of_range(0, 10))


@pytest.mark.parametrize("no_boxes", [None, []])
def test_bbs_to_depth_with_no_boxes_gives_empty_list(no_boxes):
    boxes_with_depth = bbs_to_depth(None, constant_map(1.0), no_boxes)

    assert boxes_with_depth == []


def test_no_depth_map_returns_boxes_unchanged():
    boxes = [[10, 10, 4, 4, -1, 0, 0.9, -1]]

    returned_boxes = bbs_to_depth(None, None, boxes)

    assert returned_boxes == boxes


def test_no_depth_map_returns_a_new_list():
    boxes = [[10, 10, 4, 4, -1, 0, 0.9, -1]]

    returned_boxes = bbs_to_depth(None, None, boxes)

    assert returned_boxes is not boxes


# --- TaskController.get_depth ---------------------------------------------


class FakeDepthEstimator:
    """Stands in for `TaskController._predict_and_normalize_depth`.

    Returns the same `depth_map` on every call and counts the calls.
    """

    def __init__(self, depth_map=None):
        self.depth_map = depth_map
        self.calls = 0

    def __call__(self, image):
        self.calls += 1
        return self.depth_map


def controller_with(fake_estimator):
    controller = TaskController()
    controller._predict_and_normalize_depth = fake_estimator
    return controller


def test_recompute_frame_returns_new_map():
    new_map = constant_map(2.0)
    fake = FakeDepthEstimator(new_map)

    controller = controller_with(fake)
    depth_map, _ = controller.get_depth(
        BLANK_IMAGE,
        0,
        [box(10, 10, 4, 4)],
        NO_PREVIOUS_BOXES,
    )

    assert depth_map is new_map


def test_recompute_frame_gives_boxes_depth_from_new_map():
    fake = FakeDepthEstimator(constant_map(2.0))

    controller = controller_with(fake)
    _, boxes_with_depth = controller.get_depth(
        BLANK_IMAGE,
        0,
        [box(10, 10, 4, 4)],
        NO_PREVIOUS_BOXES,
    )

    assert depth_of(boxes_with_depth[0]) == pytest.approx(2.0)


@pytest.mark.parametrize(
    "frame, expected_calls",
    [(0, 1), (1, 0), (9, 0), (10, 1), (11, 0), (20, 1)],
)
def test_map_recomputed_only_every_tenth_frame(frame, expected_calls):
    fake = FakeDepthEstimator(constant_map(1.0))
    cached_map = constant_map(0.0)

    controller = controller_with(fake)
    controller.get_depth(
        BLANK_IMAGE,
        frame,
        [box(10, 10, 4, 4)],
        NO_PREVIOUS_BOXES,
        depthmap=cached_map,
    )

    assert fake.calls == expected_calls


def test_map_recomputed_when_no_cached_map():
    fake = FakeDepthEstimator(constant_map(1.0))

    controller = controller_with(fake)
    controller.get_depth(
        BLANK_IMAGE,
        FRAME_BETWEEN_RECOMPUTES,
        [box(10, 10, 4, 4)],
        NO_PREVIOUS_BOXES,
        depthmap=None,
    )

    assert fake.calls == 1


@pytest.mark.parametrize(
    "frame_factor, frame, expected_calls",
    [(5, 5, 1), (5, 7, 0), (1, 3, 1)],
)
def test_frame_factor_sets_recompute_period(frame_factor, frame, expected_calls):
    fake = FakeDepthEstimator(constant_map(1.0))
    cached_map = constant_map(0.0)

    controller = controller_with(fake)
    controller.get_depth(
        BLANK_IMAGE,
        frame,
        [],
        NO_PREVIOUS_BOXES,
        depthmap=cached_map,
        frame_factor=frame_factor,
    )

    assert fake.calls == expected_calls


def test_between_recomputes_cached_map_is_returned():
    fake = FakeDepthEstimator()
    cached_map = constant_map(1.0)

    controller = controller_with(fake)
    depth_map, _ = controller.get_depth(
        BLANK_IMAGE,
        FRAME_BETWEEN_RECOMPUTES,
        [box(10, 10, 4, 4)],
        NO_PREVIOUS_BOXES,
        depthmap=cached_map,
    )

    assert depth_map is cached_map
    assert fake.calls == 0


def test_between_recomputes_depth_copied_by_track_id():
    fake = FakeDepthEstimator()
    previous_boxes = np.array([
        box(10, 10, 4, 4, track_id=7, depth=5.0),
        box(60, 30, 4, 4, track_id=8, depth=9.0),
    ])
    moved_track_8 = box(80, 40, 4, 4, track_id=8)

    controller = controller_with(fake)
    _, boxes_with_depth = controller.get_depth(
        BLANK_IMAGE,
        FRAME_BETWEEN_RECOMPUTES,
        [moved_track_8],
        previous_boxes,
        depthmap=constant_map(1.0),
    )

    depth_of_track_8 = 9.0  # not the cached map's 1.0
    assert depth_of(boxes_with_depth[0]) == pytest.approx(depth_of_track_8)
    assert fake.calls == 0


def test_between_recomputes_untracked_box_copies_by_class():
    fake = FakeDepthEstimator()
    previous_boxes = np.array([
        box(10, 10, 4, 4, cls=39, depth=5.0),
        box(60, 30, 4, 4, cls=41, depth=9.0),
    ])
    untracked_class_41 = box(80, 40, 4, 4, cls=41)

    controller = controller_with(fake)
    _, boxes_with_depth = controller.get_depth(
        BLANK_IMAGE,
        FRAME_BETWEEN_RECOMPUTES,
        [untracked_class_41],
        previous_boxes,
        depthmap=constant_map(1.0),
    )

    assert depth_of(boxes_with_depth[0]) == pytest.approx(9.0)
    assert fake.calls == 0


def test_untracked_boxes_of_same_class_all_copy_first_match():
    fake = FakeDepthEstimator()
    previous_boxes = np.array([
        box(10, 10, 4, 4, cls=39, depth=5.0),
        box(60, 30, 4, 4, cls=39, depth=9.0),
    ])
    same_two_boxes_untracked = [box(10, 10, 4, 4, cls=39), box(60, 30, 4, 4, cls=39)]

    controller = controller_with(fake)
    _, boxes_with_depth = controller.get_depth(
        BLANK_IMAGE,
        FRAME_BETWEEN_RECOMPUTES,
        same_two_boxes_untracked,
        previous_boxes,
        depthmap=constant_map(1.0),
    )

    depths = [depth_of(b) for b in boxes_with_depth]
    # QUIRK: class match takes the first previous box of that class,
    # so both boxes get 5.0 (second should be 9.0)
    # hans-uos/hans-study-project#36
    assert depths == [5.0, 5.0]
    assert fake.calls == 0


def test_tracked_box_without_id_match_does_not_fall_back_to_class():
    fake = FakeDepthEstimator()
    previous_boxes = np.array([box(10, 10, 4, 4, track_id=7, cls=39, depth=5.0)])
    new_track_same_class = box(10, 10, 4, 4, track_id=99, cls=39)
    cached_map = constant_map(1.0)

    controller = controller_with(fake)
    _, boxes_with_depth = controller.get_depth(
        BLANK_IMAGE,
        FRAME_BETWEEN_RECOMPUTES,
        [new_track_same_class],
        previous_boxes,
        depthmap=cached_map,
    )

    depth_from_cached_map = 1.0  # not the class-39 box's 5.0
    assert depth_of(boxes_with_depth[0]) == pytest.approx(depth_from_cached_map)
    assert fake.calls == 0


def test_unmatched_box_gets_depth_from_cached_map():
    fake = FakeDepthEstimator()
    previous_boxes = np.array([box(10, 10, 4, 4, cls=39, depth=5.0)])
    box_of_new_class = box(60, 30, 4, 4, cls=41)

    controller = controller_with(fake)
    _, boxes_with_depth = controller.get_depth(
        BLANK_IMAGE,
        FRAME_BETWEEN_RECOMPUTES,
        [box_of_new_class],
        previous_boxes,
        depthmap=constant_map(2.5),
    )

    assert depth_of(boxes_with_depth[0]) == pytest.approx(2.5)
    assert fake.calls == 0


def test_previous_box_without_depth_falls_back_to_cached_map():
    fake = FakeDepthEstimator()
    previous_boxes = np.array([box(10, 10, 4, 4, track_id=7, depth=NOT_SET)])
    same_track = box(10, 10, 4, 4, track_id=7)

    controller = controller_with(fake)
    _, boxes_with_depth = controller.get_depth(
        BLANK_IMAGE,
        FRAME_BETWEEN_RECOMPUTES,
        [same_track],
        previous_boxes,
        depthmap=constant_map(2.5),
    )

    assert depth_of(boxes_with_depth[0]) == pytest.approx(2.5)
    assert fake.calls == 0


def test_copying_depth_mutates_caller_boxes():
    fake = FakeDepthEstimator()
    previous_boxes = np.array([box(10, 10, 4, 4, track_id=7, depth=5.0)])
    caller_boxes = [box(10, 10, 4, 4, track_id=7)]

    controller = controller_with(fake)
    controller.get_depth(
        BLANK_IMAGE,
        FRAME_BETWEEN_RECOMPUTES,
        caller_boxes,
        previous_boxes,
        depthmap=constant_map(1.0),
    )

    assert depth_of(caller_boxes[0]) == 5.0
    assert fake.calls == 0


@pytest.mark.parametrize(
    "no_previous_boxes",
    [np.empty((0, 8)), np.array([])],
    ids=["shape (0, 8)", "shape (0,)"],
)
def test_empty_previous_boxes_uses_cached_map(no_previous_boxes):
    fake = FakeDepthEstimator()

    controller = controller_with(fake)
    _, boxes_with_depth = controller.get_depth(
        BLANK_IMAGE,
        FRAME_BETWEEN_RECOMPUTES,
        [box(10, 10, 4, 4)],
        no_previous_boxes,
        depthmap=constant_map(3.0),
    )

    assert depth_of(boxes_with_depth[0]) == pytest.approx(3.0)
    assert fake.calls == 0


def test_get_depth_with_no_boxes_gives_empty_list():
    fake = FakeDepthEstimator()
    previous_boxes = np.array([box(10, 10, 4, 4, track_id=7, depth=5.0)])

    controller = controller_with(fake)
    _, boxes_with_depth = controller.get_depth(
        BLANK_IMAGE,
        FRAME_BETWEEN_RECOMPUTES,
        [],
        previous_boxes,
        depthmap=constant_map(1.0),
    )

    assert boxes_with_depth == []
    assert fake.calls == 0
