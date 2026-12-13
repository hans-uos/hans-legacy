"""Characterization tests for C7, depth post-processing (no model is loaded).

- `controller._deep_merge_missing`: fills a config with defaults.
- `TaskController._predict_and_normalize_depth`: cleans the depth estimator's
  output. The estimator is a fake.
- `compute_proportional_depths` and `create_csv`: evaluation helpers that are
  copied into both `MidasDepthEstimator` and `UniDepthEstimator`. Every test of
  them runs once per estimator, so a difference between the copies would show.
"""

import cv2
import numpy as np
import pytest
import torch

import controller
from controller import TaskController, _deep_merge_missing
from midas_estimator import MidasDepthEstimator
from unidepth_estimator import UniDepthEstimator

IMAGE_HEIGHT = 4
IMAGE_WIDTH = 6
BLANK_IMAGE = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
INFERENCE_TIME = 0.123


# --- _deep_merge_missing --------------------------------------------------


def test_merge_adds_missing_keys():
    config = {"camera": 0}
    defaults = {"camera": 0, "fps": 30}

    _deep_merge_missing(config, defaults)

    assert config == {"camera": 0, "fps": 30}


def test_merge_never_overwrites_existing_keys():
    config = {"fps": 60}
    defaults = {"fps": 30}

    _deep_merge_missing(config, defaults)

    assert config == {"fps": 60}


def test_merge_fills_nested_dicts():
    config = {"depth": {"model": "midas"}}
    defaults = {"depth": {"model": "unidepth", "frame_factor": 10}}

    _deep_merge_missing(config, defaults)

    assert config == {"depth": {"model": "midas", "frame_factor": 10}}


@pytest.mark.parametrize(
    "config, defaults",
    [
        ({"depth": "off"}, {"depth": {"model": "unidepth"}}),
        ({"depth": {"model": "midas"}}, {"depth": "off"}),
    ],
    ids=["value_kept_over_dict", "dict_kept_over_value"],
)
def test_merge_keeps_existing_value_when_types_differ(config, defaults):
    config_before = {"depth": config["depth"]}

    _deep_merge_missing(config, defaults)

    assert config == config_before


def test_merge_leaves_source_unchanged():
    config = {"depth": {"model": "midas"}}
    defaults = {"depth": {"model": "unidepth"}, "fps": 30}

    _deep_merge_missing(config, defaults)

    assert defaults == {"depth": {"model": "unidepth"}, "fps": 30}


def test_merge_adds_a_missing_nested_dict_by_reference():
    config = {}
    defaults = {"depth": {"model": "unidepth"}}

    _deep_merge_missing(config, defaults)

    # Not a copy: changing config["depth"] later also changes defaults["depth"].
    assert config["depth"] is defaults["depth"]


# --- _predict_and_normalize_depth -----------------------------------------


class FakeDepthModel:
    """Stands in for `depth_estimator`: `predict_depth` returns a fixed map and time."""

    def __init__(self, depth_map, inference_time=INFERENCE_TIME):
        self.depth_map = depth_map
        self.inference_time = inference_time

    def predict_depth(self, image):
        return self.depth_map, self.inference_time


def normalize(depth_map, image=BLANK_IMAGE):
    task_controller = TaskController()
    task_controller.depth_estimator = FakeDepthModel(depth_map)
    return task_controller._predict_and_normalize_depth(image)


def float64_map(value):
    return np.full((IMAGE_HEIGHT, IMAGE_WIDTH), value, dtype=np.float64)


def test_normalized_map_is_float32_with_image_size():
    depth_map = normalize(float64_map(2.5))

    assert depth_map.dtype == np.float32
    assert depth_map.shape == (IMAGE_HEIGHT, IMAGE_WIDTH)
    assert np.all(depth_map == 2.5)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_values_become_zero(bad_value):
    raw_map = float64_map(2.5)
    raw_map[1, 2] = bad_value

    depth_map = normalize(raw_map)

    assert depth_map[1, 2] == 0.0  # see hans-study-project#56
    assert np.all(np.isfinite(depth_map))


def test_torch_tensor_becomes_numpy_array():
    tensor_map = torch.full((IMAGE_HEIGHT, IMAGE_WIDTH), 3.0)

    depth_map = normalize(tensor_map)

    assert isinstance(depth_map, np.ndarray)
    assert depth_map.dtype == np.float32
    assert np.all(depth_map == 3.0)


def test_batch_and_channel_axes_are_squeezed():
    batched_map = np.full((1, 1, IMAGE_HEIGHT, IMAGE_WIDTH), 3.0)

    depth_map = normalize(batched_map)

    assert depth_map.shape == (IMAGE_HEIGHT, IMAGE_WIDTH)


def test_smaller_map_is_resized_to_image_with_nearest_neighbour(monkeypatch):
    # controller.py gets `cv2` from yolov5.utils.general, which conftest.py fakes.
    # In the real program that is the real cv2, so put it back for this test.
    monkeypatch.setattr(controller, "cv2", cv2)
    two_by_three_map = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)

    depth_map = normalize(two_by_three_map)

    # Each source pixel becomes a 2x2 block; nearest-neighbour adds no new values.
    expected = np.array(
        [
            [1, 1, 2, 2, 3, 3],
            [1, 1, 2, 2, 3, 3],
            [4, 4, 5, 5, 6, 6],
            [4, 4, 5, 5, 6, 6],
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(depth_map, expected)


def test_multi_channel_map_stays_three_dimensional():
    three_channel_map = np.ones((2, 3, 3), dtype=np.float32)

    depth_map = normalize(three_channel_map)

    # QUIRK: the docstring promises a 2-D map of the image size, but a map that
    # is still 3-D after squeezing is neither flattened nor resized. hans-study-project#76
    assert depth_map.shape == (2, 3, 3)


def test_inference_time_is_dropped():
    result = normalize(float64_map(1.0))

    # QUIRK: predict_depth returns (map, inference_time), but only the map comes
    # back, so the live pipeline never sees the depth inference time. hans-study-project#75
    assert isinstance(result, np.ndarray)


# --- compute_proportional_depths (both estimators) ------------------------


@pytest.fixture(params=[MidasDepthEstimator, UniDepthEstimator], ids=["midas", "unidepth"])
def estimator(request):
    """An estimator object without __init__, so no model is loaded."""
    estimator_class = request.param
    return object.__new__(estimator_class)


@pytest.mark.parametrize(
    "depth_values, expected_proportions",
    [
        ([], {}),
        ([5.0], {}),
        ([2.0, 4.0], {"0-1": 0.5}),
        ([2.0, 4.0, 8.0], {"0-1": 0.5, "0-2": 0.25, "1-2": 0.5}),
        ([0.0, 4.0], {"0-1": 0.0}),
    ],
    ids=["no_objects", "one_object", "two_objects", "three_objects", "zero_numerator"],
)
def test_proportions_of_every_pair(estimator, depth_values, expected_proportions):
    proportions = estimator.compute_proportional_depths(depth_values)

    assert proportions == pytest.approx(expected_proportions)


def test_zero_denominator_gives_infinity(estimator):
    proportions = estimator.compute_proportional_depths([2.0, 0.0])

    # QUIRK: a zero depth gives an infinite ratio instead of being skipped,
    # which makes the relative error in create_csv infinite. hans-study-project#77
    assert proportions == {"0-1": np.inf}


def test_both_estimators_compute_the_same_proportions():
    depth_values = [1.5, 3.0, 0.0, 6.0]
    midas = object.__new__(MidasDepthEstimator)
    unidepth = object.__new__(UniDepthEstimator)

    assert midas.compute_proportional_depths(depth_values) == unidepth.compute_proportional_depths(depth_values)


# --- create_csv (both estimators) -----------------------------------------

# create_csv expects a Roboflow label name: "<image>_jpg.rf.<32-char hash>.txt".
# It cuts the last 44 characters off for the image name and takes the first
# three characters of the hash as an id.
IMAGE_NAME = "kitchen_042"
LABEL_HASH = "abc" + "0" * 29
LABEL_FILE_NAME = f"{IMAGE_NAME}_jpg.rf.{LABEL_HASH}.txt"
IMAGE_ID = f"{IMAGE_NAME}_abc"

FRAME_HEIGHT = 4
FRAME_WIDTH = 8
FRAME = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)

CUP_CLOSE = 4
PLANT = 9


def write_labels(tmp_path, label_lines):
    label_file = tmp_path / LABEL_FILE_NAME
    label_file.write_text("".join(line + "\n" for line in label_lines))
    return str(label_file)


def label(class_id, x_center, y_center, width, height, true_depth):
    """One YOLO label line; coordinates are fractions of the frame size."""
    return f"{class_id} {x_center} {y_center} {width} {height} {true_depth}"


def column_index_map():
    """Depth map whose value is the column index."""
    column_indices = np.arange(FRAME_WIDTH, dtype=np.float32)
    return np.tile(column_indices, (FRAME_HEIGHT, 1))


def row_and_column_map():
    """Depth map whose value is `column + 10 * row`, so every pixel has its own value."""
    row_indices = np.arange(FRAME_HEIGHT, dtype=np.float32)[:, np.newaxis]
    column_indices = np.arange(FRAME_WIDTH, dtype=np.float32)
    return column_indices + 10 * row_indices


def test_metric_mode_has_one_row_per_box(estimator, tmp_path):
    label_file = write_labels(
        tmp_path,
        [
            label(CUP_CLOSE, 0.5, 0.5, 0.5, 0.5, 3.0),
            label(PLANT, 0.25, 0.5, 0.25, 0.5, 1.0),
        ],
    )

    rows = estimator.create_csv(label_file, column_index_map(), FRAME, INFERENCE_TIME, metric=True)

    assert len(rows) == 2


def test_metric_row_columns(estimator, tmp_path):
    # Box over rows 1..2 and columns 2..5: mean depth 3.5 + 10 * 1.5 = 18.5.
    # Centre pixel is row 2, column 4: depth 4 + 10 * 2 = 24.
    label_file = write_labels(tmp_path, [label(CUP_CLOSE, 0.5, 0.5, 0.5, 0.5, 3.0)])

    rows = estimator.create_csv(label_file, row_and_column_map(), FRAME, INFERENCE_TIME, metric=True)

    image_id, class_name, mean_depth, center_depth, true_depth, inference_time = rows[0]
    assert image_id == IMAGE_ID
    assert class_name == "cup_close"
    assert mean_depth == pytest.approx(18.5)
    assert center_depth == 24.0
    assert true_depth == 3.0
    assert inference_time == INFERENCE_TIME


def test_box_past_the_right_edge_is_clipped(estimator, tmp_path):
    # Box over columns 5..8; the map ends at column 7, so only 5, 6 and 7 count.
    label_file = write_labels(tmp_path, [label(PLANT, 0.875, 0.5, 0.5, 0.5, 1.0)])

    rows = estimator.create_csv(label_file, column_index_map(), FRAME, INFERENCE_TIME, metric=True)

    mean_depth = rows[0][2]
    assert mean_depth == pytest.approx(6.0)


def test_box_past_the_left_edge_is_clipped(estimator, tmp_path):
    # Box would start at column -1; it is clamped to start at 0, so columns 0..2 count.
    # Without the clamp, depth[:, -1:3] would be empty and the mean NaN.
    label_file = write_labels(tmp_path, [label(PLANT, 0.125, 0.5, 0.5, 0.5, 1.0)])

    rows = estimator.create_csv(label_file, column_index_map(), FRAME, INFERENCE_TIME, metric=True)

    mean_depth = rows[0][2]
    assert mean_depth == pytest.approx(1.0)


def test_relative_mode_has_one_summary_row(estimator, tmp_path):
    label_file = write_labels(
        tmp_path,
        [
            label(CUP_CLOSE, 0.25, 0.5, 0.25, 0.5, 2.0),
            label(PLANT, 0.75, 0.5, 0.25, 0.5, 4.0),
        ],
    )

    rows = estimator.create_csv(label_file, column_index_map(), FRAME, INFERENCE_TIME, metric=False)

    assert len(rows) == 1
    image_id, average_error, inference_time = rows[0]
    assert image_id == IMAGE_ID
    assert inference_time == INFERENCE_TIME


def test_relative_error_is_divided_by_number_of_boxes(estimator, tmp_path):
    # Centre depths are columns 2 and 6: estimated ratio 2/6, true ratio 2/4.
    label_file = write_labels(
        tmp_path,
        [
            label(CUP_CLOSE, 0.25, 0.5, 0.25, 0.5, 2.0),
            label(PLANT, 0.75, 0.5, 0.25, 0.5, 4.0),
        ],
    )

    rows = estimator.create_csv(label_file, column_index_map(), FRAME, INFERENCE_TIME, metric=False)

    one_pair_error = abs(2 / 4 - 2 / 6)
    average_error = rows[0][1]
    # QUIRK: the error is summed over 1 pair but divided by 2 boxes, so it is
    # halved. hans-study-project#78
    assert average_error == pytest.approx(one_pair_error / 2)


def test_relative_error_is_infinite_when_a_centre_depth_is_zero(estimator, tmp_path):
    # Second box centre is in column 0, where the depth is 0.
    label_file = write_labels(
        tmp_path,
        [
            label(CUP_CLOSE, 0.5, 0.5, 0.25, 0.5, 2.0),
            label(PLANT, 0.0625, 0.5, 0.125, 0.5, 4.0),
        ],
    )

    rows = estimator.create_csv(label_file, column_index_map(), FRAME, INFERENCE_TIME, metric=False)

    average_error = rows[0][1]
    assert average_error == np.inf  # QUIRK: zero depth gives an infinite ratio, hans-study-project#77


def test_empty_label_file_gives_zero_error(estimator, tmp_path):
    label_file = write_labels(tmp_path, [])

    rows = estimator.create_csv(label_file, column_index_map(), FRAME, INFERENCE_TIME, metric=False)

    assert rows == [[IMAGE_ID, 0, INFERENCE_TIME]]


def test_depth_map_of_another_size_is_resized_with_width_and_height_swapped(estimator, tmp_path):
    two_by_three_map = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.float32)
    label_file = write_labels(tmp_path, [label(CUP_CLOSE, 0.5, 0.5, 0.5, 0.5, 3.0)])

    rows = estimator.create_csv(label_file, two_by_three_map, FRAME, INFERENCE_TIME, metric=True)

    center_depth = rows[0][3]
    # QUIRK: cv2.resize gets (height, width) = (4, 8) but reads it as (width, height),
    # so the map becomes 8 rows x 4 columns instead of 4 x 8. Resized the right way,
    # the centre depth would be 3.4375. hans-study-project#82
    assert center_depth == pytest.approx(3.25)


def test_unknown_class_id_raises_in_metric_mode(estimator, tmp_path):
    unknown_class = 99
    label_file = write_labels(tmp_path, [label(unknown_class, 0.5, 0.5, 0.5, 0.5, 3.0)])

    with pytest.raises(KeyError):
        estimator.create_csv(label_file, column_index_map(), FRAME, INFERENCE_TIME, metric=True)
