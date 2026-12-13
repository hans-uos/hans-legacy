"""Characterization tests for C6, the detection normalizer.

`detection_normalizer.normalize_detections` turns one frame's detections into
a list of bb arrays (x_center, y_center, width, height, track_id, cls, conf, depth).

It takes two kinds of input:
- raw detections from YOLO, one row (x1, y1, x2, y2, conf, cls) each
- tracker output, one row (x1, y1, x2, y2, track_id, cls, conf) each
"""

import cv2
import numpy as np
import pytest

import detection_normalizer
from detection_normalizer import normalize_detections

NO_PREVIOUS_FRAME = None
KEEP_ALL_CLASSES = None
RAW = False
TRACKED = True

NOT_SET = -1  # the placeholder for an unknown track ID or depth

# Fields of a bb.
X_CENTER, Y_CENTER, WIDTH, HEIGHT, TRACK_ID, CLS, CONF, DEPTH = range(8)

FRAME_HEIGHT = 20
FRAME_WIDTH = 30

CUP = 41
BOTTLE = 39
HAND = 80


def real_xyxy2xywh(box_xyxy):
    """The yolov5 function, written out: yolov5 is faked in conftest.py."""
    x1, y1, x2, y2 = box_xyxy
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])


@pytest.fixture(autouse=True)
def use_real_xyxy2xywh(monkeypatch):
    monkeypatch.setattr(detection_normalizer, "xyxy2xywh", real_xyxy2xywh)


def frame_of_brightness(brightness, height=FRAME_HEIGHT, width=FRAME_WIDTH):
    """A BGR frame with every pixel set to the same gray value."""
    return np.full((height, width, 3), brightness, dtype=np.uint8)


BLACK_FRAME = frame_of_brightness(0)


def raw_detection(x1, y1, x2, y2, conf, cls):
    return [x1, y1, x2, y2, conf, cls]


def track(x1, y1, x2, y2, track_id, cls, conf):
    return np.array([x1, y1, x2, y2, track_id, cls, conf], dtype=float)


def normalize_raw(rows, current_frame=BLACK_FRAME, previous_frame=NO_PREVIOUS_FRAME, check_shape=False):
    raw_detections = np.array(rows, dtype=float).reshape(-1, 6)
    return normalize_detections(raw_detections, RAW, KEEP_ALL_CLASSES, current_frame, previous_frame, check_shape)


def normalize_tracked(tracks, keep_classes=KEEP_ALL_CLASSES, current_frame=BLACK_FRAME, previous_frame=NO_PREVIOUS_FRAME):
    return normalize_detections(tracks, TRACKED, keep_classes, current_frame, previous_frame)


def classes_of(bbs):
    return [bb[CLS] for bb in bbs]


# --- Raw path ---------------------------------------------------------------


def test_raw_detection_becomes_8_field_bb():
    bbs = normalize_raw([raw_detection(0, 0, 10, 10, conf=0.9, cls=CUP)])

    assert len(bbs) == 1
    assert len(bbs[0]) == 8


def test_raw_detection_gets_track_id_placeholder():
    bbs = normalize_raw([raw_detection(0, 0, 10, 10, conf=0.9, cls=CUP)])

    assert bbs[0][TRACK_ID] == NOT_SET


def test_raw_detection_swaps_conf_and_cls():
    bbs = normalize_raw([raw_detection(0, 0, 10, 10, conf=0.9, cls=CUP)])

    assert bbs[0][CLS] == CUP
    assert bbs[0][CONF] == pytest.approx(0.9)


def test_raw_detection_gets_depth_placeholder():
    bbs = normalize_raw([raw_detection(0, 0, 10, 10, conf=0.9, cls=CUP)])

    assert bbs[0][DEPTH] == NOT_SET


def test_raw_detection_full_bb():
    bbs = normalize_raw([raw_detection(2, 4, 12, 10, conf=0.75, cls=BOTTLE)])

    expected = [7, 7, 10, 6, NOT_SET, BOTTLE, 0.75, NOT_SET]
    assert bbs[0] == pytest.approx(expected)


def test_raw_detections_keep_their_order():
    bbs = normalize_raw([
        raw_detection(0, 0, 10, 10, conf=0.9, cls=CUP),
        raw_detection(0, 0, 10, 10, conf=0.8, cls=BOTTLE),
        raw_detection(0, 0, 10, 10, conf=0.7, cls=HAND),
    ])

    assert classes_of(bbs) == [CUP, BOTTLE, HAND]


def test_raw_path_ignores_keep_classes():
    raw_detections = np.array([raw_detection(0, 0, 10, 10, conf=0.9, cls=BOTTLE)], dtype=float)

    bbs = normalize_detections(raw_detections, RAW, [CUP, HAND], BLACK_FRAME, NO_PREVIOUS_FRAME)

    # Not a bug: keep_classes only drops old tracks at trial start; raw
    # detections are already filtered by class in non_max_suppression.
    assert classes_of(bbs) == [BOTTLE]


# --- Tracker path -----------------------------------------------------------


def test_track_keeps_its_7_fields_then_gets_depth_placeholder():
    bbs = normalize_tracked([track(2, 4, 12, 10, track_id=5, cls=CUP, conf=0.6)])

    expected = [7, 7, 10, 6, 5, CUP, 0.6, NOT_SET]
    assert bbs[0] == pytest.approx(expected)


def test_tracks_keep_their_order():
    bbs = normalize_tracked([
        track(0, 0, 10, 10, track_id=1, cls=CUP, conf=0.9),
        track(0, 0, 10, 10, track_id=2, cls=HAND, conf=0.9),
    ])

    assert [bb[TRACK_ID] for bb in bbs] == [1, 2]


# --- xyxy becomes xywh ------------------------------------------------------


@pytest.mark.parametrize(
    "x1, y1, x2, y2, expected_xywh",
    [
        (0, 0, 10, 10, [5, 5, 10, 10]),
        (2, 4, 12, 10, [7, 7, 10, 6]),
        (5, 5, 5, 5, [5, 5, 0, 0]),  # a zero-size box
        (3, 0, 6, 1, [4.5, 0.5, 3, 1]),  # odd sizes give half-pixel centers
    ],
)
def test_corners_become_center_and_size(x1, y1, x2, y2, expected_xywh):
    bbs = normalize_tracked([track(x1, y1, x2, y2, track_id=1, cls=CUP, conf=0.9)])

    assert bbs[0][:4] == pytest.approx(expected_xywh)


# --- Camera jump: mean frame difference above 30 drops everything -----------


@pytest.mark.parametrize(
    "brightness_change",
    [
        0,  # same frame
        29,
        30,  # the threshold itself still counts as no jump
    ],
)
def test_small_frame_difference_keeps_detections(brightness_change):
    previous_frame = frame_of_brightness(0)
    current_frame = frame_of_brightness(brightness_change)

    bbs = normalize_raw([raw_detection(0, 0, 10, 10, conf=0.9, cls=CUP)], current_frame, previous_frame)

    assert len(bbs) == 1


@pytest.mark.parametrize(
    "brightness_change",
    [
        31,
        255,  # black to white
    ],
)
def test_big_frame_difference_drops_detections(brightness_change):
    previous_frame = frame_of_brightness(0)
    current_frame = frame_of_brightness(brightness_change)

    bbs = normalize_raw([raw_detection(0, 0, 10, 10, conf=0.9, cls=CUP)], current_frame, previous_frame)

    assert bbs == []


def test_small_local_change_is_not_a_camera_jump():
    previous_frame = frame_of_brightness(0)
    current_frame = frame_of_brightness(0)
    current_frame[0] = 255  # one white row of 20: max difference 255, mean only 12.75

    bbs = normalize_raw([raw_detection(0, 0, 10, 10, conf=0.9, cls=CUP)], current_frame, previous_frame)

    assert len(bbs) == 1


def test_camera_jump_drops_tracks_too():
    bbs = normalize_tracked(
        [track(0, 0, 10, 10, track_id=1, cls=CUP, conf=0.9)],
        current_frame=frame_of_brightness(255),
        previous_frame=frame_of_brightness(0),
    )

    assert bbs == []


def test_first_frame_has_no_previous_frame_and_keeps_detections():
    bbs = normalize_raw(
        [raw_detection(0, 0, 10, 10, conf=0.9, cls=CUP)],
        current_frame=frame_of_brightness(255),
        previous_frame=NO_PREVIOUS_FRAME,
    )

    assert len(bbs) == 1


# --- During a trial only target and hand classes remain ---------------------


def test_keep_classes_drops_tracks_of_other_classes():
    tracks = [
        track(0, 0, 10, 10, track_id=1, cls=CUP, conf=0.9),
        track(0, 0, 10, 10, track_id=2, cls=BOTTLE, conf=0.9),
        track(0, 0, 10, 10, track_id=3, cls=HAND, conf=0.9),
    ]

    bbs = normalize_tracked(tracks, keep_classes=[CUP, HAND])

    assert classes_of(bbs) == [CUP, HAND]


def test_no_keep_classes_keeps_every_track():
    tracks = [
        track(0, 0, 10, 10, track_id=1, cls=CUP, conf=0.9),
        track(0, 0, 10, 10, track_id=2, cls=BOTTLE, conf=0.9),
    ]

    bbs = normalize_tracked(tracks, keep_classes=KEEP_ALL_CLASSES)

    assert classes_of(bbs) == [CUP, BOTTLE]


def test_keep_classes_with_no_match_gives_empty_list():
    tracks = [track(0, 0, 10, 10, track_id=1, cls=BOTTLE, conf=0.9)]

    bbs = normalize_tracked(tracks, keep_classes=[CUP, HAND])

    assert bbs == []


# --- Empty input ------------------------------------------------------------


def test_no_raw_detections_gives_empty_list():
    no_detections = np.empty((0, 6))

    bbs = normalize_detections(no_detections, RAW, KEEP_ALL_CLASSES, BLACK_FRAME, NO_PREVIOUS_FRAME)

    assert bbs == []


@pytest.mark.parametrize("no_tracks", [[], np.empty((0, 7))])
def test_no_tracks_gives_empty_list(no_tracks):
    bbs = normalize_detections(no_tracks, TRACKED, [CUP, HAND], BLACK_FRAME, NO_PREVIOUS_FRAME)

    assert bbs == []


def test_flat_empty_raw_array_raises():
    flat_empty_array = np.empty(0)

    # Not a quirk: callers always pass a (0, 6) array when YOLO finds nothing.
    with pytest.raises(np.exceptions.AxisError):
        normalize_detections(flat_empty_array, RAW, KEEP_ALL_CLASSES, BLACK_FRAME, NO_PREVIOUS_FRAME)


# --- Frames of different shape ----------------------------------------------


def test_perceive_skips_the_jump_check_for_frames_of_different_shape():
    # experiment.py `perceive` passes check_shape=True.
    previous_frame = frame_of_brightness(0, height=FRAME_HEIGHT + 1)
    current_frame = frame_of_brightness(255)

    bbs = normalize_raw(
        [raw_detection(0, 0, 10, 10, conf=0.9, cls=CUP)], current_frame, previous_frame, check_shape=True
    )

    assert len(bbs) == 1


def test_frames_of_different_shape_crash_without_check_shape():
    # controller.py `experiment_loop` does not pass check_shape.
    previous_frame = frame_of_brightness(0, height=FRAME_HEIGHT + 1)
    current_frame = frame_of_brightness(0)

    # QUIRK: without check_shape a frame size change crashes in cv2.absdiff
    # instead of being skipped (hans-study-project#70).
    with pytest.raises(cv2.error):
        normalize_raw([raw_detection(0, 0, 10, 10, conf=0.9, cls=CUP)], current_frame, previous_frame)
