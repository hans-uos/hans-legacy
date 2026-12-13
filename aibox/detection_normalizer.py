"""Detection normalizer (C6): tracker or raw detections -> list of 8-field bb.

Moved out of controller.py `experiment_loop` and experiment.py
`ExperimentController.perceive`, which each had an inline copy.

A bb is a numpy array (x_center, y_center, width, height, track_id, cls, conf, depth).
"""

import cv2
import numpy as np
from yolov5.utils.general import xyxy2xywh

# Mean grayscale difference (0-255) between two frames above which the camera
# is taken to have jumped: the detections of that frame are dropped.
BIG_FRAME_CHANGE = 30

# Filled in where a value is not known yet.
TRACK_ID_PLACEHOLDER = -1  # raw detections have no track ID
DEPTH_PLACEHOLDER = -1  # depth is filled in later (C8)

# Columns of a detection in tracker layout (x1, y1, x2, y2, track_id, cls, conf).
BOX_END = 4  # columns 0-3 are the box corners x1, y1, x2, y2
TRACK_ID = 4
CLS = 5
CONF = 6


def normalize_detections(detections, detections_are_tracked, keep_classes, current_frame, previous_frame,
                         check_shape=False):
    """Turn one frame's detections into a list of bb arrays.

    detections: if `detections_are_tracked`, the tracker output, one row
        (x1, y1, x2, y2, track_id, cls, conf) per track. Otherwise a numpy
        array of raw detections, one row (x1, y1, x2, y2, conf, cls) each.
    detections_are_tracked: whether `detections` comes from the tracker.
    keep_classes: only used for tracked detections. If not None, tracks whose
        class is not in it are dropped. If None, all tracks are kept.
    current_frame: the BGR frame the detections belong to.
    previous_frame: the previous BGR frame, or None for the first frame.
    check_shape: if True, frames of different shape are not compared.

    Returns a list of bb (x_center, y_center, width, height, track_id, cls,
    conf, depth) with depth set to DEPTH_PLACEHOLDER. Returns an empty list
    if the camera jumped between `previous_frame` and `current_frame`.
    """
    if detections_are_tracked:
        tracks = detections
        if keep_classes is not None:
            tracks = keep_only_classes(tracks, keep_classes)
    else:
        tracks = raw_detections_to_tracker_layout(detections)

    bbs = []
    for track in tracks:
        bbs.append(track_to_bb(track))

    if camera_jumped(current_frame, previous_frame, check_shape):
        return []
    return bbs


def keep_only_classes(tracks, keep_classes):
    """Return the tracks whose class is in `keep_classes`."""
    kept = []
    for track in tracks:
        if track[CLS] in keep_classes:
            kept.append(track)
    return kept


def raw_detections_to_tracker_layout(raw_detections):
    """(x1, y1, x2, y2, conf, cls) rows -> (x1, y1, x2, y2, track_id, cls, conf) rows."""
    # Insert the track ID column: (x1, y1, x2, y2, track_id, conf, cls)
    tracks = np.insert(raw_detections, TRACK_ID, TRACK_ID_PLACEHOLDER, axis=1)

    # conf and cls are now the wrong way round for tracker layout: swap them
    tracks[:, [CLS, CONF]] = tracks[:, [CONF, CLS]]
    return tracks


def track_to_bb(track):
    """(x1, y1, x2, y2, track_id, cls, conf) -> (x_center, y_center, width, height, track_id, cls, conf, depth)."""
    box_xywh = xyxy2xywh(track[:BOX_END])
    track_id_cls_conf = track[BOX_END:]
    bb_without_depth = np.concatenate((box_xywh, track_id_cls_conf))
    return np.append(bb_without_depth, DEPTH_PLACEHOLDER)


def camera_jumped(current_frame, previous_frame, check_shape):
    """Whether the mean grayscale difference between the frames is above BIG_FRAME_CHANGE."""
    if previous_frame is None:
        return False
    if check_shape and previous_frame.shape != current_frame.shape:
        return False

    current_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
    previous_gray = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY)
    mean_difference = np.mean(cv2.absdiff(current_gray, previous_gray))
    return mean_difference > BIG_FRAME_CHANGE
