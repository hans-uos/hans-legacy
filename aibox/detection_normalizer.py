"""Detection normalizer (C6): tracker or raw detections -> list of 8-field bb.

Moved unchanged out of controller.py `experiment_loop` and experiment.py
`ExperimentController.perceive`, which each had an inline copy.
"""

import cv2
import numpy as np
from yolov5.utils.general import xyxy2xywh


def normalize_detections(outputs, tracked, keep_classes, im0, prev_frame, check_shape=False):
    """Return a list of bb arrays (x, y, w, h, track_id, cls, conf, depth).

    outputs: tracker output (x, y, x, y, track_id, cls, conf) if `tracked`,
        else a numpy array of raw detections (x, y, x, y, conf, cls).
    keep_classes: only used if `tracked`; if not None, drop tracks whose class
        is not in it.
    prev_frame: previous BGR frame or None; if the mean grayscale difference to
        `im0` is above 30, all detections are dropped.
    check_shape: only compare frames when `prev_frame.shape == im0.shape`.
    """
    if tracked:
        if keep_classes is not None:
            outputs = [output for output in outputs if output[5] in keep_classes]
    else:  # without tracking
        outputs = np.insert(outputs, 4, -1, axis=1)  # insert track_id placeholder --> (x, y, x, y, track_id, conf, cls)
        outputs[:, [5, 6]] = outputs[:, [6, 5]]  # switch cls and conf to match tracker --> (x, y, x, y, track_id, cls, conf)

    # Convert xyxy to xywh
    outputs = [np.concatenate((xyxy2xywh(bb[:4]), bb[4:])) for bb in outputs]  # (x, y, w, h, track_id, cls, conf)

    # Add depth placeholder to outputs
    outputs = [np.append(bb, -1) for bb in outputs]  # (x, y, w, h, track_id, cls, conf, depth)

    # Calculate difference between current and previous frame
    if prev_frame is not None and (not check_shape or prev_frame.shape == im0.shape):
        img_gr_1, img_gr_2 = cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY), cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(img_gr_1, img_gr_2)
        mean_diff = np.mean(diff)
        if mean_diff > 30:  # Big change between frames
            outputs = []

    return outputs
