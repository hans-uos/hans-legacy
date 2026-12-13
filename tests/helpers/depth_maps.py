"""Synthetic depth maps for the obstacle-avoidance code."""

import numpy as np
import pytest


def depth_map_filled_with(value, height=100, width=100):
    """A depth map where every pixel has the same depth."""
    return np.full((height, width), value)


# Depth maps come in two units. `metric=True`: metres, smaller is closer.
# `metric=False`: disparity, larger is closer. Each row gives a hand depth,
# a background behind the hand and a wall in front of it.
DEPTH_UNITS = pytest.mark.parametrize(
    "metric, hand_depth, background_depth, wall_depth",
    [
        (True, 1.0, 2.0, 0.5),
        (False, 100.0, 50.0, 200.0),
    ],
    ids=["metric", "disparity"],
)
