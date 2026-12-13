"""Characterization tests for C13, the navigation state machine.

`BraceletController.navigate_hand` with `depth_img=None`: picks a hand and a
target, then guides, grasps, searches or stops, and sends belt commands.
"""

import numpy as np
import pytest

import bracelet
from bracelet import BraceletController, BeltOrientationType, BeltVibrationPattern


# ---------------------------------------------------------------- fake belt
# Meant to be reused: ticket hans-uos/hans-study-project#21 moves it to
# tests/helpers/.


class FakeBelt:
    """Records every command `navigate_hand` sends to the belt.

    Each call is stored as `(method_name, kwargs)` in `calls`.
    """

    def __init__(self):
        self.calls = []

    def send_vibration_command(self, **kwargs):
        self.calls.append(("send_vibration_command", kwargs))

    def send_pulse_command(self, **kwargs):
        self.calls.append(("send_pulse_command", kwargs))

    def stop_vibration(self, **kwargs):
        self.calls.append(("stop_vibration", kwargs))

    @property
    def names(self):
        """The method names, in call order."""
        return [name for name, _ in self.calls]

    def of(self, name):
        """The kwargs of every call to `name`, in call order."""
        return [kwargs for n, kwargs in self.calls if n == name]

    def clear(self):
        self.calls.clear()


# ------------------------------------------------------------------ helpers

HAND_CLSS = [80, 81]
TARGET_CLS = 39
INTENSITIES = {"right": 70, "left": 40, "top": 60, "bottom": 30}
NOW = 1000.0


def bb(x, y, w, h, cls, conf=0.9, track_id=-1, depth=-1):
    """One detection in the 8-field layout: [xc, yc, w, h, id, cls, conf, depth]."""
    return np.array([x, y, w, h, track_id, cls, conf, depth], dtype=float)


def hand_at(x, y, w=40, h=40):
    return bb(x, y, w, h, HAND_CLSS[0])


def target_at(x, y, w=200, h=200):
    return bb(x, y, w, h, TARGET_CLS)


# Hand far up-left of the target's box: no touch, angle ≈ 63°.
GUIDE_HAND = (100, 500, 50, 50)
GUIDE_TARGET = (200, 300, 100, 100)
# Hand center inside the target box.
GRASP_HAND = (300, 300)
GRASP_TARGET = (300, 300)
# Hand touches the target's left edge, but its center is outside.
TOUCH_HAND = (190, 300)
TOUCH_TARGET = (300, 300)


@pytest.fixture
def clock(monkeypatch):
    """Patches `time.time`; set `clock.now` to move it."""

    class Clock:
        now = NOW

    c = Clock()
    monkeypatch.setattr(bracelet.time, "time", lambda: c.now)
    return c


@pytest.fixture
def ctrl():
    return BraceletController(vibration_intensities=dict(INTENSITIES))


@pytest.fixture
def belt():
    return FakeBelt()


def navigate(ctrl, belt, bboxes):
    return ctrl.navigate_hand(belt, bboxes, TARGET_CLS, HAND_CLSS, depth_img=None)


def guide_frame():
    return [hand_at(*GUIDE_HAND), target_at(*GUIDE_TARGET)]


def grasp_frame():
    return [hand_at(*GRASP_HAND), target_at(*GRASP_TARGET)]


def touch_frame():
    return [hand_at(*TOUCH_HAND), target_at(*TOUCH_TARGET)]


# -------------------------------------------------------------------- guide


def test_guide_sends_four_continuous_commands(ctrl, belt, clock):
    navigate(ctrl, belt, guide_frame())

    assert belt.names == ["send_vibration_command"] * 4
    sent = [(c["channel_index"], c["orientation"], c["intensity"]) for c in belt.of("send_vibration_command")]
    # (channel, angle, intensity): right, left, top, bottom; angle ≈ 63.4°
    assert sent == [(0, 120, 41), (1, 45, 0), (2, 90, 60), (3, 60, 0)]


def test_guide_commands_are_continuous_angle_commands(ctrl, belt, clock):
    navigate(ctrl, belt, guide_frame())

    for c in belt.of("send_vibration_command"):
        assert c["pattern"] is BeltVibrationPattern.CONTINUOUS
        assert c["orientation_type"] is BeltOrientationType.ANGLE
        assert c["pattern_iterations"] is None
        assert c["pattern_period"] == 100
        assert c["pattern_start_time"] == 0
        assert c["exclusive_channel"] is False
        assert c["clear_other_channels"] is False


def test_guide_intensities_match_get_intensity(ctrl, belt, clock):
    hand, target = guide_frame()
    right, left, top, bottom, _ = BraceletController().get_intensity(hand, target, INTENSITIES)

    navigate(ctrl, belt, [hand, target])

    assert [c["intensity"] for c in belt.of("send_vibration_command")] == [right, left, top, bottom]


def test_guide_returns_not_grasped_and_the_target(ctrl, belt, clock):
    hand, target = guide_frame()

    grasped, returned = navigate(ctrl, belt, [hand, target])

    assert grasped is False
    assert returned is target
    assert ctrl.prev_hand is hand
    assert ctrl.prev_target is target
    assert ctrl.searching is True
    assert ctrl.vibrate is True


def test_guide_uses_vibration_intensities_argument_over_instance(ctrl, belt, clock):
    override = {"right": 100, "left": 100, "top": 10, "bottom": 100}

    ctrl.navigate_hand(belt, guide_frame(), TARGET_CLS, HAND_CLSS, None, vibration_intensities=override)

    assert [c["intensity"] for c in belt.of("send_vibration_command")] == [59, 0, 10, 0]


def test_navigation_time_is_never_recorded(ctrl, belt, clock):
    navigate(ctrl, belt, guide_frame())

    # QUIRK: navigation_time starts as 'NA' but is checked with `is None`, so the navigation start is never recorded
    assert ctrl.navigation_time == "NA"


# -------------------------------------------------------------------- grasp


def test_grasp_stops_and_sends_grasp_pulse(ctrl, belt, clock):
    navigate(ctrl, belt, grasp_frame())

    assert belt.names == ["stop_vibration", "send_pulse_command"]
    (pulse,) = belt.of("send_pulse_command")
    assert pulse == dict(
        channel_index=1,
        orientation_type=BeltOrientationType.BINARY_MASK,
        orientation=0b111100,
        intensity=50,
        on_duration_ms=150,
        pulse_period=300,
        pulse_iterations=5,
        series_period=5000,
        series_iterations=1,
        timer_option=bracelet.BeltVibrationTimerOption.RESET_TIMER,
        exclusive_channel=False,
        clear_other_channels=False,
    )


def test_grasp_intensity_is_always_50(belt, clock):
    ctrl = BraceletController(vibration_intensities={"right": 5, "left": 5, "top": 5, "bottom": 5})

    navigate(ctrl, belt, grasp_frame())

    # get_intensity's 5th value (depth) is always 50 when depth_img is None
    assert belt.of("send_pulse_command")[0]["intensity"] == 50


def test_grasp_returns_grasped_and_no_target(ctrl, belt, clock):
    assert navigate(ctrl, belt, grasp_frame()) == (True, None)


def test_grasp_sets_state(ctrl, belt, clock):
    navigate(ctrl, belt, grasp_frame())

    assert ctrl.vibrate is False
    assert ctrl.prev_target is None
    assert ctrl.searching is True
    assert ctrl.grasping_time == NOW
    assert ctrl.frozen is True
    assert bool(ctrl.is_inside) is True  # numpy bool


def test_after_grasp_the_belt_stays_silent(ctrl, belt, clock):
    navigate(ctrl, belt, grasp_frame())
    belt.clear()

    navigate(ctrl, belt, guide_frame())
    navigate(ctrl, belt, [target_at(*GUIDE_TARGET)])
    navigate(ctrl, belt, [])

    # vibrate stays False for the rest of this controller's life
    assert belt.calls == []


def test_grasp_without_belt_returns_the_target(ctrl, clock):
    hand, target = grasp_frame()

    result = navigate(ctrl, None, [hand, target])

    # QUIRK: the reset of prev_target / frozen_target and vibrate sits inside `if belt_controller and self.vibrate`, so without a belt a grasp returns (True, target) instead of (True, None)
    assert result[0] is True
    assert result[1] is target
    assert ctrl.prev_target is target
    assert ctrl.vibrate is True
    assert ctrl.grasping_time == NOW


# ---------------------------------------------------------- touch / freeze


def test_touch_without_center_inside_guides_and_freezes(ctrl, belt, clock):
    grasped, _ = navigate(ctrl, belt, touch_frame())

    assert grasped is False
    assert belt.names == ["send_vibration_command"] * 4
    assert ctrl.frozen is True
    assert bool(ctrl.is_touched) is True  # numpy bool
    assert (ctrl.frozen_x, ctrl.frozen_y, ctrl.frozen_w, ctrl.frozen_h) == (300, 300, 200, 200)


def test_freezing_time_is_set_from_the_frame_after_the_first_touch(ctrl, belt, clock):
    navigate(ctrl, belt, touch_frame())
    # QUIRK: freezing_time is not set on the first touch, only on the next frame with hand and target (when self.frozen is already True)
    assert ctrl.freezing_time == "NA"

    navigate(ctrl, belt, touch_frame())
    assert ctrl.freezing_time == NOW


def test_freezing_time_is_overwritten_on_every_frozen_frame(ctrl, belt, clock):
    navigate(ctrl, belt, touch_frame())
    navigate(ctrl, belt, touch_frame())
    clock.now = NOW + 5

    navigate(ctrl, belt, touch_frame())

    # QUIRK: freezing_time is overwritten on every frozen frame, so it ends as the last frozen frame, not the first touch
    assert ctrl.freezing_time == NOW + 5


def test_frozen_target_overwrites_the_detection_in_place(ctrl, belt, clock):
    navigate(ctrl, belt, touch_frame())
    # Occlusion shrinks the target box on the next frame
    shrunk = target_at(*TOUCH_TARGET, w=150, h=120)

    grasped, returned = navigate(ctrl, belt, [hand_at(*TOUCH_HAND), shrunk])

    assert grasped is False
    # QUIRK: frozen_target = target, then frozen_target[:4] = frozenBB writes the frozen box into the caller's detection array; prev_target points to it too
    assert returned is shrunk
    assert ctrl.prev_target is shrunk
    assert list(shrunk[:4]) == [300, 300, 200, 200]


def test_frozen_box_is_used_for_the_overlap_check(ctrl, belt, clock):
    navigate(ctrl, belt, touch_frame())
    # The detected box shrinks so the hand center would be outside it,
    # but the frozen 200×200 box still contains the hand center.
    hand = hand_at(250, 300)
    shrunk = target_at(320, 300, w=40, h=40)

    assert navigate(ctrl, belt, [hand, shrunk]) == (True, None)


# ------------------------------------------------------------------- search


def search_frame():
    return [target_at(*GUIDE_TARGET)]


def test_search_pulse_after_guidance(ctrl, belt, clock):
    navigate(ctrl, belt, guide_frame())
    belt.clear()

    navigate(ctrl, belt, search_frame())

    # hand-lost stop, then the search stop + pulse
    assert belt.names == ["stop_vibration", "stop_vibration", "send_pulse_command"]
    (pulse,) = belt.of("send_pulse_command")
    assert pulse == dict(
        channel_index=0,
        orientation_type=BeltOrientationType.ANGLE,
        orientation=60,
        intensity=30,
        on_duration_ms=150,
        pulse_period=500,
        pulse_iterations=5,
        series_period=5000,
        series_iterations=1,
        timer_option=bracelet.BeltVibrationTimerOption.RESET_TIMER,
        exclusive_channel=False,
        clear_other_channels=False,
    )


@pytest.mark.parametrize("bottom, expected", [(5, 20), (19, 20), (20, 20), (75, 75)])
def test_search_pulse_intensity_is_at_least_20(belt, clock, bottom, expected):
    ctrl = BraceletController(vibration_intensities=dict(INTENSITIES, bottom=bottom))
    ctrl.searching = True

    navigate(ctrl, belt, search_frame())

    assert belt.of("send_pulse_command")[0]["intensity"] == expected


def test_search_returns_not_grasped_and_the_target(ctrl, belt, clock):
    target = target_at(*GUIDE_TARGET)

    assert navigate(ctrl, belt, [target]) == (False, target)


def test_search_pulses_once_per_cycle_and_rearms_after_50_frames(ctrl, belt, clock):
    ctrl.searching = True
    pulse_frames = []

    for frame in range(1, 152):
        belt.clear()
        navigate(ctrl, belt, search_frame())
        if belt.of("send_pulse_command"):
            pulse_frames.append(frame)

    assert pulse_frames == [1, 51, 101, 151]


def test_search_timer_counts_and_resets_at_50(ctrl, belt, clock):
    ctrl.searching = True

    for _ in range(49):
        navigate(ctrl, belt, search_frame())
    assert (ctrl.timer, ctrl.searching) == (49, False)

    navigate(ctrl, belt, search_frame())
    assert (ctrl.timer, ctrl.searching) == (0, True)


def test_search_on_a_fresh_controller_waits_50_frames(ctrl, belt, clock):
    pulse_frames = []

    for frame in range(1, 52):
        belt.clear()
        navigate(ctrl, belt, search_frame())
        if belt.of("send_pulse_command"):
            pulse_frames.append(frame)

    # QUIRK: searching starts False, so a fresh controller that only sees the target sends its first search pulse on frame 51, not frame 1
    assert pulse_frames == [51]


# --------------------------------------------------------------------- stop


def test_stop_when_nothing_is_found(ctrl, belt, clock):
    ctrl.timer = 7
    ctrl.searching = False

    result = navigate(ctrl, belt, [])

    assert result == (False, None)
    # one stop from the hand-lost branch, one from the stop branch
    assert belt.names == ["stop_vibration", "stop_vibration"]
    assert ctrl.timer == 0
    assert ctrl.searching is True


def test_stop_when_only_the_hand_is_found(ctrl, belt, clock):
    ctrl.timer = 7

    result = navigate(ctrl, belt, [hand_at(*GUIDE_HAND)])

    assert result == (False, None)
    assert belt.names == ["stop_vibration"]
    assert ctrl.timer == 0
    assert ctrl.searching is True


def test_detections_of_other_classes_are_ignored(ctrl, belt, clock):
    result = navigate(ctrl, belt, [bb(100, 100, 50, 50, cls=1), bb(300, 300, 50, 50, cls=41)])

    assert result == (False, None)
    assert ctrl.prev_hand is None
    assert ctrl.prev_target is None


# ---------------------------------------------------------------- hand lost


@pytest.mark.parametrize("bboxes", [[], [target_at(*GUIDE_TARGET)]], ids=["nothing", "target-only"])
def test_hand_lost_resets_freeze_and_overlap_state(ctrl, belt, clock, bboxes):
    navigate(ctrl, belt, touch_frame())
    assert ctrl.frozen and ctrl.is_touched
    ctrl.is_inside = True

    navigate(ctrl, belt, bboxes)

    assert ctrl.frozen is False
    assert ctrl.is_inside is False
    assert ctrl.is_touched is False
    assert ctrl.prev_hand is None


def test_hand_lost_while_touching_keeps_the_previous_target(ctrl, belt, clock):
    hand, target = touch_frame()
    navigate(ctrl, belt, [hand, target])

    result = navigate(ctrl, belt, [])

    # choose_detection still sees is_touched (the reset comes after it), so
    # the previous target is kept and the search branch runs
    assert result == (False, target)
    assert ctrl.prev_target is target


# ------------------------------------------------------------------ no belt


@pytest.mark.parametrize(
    "frames, expected_grasped",
    [
        ([guide_frame()], False),
        ([grasp_frame()], True),
        ([touch_frame(), touch_frame()], False),
        ([guide_frame(), search_frame()], False),
        ([[]], False),
        ([[hand_at(*GUIDE_HAND)]], False),
    ],
    ids=["guide", "grasp", "frozen", "search", "stop", "hand-only"],
)
def test_without_belt_every_state_runs(ctrl, clock, frames, expected_grasped):
    for bboxes in frames:
        grasped, _ = navigate(ctrl, None, bboxes)

    assert grasped is expected_grasped


def test_without_belt_search_still_counts_frames(ctrl, clock):
    for _ in range(50):
        navigate(ctrl, None, search_frame())

    assert (ctrl.timer, ctrl.searching) == (0, True)
