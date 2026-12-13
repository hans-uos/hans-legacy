"""Characterization tests for C13, the navigation state machine.

`BraceletController.navigate_hand` with `depth_img=None`: picks a hand and a
target, then guides, grasps, searches or stops, and sends belt commands.
"""

import numpy as np
import pytest

import bracelet
from bracelet import (
    BeltOrientationType,
    BeltVibrationPattern,
    BeltVibrationTimerOption,
    BraceletController,
)


# ---------------------------------------------------------------- fakes
# FakeBelt is meant to be reused: ticket hans-uos/hans-study-project#21 moves
# it to tests/helpers/.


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
    def method_names(self):
        """The names of the called methods, in call order."""
        names = []
        for method_name, _ in self.calls:
            names.append(method_name)
        return names

    def calls_to(self, method_name):
        """The keyword arguments of every call to `method_name`, in call order."""
        matching_calls = []
        for called_method, kwargs in self.calls:
            if called_method == method_name:
                matching_calls.append(kwargs)
        return matching_calls

    def clear(self):
        self.calls.clear()


class FakeClock:
    """Stands in for `time.time`; set `now` to move the clock."""

    def __init__(self, now):
        self.now = now

    def time(self):
        return self.now


# ------------------------------------------------------------------ helpers

HAND_CLSS = [80, 81]
TARGET_CLS = 39
INTENSITIES = {"right": 70, "left": 40, "top": 60, "bottom": 30}
NOW = 1000.0
SEARCH_REARM_FRAMES = 50


def detection(x, y, w, h, cls, conf=0.9, track_id=-1, depth=-1):
    """One detection in the 8-field layout: [xc, yc, w, h, id, cls, conf, depth]."""
    return np.array([x, y, w, h, track_id, cls, conf, depth], dtype=float)


def hand_at(x, y, w=40, h=40):
    return detection(x, y, w, h, HAND_CLSS[0])


def target_at(x, y, w=200, h=200):
    return detection(x, y, w, h, TARGET_CLS)


# The hand is below-left of the target (image y grows downward), with no
# touch: the angle from hand to target is ≈ 63.4°, so the hand should move up
# and to the right.
GUIDE_HAND = (100, 500, 50, 50)
GUIDE_TARGET = (200, 300, 100, 100)
# Right motor at ≈ 63.4°: (90 − 63.4) / 45 × max right, truncated to int.
RIGHT_AT_63_DEGREES = 41  # max right 70
RIGHT_AT_63_DEGREES_MAX_100 = 59  # max right 100
# Hand center inside the target box.
GRASP_HAND = (300, 300)
GRASP_TARGET = (300, 300)
# Hand touches the target's left edge, but its center is outside.
TOUCH_HAND = (190, 300)
TOUCH_TARGET = (300, 300)


@pytest.fixture
def clock(monkeypatch):
    """Patches `time.time` with a FakeClock set to NOW."""
    fake_clock = FakeClock(NOW)
    monkeypatch.setattr(bracelet.time, "time", fake_clock.time)
    return fake_clock


@pytest.fixture
def controller():
    return BraceletController(vibration_intensities=dict(INTENSITIES))


@pytest.fixture
def belt():
    return FakeBelt()


def navigate(controller, belt, detections):
    return controller.navigate_hand(belt, detections, TARGET_CLS, HAND_CLSS, depth_img=None)


def guide_frame():
    return [hand_at(*GUIDE_HAND), target_at(*GUIDE_TARGET)]


def grasp_frame():
    return [hand_at(*GRASP_HAND), target_at(*GRASP_TARGET)]


def touch_frame():
    return [hand_at(*TOUCH_HAND), target_at(*TOUCH_TARGET)]


def search_frame():
    return [target_at(*GUIDE_TARGET)]


def frames_that_sent_a_search_pulse(controller, belt, frame_count):
    """Runs `frame_count` target-only frames; returns the 1-based frames that pulsed."""
    pulse_frames = []
    for frame_number in range(1, frame_count + 1):
        belt.clear()
        navigate(controller, belt, search_frame())
        if belt.calls_to("send_pulse_command"):
            pulse_frames.append(frame_number)
    return pulse_frames


# -------------------------------------------------------------------- guide


def test_guide_sends_four_vibration_commands(controller, belt, clock):
    navigate(controller, belt, guide_frame())

    assert belt.method_names == ["send_vibration_command"] * 4


def test_guide_sends_one_command_per_motor(controller, belt, clock):
    navigate(controller, belt, guide_frame())

    right, left, top, bottom = belt.calls_to("send_vibration_command")
    assert right["channel_index"] == 0
    assert right["orientation"] == 120
    assert left["channel_index"] == 1
    assert left["orientation"] == 45
    assert top["channel_index"] == 2
    assert top["orientation"] == 90
    assert bottom["channel_index"] == 3
    assert bottom["orientation"] == 60


def test_guide_intensities_follow_the_angle_to_the_target(controller, belt, clock):
    navigate(controller, belt, guide_frame())

    right, left, top, bottom = belt.calls_to("send_vibration_command")
    assert right["intensity"] == RIGHT_AT_63_DEGREES
    assert left["intensity"] == 0
    assert top["intensity"] == INTENSITIES["top"]
    assert bottom["intensity"] == 0


def test_guide_intensities_match_get_intensity(controller, belt, clock):
    hand, target = guide_frame()
    expected_right, expected_left, expected_top, expected_bottom, _ = BraceletController().get_intensity(
        hand, target, INTENSITIES
    )

    navigate(controller, belt, [hand, target])

    right, left, top, bottom = belt.calls_to("send_vibration_command")
    assert right["intensity"] == expected_right
    assert left["intensity"] == expected_left
    assert top["intensity"] == expected_top
    assert bottom["intensity"] == expected_bottom


def test_guide_commands_are_continuous_angle_commands(controller, belt, clock):
    navigate(controller, belt, guide_frame())

    for command in belt.calls_to("send_vibration_command"):
        assert command["pattern"] is BeltVibrationPattern.CONTINUOUS
        assert command["orientation_type"] is BeltOrientationType.ANGLE
        assert command["pattern_iterations"] is None
        assert command["pattern_period"] == 100
        assert command["pattern_start_time"] == 0
        assert command["exclusive_channel"] is False
        assert command["clear_other_channels"] is False


def test_guide_uses_vibration_intensities_argument_over_instance(controller, belt, clock):
    override = {"right": 100, "left": 100, "top": 10, "bottom": 100}

    controller.navigate_hand(
        belt, guide_frame(), TARGET_CLS, HAND_CLSS, depth_img=None, vibration_intensities=override
    )

    right, left, top, bottom = belt.calls_to("send_vibration_command")
    assert right["intensity"] == RIGHT_AT_63_DEGREES_MAX_100
    assert left["intensity"] == 0
    assert top["intensity"] == override["top"]
    assert bottom["intensity"] == 0


def test_guide_returns_not_grasped_with_the_target(controller, belt, clock):
    hand, target = guide_frame()

    grasped, returned_target = navigate(controller, belt, [hand, target])

    assert grasped is False
    assert returned_target is target


def test_guide_remembers_hand_and_target_for_the_next_frame(controller, belt, clock):
    hand, target = guide_frame()

    navigate(controller, belt, [hand, target])

    assert controller.prev_hand is hand
    assert controller.prev_target is target


def test_guide_arms_the_search_pulse(controller, belt, clock):
    navigate(controller, belt, guide_frame())

    assert controller.searching is True


def test_guide_keeps_vibration_on(controller, belt, clock):
    navigate(controller, belt, guide_frame())

    assert controller.vibrate is True


def test_navigation_time_is_never_recorded(controller, belt, clock):
    navigate(controller, belt, guide_frame())

    # QUIRK (#46): navigation_time starts as 'NA' but is checked with
    # `is None`, so the navigation start is never recorded.
    assert controller.navigation_time == "NA"


# -------------------------------------------------------------------- grasp


def test_grasp_stops_then_pulses(controller, belt, clock):
    navigate(controller, belt, grasp_frame())

    assert belt.method_names == ["stop_vibration", "send_pulse_command"]


def test_grasp_pulse_command(controller, belt, clock):
    navigate(controller, belt, grasp_frame())

    (pulse,) = belt.calls_to("send_pulse_command")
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
        timer_option=BeltVibrationTimerOption.RESET_TIMER,
        exclusive_channel=False,
        clear_other_channels=False,
    )


def test_grasp_intensity_is_always_50(belt, clock):
    weak_motors = {"right": 5, "left": 5, "top": 5, "bottom": 5}
    controller = BraceletController(vibration_intensities=weak_motors)

    navigate(controller, belt, grasp_frame())

    # get_intensity's 5th value (depth) is always 50 when depth_img is None
    (pulse,) = belt.calls_to("send_pulse_command")
    assert pulse["intensity"] == 50


def test_grasp_returns_grasped_without_a_target(controller, belt, clock):
    grasped, returned_target = navigate(controller, belt, grasp_frame())

    assert grasped is True
    assert returned_target is None


def test_grasp_turns_vibration_off(controller, belt, clock):
    navigate(controller, belt, grasp_frame())

    assert controller.vibrate is False


def test_grasp_forgets_the_target(controller, belt, clock):
    navigate(controller, belt, grasp_frame())

    assert controller.prev_target is None


def test_grasp_arms_the_search_pulse(controller, belt, clock):
    navigate(controller, belt, grasp_frame())

    assert controller.searching is True


def test_grasp_records_grasping_time(controller, belt, clock):
    navigate(controller, belt, grasp_frame())

    assert controller.grasping_time == NOW


def test_grasp_freezes_the_target_box(controller, belt, clock):
    navigate(controller, belt, grasp_frame())

    assert controller.frozen is True
    assert bool(controller.is_inside) is True  # numpy bool


def test_grasp_disables_vibration_for_the_rest_of_the_session(controller, belt, clock):
    navigate(controller, belt, grasp_frame())
    belt.clear()

    navigate(controller, belt, guide_frame())
    navigate(controller, belt, search_frame())
    navigate(controller, belt, [])

    assert belt.calls == []


def test_grasp_without_belt_returns_the_target(controller, clock):
    hand, target = grasp_frame()

    grasped, returned_target = navigate(controller, None, [hand, target])

    assert grasped is True
    # QUIRK (#50): the reset of prev_target / frozen_target sits inside
    # `if belt_controller and self.vibrate`, so without a belt a grasp
    # returns (True, target) instead of (True, None).
    assert returned_target is target


def test_grasp_without_belt_keeps_the_previous_target(controller, clock):
    hand, target = grasp_frame()

    navigate(controller, None, [hand, target])

    # QUIRK (#50): prev_target is only cleared when a belt is connected.
    assert controller.prev_target is target


def test_grasp_without_belt_keeps_vibration_on(controller, clock):
    navigate(controller, None, grasp_frame())

    # QUIRK (#50): vibrate is only turned off when a belt is connected.
    assert controller.vibrate is True


# ---------------------------------------------------------- touch / freeze


def test_touch_without_center_inside_is_not_a_grasp(controller, belt, clock):
    grasped, _ = navigate(controller, belt, touch_frame())

    assert grasped is False


def test_touch_without_center_inside_keeps_guiding(controller, belt, clock):
    navigate(controller, belt, touch_frame())

    assert belt.method_names == ["send_vibration_command"] * 4


def test_touch_marks_the_hand_as_touching(controller, belt, clock):
    navigate(controller, belt, touch_frame())

    assert bool(controller.is_touched) is True  # numpy bool


def test_touch_freezes_the_target_box(controller, belt, clock):
    navigate(controller, belt, touch_frame())

    assert controller.frozen is True
    assert controller.frozen_x == 300
    assert controller.frozen_y == 300
    assert controller.frozen_w == 200
    assert controller.frozen_h == 200


def test_freezing_time_is_not_set_on_the_first_touch(controller, belt, clock):
    navigate(controller, belt, touch_frame())

    # QUIRK (#52): freezing_time is only written when a frame starts with
    # self.frozen already True, so the first touch leaves it unset.
    assert controller.freezing_time == "NA"


def test_freezing_time_is_set_on_the_second_touching_frame(controller, belt, clock):
    navigate(controller, belt, touch_frame())

    navigate(controller, belt, touch_frame())

    assert controller.freezing_time == NOW


def test_freezing_time_is_overwritten_on_every_frozen_frame(controller, belt, clock):
    navigate(controller, belt, touch_frame())
    navigate(controller, belt, touch_frame())
    clock.now = NOW + 5

    navigate(controller, belt, touch_frame())

    # QUIRK (#53): freezing_time is overwritten on every frozen frame, so it
    # ends as the last frozen frame, not the first touch.
    assert controller.freezing_time == NOW + 5


def test_frozen_target_overwrites_the_detection_in_place(controller, belt, clock):
    navigate(controller, belt, touch_frame())
    occluded_target = target_at(*TOUCH_TARGET, w=150, h=120)

    _, returned_target = navigate(controller, belt, [hand_at(*TOUCH_HAND), occluded_target])

    # QUIRK (#49): frozen_target = target, then frozen_target[:4] = frozenBB
    # writes the frozen box into the caller's detection array; prev_target
    # points to it too.
    assert returned_target is occluded_target
    assert controller.prev_target is occluded_target
    assert list(occluded_target[:4]) == [300, 300, 200, 200]


def test_frozen_box_is_used_for_the_grasp_check(controller, belt, clock):
    navigate(controller, belt, touch_frame())
    # The detected box shrinks so the hand center is outside it, but the
    # frozen 200×200 box still contains the hand center.
    hand_inside_frozen_box = hand_at(250, 300)
    shrunk_target = target_at(320, 300, w=40, h=40)

    grasped, returned_target = navigate(controller, belt, [hand_inside_frozen_box, shrunk_target])

    assert grasped is True
    assert returned_target is None


# ------------------------------------------------------------------- search


def test_search_after_guidance_stops_twice_then_pulses(controller, belt, clock):
    navigate(controller, belt, guide_frame())
    belt.clear()

    navigate(controller, belt, search_frame())

    # one stop from the hand-lost branch, one from the search branch
    assert belt.method_names == ["stop_vibration", "stop_vibration", "send_pulse_command"]


def test_search_pulse_command(controller, belt, clock):
    navigate(controller, belt, guide_frame())
    belt.clear()

    navigate(controller, belt, search_frame())

    (pulse,) = belt.calls_to("send_pulse_command")
    assert pulse == dict(
        channel_index=0,
        orientation_type=BeltOrientationType.ANGLE,
        orientation=60,
        intensity=INTENSITIES["bottom"],
        on_duration_ms=150,
        pulse_period=500,
        pulse_iterations=5,
        series_period=5000,
        series_iterations=1,
        timer_option=BeltVibrationTimerOption.RESET_TIMER,
        exclusive_channel=False,
        clear_other_channels=False,
    )


@pytest.mark.parametrize("bottom_intensity, expected_pulse_intensity", [(5, 20), (19, 20), (20, 20), (75, 75)])
def test_search_pulse_intensity_is_at_least_20(belt, clock, bottom_intensity, expected_pulse_intensity):
    controller = BraceletController(vibration_intensities=dict(INTENSITIES, bottom=bottom_intensity))
    navigate(controller, belt, guide_frame())  # arms the search pulse
    belt.clear()

    navigate(controller, belt, search_frame())

    (pulse,) = belt.calls_to("send_pulse_command")
    assert pulse["intensity"] == expected_pulse_intensity


def test_search_returns_not_grasped_with_the_target(controller, belt, clock):
    target = target_at(*GUIDE_TARGET)

    grasped, returned_target = navigate(controller, belt, [target])

    assert grasped is False
    assert returned_target is target


def test_search_pulses_once_per_cycle(controller, belt, clock):
    navigate(controller, belt, guide_frame())  # arms the search pulse

    pulse_frames = frames_that_sent_a_search_pulse(controller, belt, 3 * SEARCH_REARM_FRAMES + 1)

    assert pulse_frames == [1, 51, 101, 151]


def test_search_timer_counts_target_only_frames(controller, belt, clock):
    navigate(controller, belt, guide_frame())  # arms the search pulse

    frames_that_sent_a_search_pulse(controller, belt, SEARCH_REARM_FRAMES - 1)

    assert controller.timer == SEARCH_REARM_FRAMES - 1
    assert controller.searching is False


def test_search_rearms_after_50_frames(controller, belt, clock):
    navigate(controller, belt, guide_frame())  # arms the search pulse

    frames_that_sent_a_search_pulse(controller, belt, SEARCH_REARM_FRAMES)

    assert controller.timer == 0
    assert controller.searching is True


def test_search_on_a_fresh_controller_waits_50_frames(controller, belt, clock):
    pulse_frames = frames_that_sent_a_search_pulse(controller, belt, SEARCH_REARM_FRAMES + 1)

    # QUIRK (#55): searching starts False, so a fresh controller that only
    # sees the target sends its first search pulse on frame 51, not frame 1.
    assert pulse_frames == [SEARCH_REARM_FRAMES + 1]


# --------------------------------------------------------------------- stop


def test_stop_when_nothing_is_found_returns_not_grasped_without_a_target(controller, belt, clock):
    grasped, returned_target = navigate(controller, belt, [])

    assert grasped is False
    assert returned_target is None


def test_stop_when_nothing_is_found_stops_twice(controller, belt, clock):
    navigate(controller, belt, [])

    # one stop from the hand-lost branch, one from the stop branch
    assert belt.method_names == ["stop_vibration", "stop_vibration"]


def test_stop_resets_the_search_timer(controller, belt, clock):
    navigate(controller, belt, guide_frame())
    frames_that_sent_a_search_pulse(controller, belt, 7)

    navigate(controller, belt, [])

    assert controller.timer == 0


def test_stop_arms_the_search_pulse(controller, belt, clock):
    navigate(controller, belt, [])

    assert controller.searching is True


def test_stop_when_only_the_hand_is_found_returns_not_grasped_without_a_target(controller, belt, clock):
    grasped, returned_target = navigate(controller, belt, [hand_at(*GUIDE_HAND)])

    assert grasped is False
    assert returned_target is None


def test_stop_when_only_the_hand_is_found_stops_once(controller, belt, clock):
    navigate(controller, belt, [hand_at(*GUIDE_HAND)])

    assert belt.method_names == ["stop_vibration"]


def test_detections_of_other_classes_are_ignored(controller, belt, clock):
    other_objects = [detection(100, 100, 50, 50, cls=1), detection(300, 300, 50, 50, cls=41)]

    navigate(controller, belt, other_objects)

    assert controller.prev_hand is None
    assert controller.prev_target is None


# ---------------------------------------------------------------- hand lost


@pytest.mark.parametrize("next_frame", [[], [target_at(*GUIDE_TARGET)]], ids=["nothing", "target-only"])
def test_hand_lost_resets_freeze_and_overlap_state(controller, belt, clock, next_frame):
    # Flush with the target's left edge: both touching and inside (and,
    # since its center is inside, also a grasp).
    hand_flush_with_left_edge = hand_at(220, 300)
    navigate(controller, belt, [hand_flush_with_left_edge, target_at(*TOUCH_TARGET)])

    navigate(controller, belt, next_frame)

    assert controller.frozen is False
    assert controller.is_inside is False
    assert controller.is_touched is False
    assert controller.prev_hand is None


def test_hand_lost_while_touching_keeps_the_previous_target(controller, belt, clock):
    hand, target = touch_frame()
    navigate(controller, belt, [hand, target])

    grasped, returned_target = navigate(controller, belt, [])

    # choose_detection still sees is_touched (the reset comes after it), so
    # the previous target is kept and the search branch runs
    assert grasped is False
    assert returned_target is target
    assert controller.prev_target is target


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
def test_without_belt_every_state_runs(controller, clock, frames, expected_grasped):
    for detections in frames:
        grasped, _ = navigate(controller, None, detections)

    assert grasped is expected_grasped


def test_without_belt_search_still_rearms(controller, clock):
    for _ in range(SEARCH_REARM_FRAMES):
        navigate(controller, None, search_frame())

    assert controller.timer == 0
    assert controller.searching is True
