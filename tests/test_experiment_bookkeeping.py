"""Characterization tests for C14: trial bookkeeping of the new flow.

`ExperimentController` in `aibox/experiment.py`: `start_trial`,
`navigation_step`, `finish_trial`, `log_frame`, `write_row`, `stop_belt`,
`configure_task` and `reset_perception`.

The controller is built from kwargs only: `__init__` loads no models. The
bracelet and the belt are fakes, the clock is a fake whose time the test sets,
and the CSV files go to `tmp_path`. `_run_block`, `run_session` and `setup`
are left to the smoke test.
"""

import csv
from types import SimpleNamespace

import numpy as np
import pytest

import experiment
from bracelet import BraceletController
from experiment import FIELDS, FRAME_FIELDS, OUTCOMES, ExperimentController

TRIAL_START = 1000.0
PARTICIPANT = 7
INTENSITIES = {'bottom': 40, 'top': 45, 'left': 50, 'right': 55}

BOTTLE_CLASS = 39
HAND_CLASS = 80  # hand class 0, shifted by the 80 object classes
HAND_IDS = [80, 81]
NO_TRACK = -1

# bb layout: [x_center, y_center, width, height, track_id, class, confidence, depth]
HAND_BB = np.array([100.0, 200.0, 40.0, 50.0, NO_TRACK, HAND_CLASS, 0.9, 1.25])
BOTTLE_BB = np.array([300.0, 220.0, 60.0, 120.0, NO_TRACK, BOTTLE_CLASS, 0.8, 1.5])
OBSTACLE_POINT = [250.0, 150.0]

FAKE_INTENSITIES = (11, 22, 33, 44, 50)  # what FakeBracelet.get_intensity returns

TACTILE_BLOCK = dict(condition='tactile', first_condition='auditory', block=2,
                     n_blocks=3, block_global=4)
AUDITORY_BLOCK = dict(condition='auditory', first_condition='auditory', block=1,
                      n_blocks=3, block_global=3)
TRIAL_IN_BLOCK = 2
TRIAL_IN_CONDITION = 5
TARGET = 'bottle'


# --- fakes -------------------------------------------------------------------

class SettableClock:
    """Stands in for the `time` module: time() returns whatever `now` is."""

    def __init__(self, now):
        self.now = now

    def time(self):
        return self.now


class FakeBelt:
    """Stands in for pybelt's BeltController: counts stop_vibration calls."""

    def __init__(self):
        self.stop_calls = 0

    def stop_vibration(self):
        self.stop_calls += 1


class BrokenBelt:
    """A belt whose stop_vibration fails, like a belt that lost its connection."""

    def stop_vibration(self):
        raise ConnectionError('belt disconnected')


class FakeBracelet:
    """Stands in for BraceletController: the fields C14 reads, plus a
    navigate_hand that returns a scripted answer and records its calls."""

    def __init__(self):
        self.navigate_answers = []  # (grasped, current_target), one per call
        self.navigate_calls = []
        self.navigation_time = None
        self.freezing_time = 'NA'
        self.grasping_time = 'NA'
        self.prev_hand = None
        self.prev_target = None
        self.obstacle_target = None
        self.roi_min_y = -1
        self.frozen = False
        self.get_intensity_calls = []

    def navigate_hand(self, belt_controller, outputs, target_cls, hand_ids,
                      depth_img, vibration_intensities, metric):
        self.navigate_calls.append(dict(belt_controller=belt_controller, outputs=outputs,
                                        target_cls=target_cls, hand_ids=hand_ids,
                                        depth_img=depth_img,
                                        vibration_intensities=vibration_intensities,
                                        metric=metric))
        return self.navigate_answers.pop(0)

    def get_intensity(self, hand, guide_point, vibration_intensities):
        self.get_intensity_calls.append((hand, guide_point))
        return FAKE_INTENSITIES


# --- fixtures ----------------------------------------------------------------

@pytest.fixture
def clock(monkeypatch):
    fake_clock = SettableClock(TRIAL_START)
    monkeypatch.setattr(experiment, 'time', fake_clock)
    return fake_clock


@pytest.fixture
def belt():
    return FakeBelt()


@pytest.fixture
def make_controller(tmp_path, clock, belt):
    """Build an ExperimentController the way main() does, minus the models."""
    def make(**overrides):
        kwargs = dict(
            belt_controller=belt,
            participant=PARTICIPANT,
            participant_vibration_intensities=INTENSITIES,
            metric=True,
            time_limit=0,
            csv_path=tmp_path / 'trials.csv',
            frames_path=tmp_path / 'frames.csv',
            save_frames=True,
            save_video='none',
        )
        kwargs.update(overrides)
        ec = ExperimentController(**kwargs)
        ec.hand_ids = HAND_IDS  # setup() sets this after loading the hand model
        ec.task = 'grasping'    # configure_task() sets this before each task
        return ec
    return make


@pytest.fixture
def controller(make_controller):
    return make_controller()


@pytest.fixture
def frame_log(controller):
    """What setup() does when the per-frame log is on (no --no_frame_log)."""
    controller.frame_file = open(controller.frames_path, 'w', newline='')
    controller.frame_writer = csv.DictWriter(controller.frame_file, fieldnames=FRAME_FIELDS)
    controller.frame_writer.writeheader()
    yield
    controller.frame_file.close()


# --- helpers -----------------------------------------------------------------

def read_csv(path):
    """(header, rows as {column: value}) of a CSV file."""
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return reader.fieldnames, rows


def read_frame_rows(ec):
    ec.frame_file.flush()
    return read_csv(ec.frames_path)[1]


def start_tactile_trial(ec):
    """start_trial for a tactile trial, with the fake bracelet swapped in."""
    rec = ec.start_trial('tactile')
    ec.bracelet_controller = FakeBracelet()
    return rec


def log_one_frame(ec, rec, outputs=(), tactile=True, block=TACTILE_BLOCK,
                  fps=20.0, instruction=''):
    ec.log_frame(rec, block, TRIAL_IN_CONDITION, TARGET, BOTTLE_CLASS, list(outputs), fps,
                 raw_idx=12, ann_idx='NA', instr=instruction, tactile=tactile)


def navigate_one_frame(ec, rec, outputs=(HAND_BB, BOTTLE_BB)):
    return ec.navigation_step(rec, list(outputs), BOTTLE_CLASS, depth_img=None)


def finish(ec, rec, block=TACTILE_BLOCK, key='y', outcome='success'):
    ec.finish_trial(rec, block, TRIAL_IN_BLOCK, TRIAL_IN_CONDITION, TARGET, key, outcome)


def the_only_trial_row(ec):
    rows = read_csv(ec.csv_path)[1]
    assert len(rows) == 1
    return rows[0]


# --- start_trial -------------------------------------------------------------

def test_start_trial_returns_a_fresh_record(controller, clock):
    rec = controller.start_trial('auditory')

    assert rec == dict(start=TRIAL_START, grasped=False, vib_timer=None, freeze_t=None,
                       n_instr=0, instr='', last_instr=None, instr_times=[],
                       first_instr=None, grasp_instr=None,
                       frames=0, fps=[], hand_frames=0, target_frames=0,
                       obstacle_frames=0, first_obstacle=None,
                       move_back=0, mb_prev=False)


def test_start_trial_auditory_creates_no_bracelet(controller):
    controller.start_trial('auditory')

    assert controller.bracelet_controller is None


def test_start_trial_tactile_creates_a_new_bracelet_with_participant_intensities(controller):
    controller.start_trial('tactile')

    bracelet = controller.bracelet_controller
    assert isinstance(bracelet, BraceletController)
    assert bracelet.vibration_intensities is INTENSITIES
    assert bracelet.vibrate is True


def test_start_trial_tactile_sets_navigation_time_to_none(controller):
    controller.start_trial('tactile')

    # BraceletController starts with 'NA', but navigate_hand only records the
    # navigation onset when it is None (hans-study-project#46). The new flow
    # works around that here.
    assert controller.bracelet_controller.navigation_time is None


def test_start_trial_tactile_replaces_the_bracelet_of_the_previous_trial(controller):
    controller.start_trial('tactile')
    first_bracelet = controller.bracelet_controller

    controller.start_trial('tactile')

    assert controller.bracelet_controller is not first_bracelet


# --- navigation_step: before the grasp ---------------------------------------

def test_navigation_step_calls_navigate_hand_with_the_frame(controller, belt):
    rec = start_tactile_trial(controller)
    bracelet = controller.bracelet_controller
    bracelet.navigate_answers = [(False, BOTTLE_BB)]
    outputs = [HAND_BB, BOTTLE_BB]

    current_target = controller.navigation_step(rec, outputs, BOTTLE_CLASS, depth_img=None)

    assert current_target is BOTTLE_BB
    assert bracelet.navigate_calls == [dict(belt_controller=belt, outputs=outputs,
                                            target_cls=BOTTLE_CLASS, hand_ids=HAND_IDS,
                                            depth_img=None, vibration_intensities=INTENSITIES,
                                            metric=True)]
    assert rec['grasped'] is False
    assert controller._nav_this_frame is True


def test_navigation_step_keeps_calling_navigate_hand_until_grasped(controller):
    rec = start_tactile_trial(controller)
    bracelet = controller.bracelet_controller
    bracelet.navigate_answers = [(False, BOTTLE_BB), (False, BOTTLE_BB), (True, None)]

    for _ in range(3):
        navigate_one_frame(controller, rec)

    assert len(bracelet.navigate_calls) == 3
    assert rec['grasped'] is True


def test_navigation_step_leaves_freeze_time_empty_while_bracelet_has_none(controller):
    rec = start_tactile_trial(controller)
    controller.bracelet_controller.navigate_answers = [(False, BOTTLE_BB)]

    navigate_one_frame(controller, rec)

    assert rec['freeze_t'] is None


def test_navigation_step_copies_freezing_time_only_the_first_time(controller):
    rec = start_tactile_trial(controller)
    bracelet = controller.bracelet_controller
    bracelet.navigate_answers = [(False, BOTTLE_BB), (False, BOTTLE_BB)]

    bracelet.freezing_time = 1003.0
    navigate_one_frame(controller, rec)
    bracelet.freezing_time = 1004.0  # navigate_hand overwrites it (hans-study-project#53)
    navigate_one_frame(controller, rec)

    assert rec['freeze_t'] == 1003.0


# --- navigation_step: after the grasp ----------------------------------------

@pytest.fixture
def grasped_trial(controller, clock):
    """A tactile trial whose last navigate_hand call reported a grasp at t=1005."""
    rec = start_tactile_trial(controller)
    controller.bracelet_controller.navigate_answers = [(True, None)]
    clock.now = 1005.0
    navigate_one_frame(controller, rec)
    return rec


def test_navigation_step_after_grasp_stops_calling_navigate_hand(controller, grasped_trial):
    bracelet = controller.bracelet_controller

    current_target = navigate_one_frame(controller, grasped_trial)

    assert current_target is None
    assert len(bracelet.navigate_calls) == 1
    assert controller._nav_this_frame is False


def test_navigation_step_starts_the_stop_timer_on_the_frame_after_the_grasp(
        controller, clock, grasped_trial):
    assert grasped_trial['vib_timer'] is None  # not on the grasp frame itself

    clock.now = 1005.2
    navigate_one_frame(controller, grasped_trial)

    # QUIRK: the 1.5 s count starts one frame after the grasp, so the belt
    # stops 1.5 s plus one frame time after the grasp signal
    # (hans-study-project#81).
    assert grasped_trial['vib_timer'] == 1005.2


@pytest.mark.parametrize('seconds_after_timer_start, expected_stop_calls, expected_vib_timer', [
    (1.0, 0, 1005.2),
    (1.5, 0, 1005.2),  # strictly more than 1.5 s is needed
    (1.6, 1, -1),
])
def test_navigation_step_stops_the_belt_after_1_5_seconds(
        controller, clock, belt, grasped_trial, seconds_after_timer_start,
        expected_stop_calls, expected_vib_timer):
    clock.now = 1005.2
    navigate_one_frame(controller, grasped_trial)  # starts the timer

    clock.now = 1005.2 + seconds_after_timer_start
    navigate_one_frame(controller, grasped_trial)

    assert belt.stop_calls == expected_stop_calls
    assert grasped_trial['vib_timer'] == expected_vib_timer


def test_navigation_step_stops_the_belt_only_once(controller, clock, belt, grasped_trial):
    clock.now = 1005.2
    navigate_one_frame(controller, grasped_trial)  # starts the timer
    clock.now = 1007.0
    navigate_one_frame(controller, grasped_trial)  # stops the belt

    clock.now = 1010.0
    navigate_one_frame(controller, grasped_trial)

    assert belt.stop_calls == 1
    assert grasped_trial['vib_timer'] == -1


# --- stop_belt ---------------------------------------------------------------

def test_stop_belt_stops_vibration(controller, belt):
    controller.stop_belt()

    assert belt.stop_calls == 1


def test_stop_belt_without_belt_does_nothing(make_controller):
    controller = make_controller(belt_controller=None)

    controller.stop_belt()  # no error


def test_stop_belt_swallows_belt_errors(make_controller):
    controller = make_controller(belt_controller=BrokenBelt())

    controller.stop_belt()  # no error


# --- finish_trial: outcome ---------------------------------------------------

def test_outcome_keys_map_to_outcomes():
    assert OUTCOMES == {'y': 'success', 'n': 'fail', 'f': 'system_fail', 't': 'wrong_target'}


@pytest.mark.parametrize('key, outcome', [
    ('y', 'success'),
    ('n', 'fail'),
    ('f', 'system_fail'),
    ('t', 'wrong_target'),
    ('', 'timeout'),   # what _run_block passes when --time_limit runs out
    ('c', 'aborted'),  # what _run_block passes when the session is aborted mid-trial
])
def test_finish_trial_writes_key_and_outcome(controller, key, outcome):
    rec = controller.start_trial('auditory')

    finish(controller, rec, block=AUDITORY_BLOCK, key=key, outcome=outcome)

    row = the_only_trial_row(controller)
    assert row['outcome_key'] == key
    assert row['outcome'] == outcome


# --- finish_trial: the trial row ---------------------------------------------

def test_finish_trial_writes_header_then_one_row(controller):
    rec = controller.start_trial('auditory')

    finish(controller, rec, block=AUDITORY_BLOCK)

    header, rows = read_csv(controller.csv_path)
    assert header == FIELDS
    assert len(rows) == 1


def test_finish_trial_writes_block_and_timing_columns(controller, clock):
    controller.obstacle_layout = 'L2'
    rec = controller.start_trial('auditory')
    clock.now = TRIAL_START + 4.25

    finish(controller, rec, block=AUDITORY_BLOCK)

    row = the_only_trial_row(controller)
    assert row['participant'] == str(PARTICIPANT)
    assert row['task'] == 'grasping'
    assert row['condition'] == 'auditory'
    assert row['first_condition'] == 'auditory'
    assert row['block'] == '1'
    assert row['n_blocks'] == '3'
    assert row['block_global'] == '3'
    assert row['trial_in_block'] == str(TRIAL_IN_BLOCK)
    assert row['trial_in_condition'] == str(TRIAL_IN_CONDITION)
    assert row['target'] == TARGET
    assert row['obstacle_layout'] == 'L2'
    assert row['start_time'] == '1000.0'
    assert row['end_time'] == '1004.25'
    assert row['duration_s'] == '4.25'


def test_finish_trial_writes_na_for_empty_layout_and_no_video(controller):
    rec = controller.start_trial('auditory')

    finish(controller, rec, block=AUDITORY_BLOCK)

    row = the_only_trial_row(controller)
    assert row['obstacle_layout'] == 'NA'
    assert row['video_raw'] == 'NA'
    assert row['video_annotated'] == 'NA'


def test_finish_trial_writes_video_file_names(controller, tmp_path):
    controller.raw_path = tmp_path / 'videos' / 'grasping_tactile_B2_G04_raw.mp4'
    controller.ann_path = tmp_path / 'videos' / 'grasping_tactile_B2_G04_annotated.mp4'
    rec = controller.start_trial('auditory')

    finish(controller, rec, block=AUDITORY_BLOCK)

    row = the_only_trial_row(controller)
    assert row['video_raw'] == 'grasping_tactile_B2_G04_raw.mp4'
    assert row['video_annotated'] == 'grasping_tactile_B2_G04_annotated.mp4'


def test_finish_trial_auditory_writes_instructions_and_na_for_bracelet_columns(controller):
    rec = controller.start_trial('auditory')
    rec.update(n_instr=3, instr='LUG', instr_times=[0.5, 1.25, 2.0],
               first_instr=0.5, grasp_instr=2.0, frames=4, fps=[10.0, 20.0, 30.0, 40.0],
               hand_frames=2, target_frames=4)

    finish(controller, rec, block=AUDITORY_BLOCK)

    row = the_only_trial_row(controller)
    assert row['num_instructions'] == '3'
    assert row['instructions'] == 'LUG'
    assert row['instr_times_s'] == '0.5;1.25;2.0'
    assert row['first_instr_s'] == '0.5'
    assert row['grasp_instr_s'] == '2.0'
    assert row['n_frames'] == '4'
    assert row['mean_fps'] == '25.0'
    for column in ['navigation_onset_s', 'freezing_onset_s', 'grasp_signal_s', 'grasp_sent',
                   'hand_detect_rate', 'target_detect_rate',
                   'obstacle_frame_rate', 'first_obstacle_s', 'n_move_back']:
        assert row[column] == 'NA', column


def test_finish_trial_auditory_without_instructions_writes_na_times(controller):
    rec = controller.start_trial('auditory')

    finish(controller, rec, block=AUDITORY_BLOCK)

    row = the_only_trial_row(controller)
    assert row['num_instructions'] == '0'
    assert row['instructions'] == ''
    assert row['instr_times_s'] == ''
    assert row['first_instr_s'] == 'NA'
    assert row['grasp_instr_s'] == 'NA'
    assert row['n_frames'] == '0'
    assert row['mean_fps'] == 'NA'


def test_finish_trial_tactile_writes_bracelet_times_relative_to_trial_start(controller):
    rec = start_tactile_trial(controller)
    bracelet = controller.bracelet_controller
    bracelet.navigation_time = TRIAL_START + 0.5
    rec['freeze_t'] = TRIAL_START + 2.25
    bracelet.grasping_time = TRIAL_START + 3.0
    rec.update(frames=4, fps=[20.0] * 4, hand_frames=3, target_frames=2)

    finish(controller, rec)

    row = the_only_trial_row(controller)
    assert row['navigation_onset_s'] == '0.5'
    assert row['freezing_onset_s'] == '2.25'
    assert row['grasp_signal_s'] == '3.0'
    assert row['grasp_sent'] == '1'
    assert row['hand_detect_rate'] == '0.75'
    assert row['target_detect_rate'] == '0.5'
    for column in ['num_instructions', 'instructions', 'instr_times_s',
                   'first_instr_s', 'grasp_instr_s']:
        assert row[column] == 'NA', column


def test_finish_trial_tactile_without_grasp_writes_na_and_grasp_not_sent(controller):
    rec = start_tactile_trial(controller)

    finish(controller, rec, key='n', outcome='fail')

    row = the_only_trial_row(controller)
    assert row['navigation_onset_s'] == 'NA'
    assert row['freezing_onset_s'] == 'NA'
    assert row['grasp_signal_s'] == 'NA'
    assert row['grasp_sent'] == '0'
    assert row['hand_detect_rate'] == 'NA'  # no frames logged
    assert row['target_detect_rate'] == 'NA'


@pytest.mark.parametrize('task', ['grasping', 'multiple_objects'])
def test_finish_trial_tactile_writes_na_obstacle_columns_outside_depth_task(controller, task):
    controller.task = task
    rec = start_tactile_trial(controller)
    rec.update(frames=4, obstacle_frames=2, first_obstacle=1.5, move_back=1)

    finish(controller, rec)

    row = the_only_trial_row(controller)
    assert row['obstacle_frame_rate'] == 'NA'
    assert row['first_obstacle_s'] == 'NA'
    assert row['n_move_back'] == 'NA'


def test_finish_trial_tactile_writes_obstacle_columns_in_depth_task(controller):
    controller.task = 'depth_navigation'
    rec = start_tactile_trial(controller)
    rec.update(frames=4, obstacle_frames=2, first_obstacle=1.5, move_back=1)

    finish(controller, rec)

    row = the_only_trial_row(controller)
    assert row['obstacle_frame_rate'] == '0.5'
    assert row['first_obstacle_s'] == '1.5'
    assert row['n_move_back'] == '1'


def test_finish_trial_stops_belt_and_drops_bracelet(controller, belt):
    rec = start_tactile_trial(controller)

    finish(controller, rec)

    assert belt.stop_calls == 1
    assert controller.bracelet_controller is None


def test_finish_trial_flushes_the_frame_log(controller, frame_log):
    rec = controller.start_trial('auditory')
    log_one_frame(controller, rec, tactile=False, block=AUDITORY_BLOCK)

    finish(controller, rec, block=AUDITORY_BLOCK)

    _, rows = read_csv(controller.frames_path)  # readable without closing the file
    assert len(rows) == 1


# --- write_row ---------------------------------------------------------------

def test_write_row_writes_header_once_and_appends_rows(controller):
    controller.write_row(dict(participant=1, outcome='success'))
    controller.write_row(dict(participant=2, outcome='fail'))

    header, rows = read_csv(controller.csv_path)
    assert header == FIELDS
    assert [row['participant'] for row in rows] == ['1', '2']
    assert [row['outcome'] for row in rows] == ['success', 'fail']


def test_write_row_leaves_missing_columns_empty(controller):
    controller.write_row(dict(participant=1))

    row = the_only_trial_row(controller)
    assert row['outcome'] == ''


def test_write_row_rejects_unknown_columns(controller):
    with pytest.raises(ValueError):
        controller.write_row(dict(not_a_column=1))


# --- log_frame: common columns -----------------------------------------------

def test_log_frame_writes_one_row_with_frame_columns(controller, frame_log):
    rec = controller.start_trial('auditory')

    log_one_frame(controller, rec, tactile=False, block=AUDITORY_BLOCK)

    controller.frame_file.flush()
    header, rows = read_csv(controller.frames_path)
    assert header == FRAME_FIELDS
    assert len(rows) == 1


def test_log_frame_counts_frames_and_collects_fps(controller, frame_log, clock):
    rec = controller.start_trial('auditory')

    clock.now = TRIAL_START + 0.1
    log_one_frame(controller, rec, tactile=False, block=AUDITORY_BLOCK, fps=10.04)
    clock.now = TRIAL_START + 0.2
    log_one_frame(controller, rec, tactile=False, block=AUDITORY_BLOCK, fps=12.0)

    assert rec['frames'] == 2
    assert rec['fps'] == [10.04, 12.0]
    rows = read_frame_rows(controller)
    assert [row['frame'] for row in rows] == ['1', '2']
    assert [row['t_rel_s'] for row in rows] == ['0.1', '0.2']
    assert [row['fps'] for row in rows] == ['10.0', '12.0']


def test_log_frame_auditory_writes_instruction_and_na_for_bracelet_columns(
        controller, frame_log, clock):
    rec = controller.start_trial('auditory')
    clock.now = TRIAL_START + 1.5

    log_one_frame(controller, rec, outputs=[HAND_BB], tactile=False, block=AUDITORY_BLOCK,
                  instruction='L')

    row = read_frame_rows(controller)[0]
    assert row['participant'] == str(PARTICIPANT)
    assert row['task'] == 'grasping'
    assert row['condition'] == 'auditory'
    assert row['block_global'] == '3'
    assert row['trial_in_condition'] == str(TRIAL_IN_CONDITION)
    assert row['target'] == TARGET
    assert row['wall_time'] == '1001.5'
    assert row['raw_video_frame'] == '12'
    assert row['annotated_video_frame'] == 'NA'
    assert row['instruction'] == 'L'
    for column in ['n_dets', 'hand_x', 'target_x', 'frozen', 'grasped', 'obstacle',
                   'move_back', 'int_right']:
        assert row[column] == 'NA', column
    assert rec['hand_frames'] == 0  # detections are only counted for tactile trials


# --- log_frame: tactile ------------------------------------------------------

@pytest.fixture
def tactile_trial(controller, frame_log):
    """A tactile trial with the frame log open and a navigated frame showing
    a hand and the bottle."""
    rec = start_tactile_trial(controller)
    bracelet = controller.bracelet_controller
    bracelet.prev_hand = HAND_BB
    bracelet.prev_target = BOTTLE_BB
    controller._nav_this_frame = True  # as navigation_step sets it before the grasp
    return rec


def test_log_frame_tactile_writes_hand_target_and_intensities(controller, tactile_trial):
    log_one_frame(controller, tactile_trial, outputs=[HAND_BB, BOTTLE_BB])

    row = read_frame_rows(controller)[0]
    assert row['n_dets'] == '2'
    assert [row['hand_x'], row['hand_y'], row['hand_w'], row['hand_h'],
            row['hand_conf'], row['hand_depth']] == ['100.0', '200.0', '40.0', '50.0', '0.9', '1.25']
    assert [row['target_x'], row['target_y'], row['target_w'], row['target_h'],
            row['target_conf'], row['target_depth']] == ['300.0', '220.0', '60.0', '120.0', '0.8', '1.5']
    assert [row['int_right'], row['int_left'], row['int_top'], row['int_bottom']] == \
        ['11', '22', '33', '44']
    assert row['frozen'] == '0'
    assert row['grasped'] == '0'
    assert row['obstacle'] == '0'
    assert row['obstacle_x'] == 'NA'
    assert row['roi_min_y'] == 'NA'
    assert row['move_back'] == '0'


def test_log_frame_tactile_guides_towards_the_target_without_obstacle(controller, tactile_trial):
    log_one_frame(controller, tactile_trial, outputs=[HAND_BB, BOTTLE_BB])

    calls = controller.bracelet_controller.get_intensity_calls
    assert len(calls) == 1
    hand, guide_point = calls[0]
    assert hand is HAND_BB
    assert guide_point is BOTTLE_BB


@pytest.mark.parametrize('outputs, hand_frames, target_frames', [
    ([], 0, 0),
    ([HAND_BB], 1, 0),
    ([BOTTLE_BB], 0, 1),
    ([HAND_BB, BOTTLE_BB], 1, 1),
    ([HAND_BB, HAND_BB, BOTTLE_BB], 1, 1),  # a frame counts once, however many hands
])
def test_log_frame_tactile_counts_frames_with_hand_and_target(
        controller, tactile_trial, outputs, hand_frames, target_frames):
    log_one_frame(controller, tactile_trial, outputs=outputs)

    assert tactile_trial['hand_frames'] == hand_frames
    assert tactile_trial['target_frames'] == target_frames


def test_log_frame_tactile_after_grasp_writes_na_for_hand_target_and_intensities(
        controller, tactile_trial):
    controller._nav_this_frame = False  # navigation_step skips navigate_hand after the grasp
    tactile_trial['grasped'] = True

    log_one_frame(controller, tactile_trial, outputs=[HAND_BB, BOTTLE_BB])

    row = read_frame_rows(controller)[0]
    assert row['hand_x'] == 'NA'
    assert row['target_x'] == 'NA'
    assert row['int_right'] == 'NA'
    assert row['grasped'] == '1'
    assert tactile_trial['hand_frames'] == 1  # detections are still counted


def test_log_frame_tactile_on_grasp_frame_writes_na_intensities(controller, tactile_trial):
    tactile_trial['grasped'] = True  # navigate_hand just reported the grasp

    log_one_frame(controller, tactile_trial, outputs=[HAND_BB, BOTTLE_BB])

    row = read_frame_rows(controller)[0]
    assert row['hand_x'] == '100.0'
    assert row['int_right'] == 'NA'
    assert row['grasped'] == '1'


def test_log_frame_tactile_writes_obstacle_and_guides_towards_it(
        controller, clock, tactile_trial):
    bracelet = controller.bracelet_controller
    bracelet.obstacle_target = OBSTACLE_POINT
    bracelet.roi_min_y = 20.0  # far enough: no move-back
    clock.now = TRIAL_START + 0.75

    log_one_frame(controller, tactile_trial, outputs=[HAND_BB, BOTTLE_BB])

    row = read_frame_rows(controller)[0]
    assert row['obstacle'] == '1'
    assert row['obstacle_x'] == '250.0'
    assert row['obstacle_y'] == '150.0'
    assert row['roi_min_y'] == '20.0'
    assert row['move_back'] == '0'
    assert row['int_right'] == '11'
    calls = bracelet.get_intensity_calls
    assert len(calls) == 1
    _, guide_point = calls[0]
    assert guide_point is OBSTACLE_POINT
    assert tactile_trial['obstacle_frames'] == 1
    assert tactile_trial['first_obstacle'] == 0.75


def test_log_frame_tactile_keeps_the_first_obstacle_time(controller, clock, tactile_trial):
    controller.bracelet_controller.obstacle_target = OBSTACLE_POINT
    controller.bracelet_controller.roi_min_y = 20.0

    clock.now = TRIAL_START + 0.75
    log_one_frame(controller, tactile_trial)
    clock.now = TRIAL_START + 1.0
    log_one_frame(controller, tactile_trial)

    assert tactile_trial['obstacle_frames'] == 2
    assert tactile_trial['first_obstacle'] == 0.75


@pytest.mark.parametrize('roi_min_y, expected_move_back, expected_int_right', [
    (5.0, '1', 'NA'),  # obstacle right above the hand: move back, no guidance
    (5.1, '0', '11'),
])
def test_log_frame_tactile_marks_move_back_when_obstacle_is_close(
        controller, tactile_trial, roi_min_y, expected_move_back, expected_int_right):
    controller.bracelet_controller.obstacle_target = OBSTACLE_POINT
    controller.bracelet_controller.roi_min_y = roi_min_y

    log_one_frame(controller, tactile_trial)

    row = read_frame_rows(controller)[0]
    assert row['move_back'] == expected_move_back
    assert row['int_right'] == expected_int_right


def test_log_frame_tactile_counts_each_move_back_episode_once(controller, tactile_trial):
    bracelet = controller.bracelet_controller
    bracelet.obstacle_target = OBSTACLE_POINT

    for roi_min_y in [3.0, 3.0, 3.0, 20.0, 3.0]:  # move back, free, move back again
        bracelet.roi_min_y = roi_min_y
        log_one_frame(controller, tactile_trial)

    assert tactile_trial['move_back'] == 2
    rows = read_frame_rows(controller)
    assert [row['move_back'] for row in rows] == ['1', '1', '1', '0', '1']


def test_log_frame_tactile_writes_frozen_flag(controller, tactile_trial):
    controller.bracelet_controller.frozen = True

    log_one_frame(controller, tactile_trial)

    assert read_frame_rows(controller)[0]['frozen'] == '1'


def test_log_frame_tactile_writes_na_intensities_when_get_intensity_fails(
        controller, tactile_trial):
    def broken_get_intensity(hand, guide_point, vibration_intensities):
        raise ValueError('bad box')
    controller.bracelet_controller.get_intensity = broken_get_intensity

    log_one_frame(controller, tactile_trial)

    assert read_frame_rows(controller)[0]['int_right'] == 'NA'


# --- log_frame: --no_frame_log -----------------------------------------------
# With --no_frame_log, main() passes save_frames=False and setup() opens no
# frame file, so frame_writer stays None.

def test_log_frame_without_frame_writer_writes_nothing_but_still_counts(make_controller):
    controller = make_controller(save_frames=False)
    assert controller.frame_writer is None  # precondition: no frame log
    rec = start_tactile_trial(controller)

    log_one_frame(controller, rec, outputs=[HAND_BB, BOTTLE_BB])  # no error

    assert rec['frames'] == 1
    assert rec['hand_frames'] == 1


def test_finish_trial_without_frame_writer_still_writes_the_trial_row(make_controller):
    controller = make_controller(save_frames=False)
    assert controller.frame_writer is None  # precondition: no frame log
    rec = controller.start_trial('auditory')

    finish(controller, rec, block=AUDITORY_BLOCK)  # no error

    assert the_only_trial_row(controller)['outcome'] == 'success'


# --- configure_task ----------------------------------------------------------

@pytest.mark.parametrize('task, tracker_on, depth_on', [
    ('grasping', False, False),
    ('multiple_objects', True, False),
    ('depth_navigation', False, True),
])
def test_configure_task_turns_tracker_and_depth_on_per_task(controller, task, tracker_on, depth_on):
    controller.configure_task(task)

    assert controller.task == task
    assert controller.run_object_tracker is tracker_on
    assert controller.run_depth_estimator is depth_on


def test_configure_task_turns_off_what_the_previous_task_turned_on(controller):
    controller.configure_task('multiple_objects')

    controller.configure_task('grasping')

    assert controller.run_object_tracker is False
    assert controller.run_depth_estimator is False


def test_new_controller_has_tracker_and_depth_off(controller):
    assert controller.run_object_tracker is False
    assert controller.run_depth_estimator is False


# --- reset_perception --------------------------------------------------------

def test_reset_perception_clears_previous_frame_outputs_and_depth(controller):
    controller.prev_frame = np.zeros((4, 4, 3))
    controller.prev_outputs = np.array([BOTTLE_BB])
    controller.depth_img = np.ones((4, 4))

    controller.reset_perception()

    assert controller.prev_frame is None
    assert controller.prev_outputs.shape == (0, 8)
    assert controller.depth_img is None


def test_reset_perception_clears_tracks_and_restarts_track_ids(controller):
    inner_tracker = SimpleNamespace(tracks=['track 1', 'track 2'], _next_id=3)
    controller.tracker = SimpleNamespace(tracker=inner_tracker)

    controller.reset_perception()

    assert inner_tracker.tracks == []
    assert inner_tracker._next_id == 1


def test_reset_perception_without_tracker_still_clears_the_previous_frame(controller):
    # setup() loads the tracker; a controller without one must not fail.
    controller.prev_frame = np.zeros((4, 4, 3))

    controller.reset_perception()  # no error

    assert controller.prev_frame is None


def test_reset_perception_leaves_tracker_without_tracks_alone(controller):
    inner_tracker = SimpleNamespace()
    controller.tracker = SimpleNamespace(tracker=inner_tracker)

    controller.reset_perception()

    assert vars(inner_tracker) == {}
