"""Characterization tests for C16: trial logic and CSV output of the old flow.

`TaskController.experiment_trial_logic` and `TaskController.save_output_data`
in `aibox/controller.py`. The controller is built from kwargs only (no models,
no stream); the CSV goes to `tmp_path`.
"""

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest

import controller
from controller import TaskController

COLUMNS = ['object_class', 'start_time', 'navigation_time', 'freezing_time',
           'grasping_time', 'end_time', 'key']
CLOCK_START = 1000.0


class FakeBelt:
    def __init__(self):
        self.stop_calls = 0

    def stop_vibration(self):
        self.stop_calls += 1


def fake_bracelet(**overrides):
    """Stands in for BraceletController: only the fields C16 reads and writes."""
    fields = dict(navigation_time='NA', freezing_time='NA', grasping_time='NA',
                  vibrate=False, frozen=True)
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.fixture
def clock(monkeypatch):
    """Give controller its own clock that counts 1000.0, 1001.0, ..."""
    ticks = iter(CLOCK_START + i for i in range(1000))
    monkeypatch.setattr(controller, 'time', SimpleNamespace(time=lambda: next(ticks)))


@pytest.fixture
def make_controller(tmp_path, clock):
    def make(target_objs=('cup', 'bottle'), belt=None, **overrides):
        output_path = tmp_path / 'results' / 'grasping'
        output_path.mkdir(parents=True, exist_ok=True)
        kwargs = dict(
            target_objs=list(target_objs),
            output_data=[],
            output_path=str(output_path) + '/',  # master.py passes a trailing slash
            condition='grasping',
            participant='7',
            belt_controller=belt,
            bracelet_controller=fake_bracelet(),
            # State that experiment_loop sets before the first frame
            obj_index=0,
            ready_for_next_trial=True,
            target_entered=True,
            class_target_obj=-1,
            classes_obj=[41],
            orig_classes_obj=[1, 39, 41],
        )
        kwargs.update(overrides)
        return TaskController(**kwargs)
    return make


def csv_path(tc):
    return Path(tc.output_path) / f'{tc.condition}_participant_{tc.participant}.csv'


def read_csv(tc):
    with open(csv_path(tc), newline='') as f:
        return list(csv.reader(f))


def press(tc, key):
    return tc.experiment_trial_logic(ord(key))


def simulate_frame_after_start(tc, class_id):
    """What experiment_loop does on the first frame after 's' (controller.py ~592)."""
    tc.output_data.append(class_id)
    tc.target_entered = True


# --- start key ---------------------------------------------------------------

def test_s_starts_trial_and_records_start_time(make_controller):
    tc = make_controller()

    result = press(tc, 's')

    assert result is None
    assert tc.output_data == [CLOCK_START]
    assert tc.ready_for_next_trial is False
    assert tc.target_entered is False
    assert tc.bracelet_controller.vibrate is True


def test_s_twice_ignores_the_second_press(make_controller):
    tc = make_controller()
    press(tc, 's')

    result = press(tc, 's')

    assert result is None
    assert tc.output_data == [CLOCK_START]
    assert tc.ready_for_next_trial is False


# --- end keys ----------------------------------------------------------------

@pytest.mark.parametrize('key', ['y', 'n', 'f', 't'])
def test_end_key_ends_trial_with_matching_outcome(make_controller, key):
    tc = make_controller()
    tc.bracelet_controller.navigation_time = 11.0
    tc.bracelet_controller.freezing_time = 12.0
    tc.bracelet_controller.grasping_time = 13.0
    press(tc, 's')

    result = press(tc, key)

    assert result is None
    # start, end time, navigation, freezing, grasping, key
    assert tc.output_data == [CLOCK_START, CLOCK_START + 1, 11.0, 12.0, 13.0, key]


@pytest.mark.parametrize('key', ['y', 'n', 'f', 't'])
def test_end_key_moves_to_next_target(make_controller, key):
    tc = make_controller()
    tc.class_target_obj = 41
    press(tc, 's')

    press(tc, key)

    assert tc.obj_index == 1
    assert tc.ready_for_next_trial is True
    assert tc.class_target_obj == -1


def test_end_key_resets_bracelet_and_detected_classes(make_controller):
    tc = make_controller()
    tc.bracelet_controller.navigation_time = 11.0
    tc.bracelet_controller.freezing_time = 12.0
    tc.bracelet_controller.grasping_time = 13.0
    press(tc, 's')

    press(tc, 'y')

    assert tc.bracelet_controller.navigation_time == 'NA'
    assert tc.bracelet_controller.freezing_time == 'NA'
    assert tc.bracelet_controller.grasping_time == 'NA'
    assert tc.bracelet_controller.frozen is False
    assert tc.classes_obj == [1, 39, 41]


def test_end_key_without_started_trial_is_ignored(make_controller):
    tc = make_controller()

    result = press(tc, 'y')

    assert result is None
    assert tc.output_data == []
    assert tc.obj_index == 0
    assert not csv_path(tc).exists()


def test_end_key_on_last_target_saves_and_breaks(make_controller):
    tc = make_controller(target_objs=['cup'])
    press(tc, 's')

    result = press(tc, 'y')

    assert result == 'break'
    assert tc.obj_index == 0
    assert tc.ready_for_next_trial is False
    assert csv_path(tc).exists()


def test_other_keys_do_nothing(make_controller):
    tc = make_controller()
    press(tc, 's')

    assert tc.experiment_trial_logic(-1) is None  # cv2.waitKey with no key
    assert press(tc, 'x') is None
    assert tc.output_data == [CLOCK_START]


# --- quit key ----------------------------------------------------------------

def test_c_quits_saves_and_stops_belt(make_controller):
    belt = FakeBelt()
    tc = make_controller(belt=belt)
    press(tc, 's')

    result = press(tc, 'c')

    assert result == 'break'
    assert belt.stop_calls == 1
    assert csv_path(tc).exists()


def test_c_without_belt_still_quits(make_controller):
    tc = make_controller(belt=None)

    assert press(tc, 'c') == 'break'


def test_c_mid_trial_writes_no_end_time(make_controller):
    tc = make_controller()
    tc.bracelet_controller.navigation_time = 11.0
    press(tc, 's')

    press(tc, 'c')

    # QUIRK: quitting mid-trial records no end time, so the row is one value short
    # and save_output_data pads it with 'NA' at the end, shifting 'c' left.
    assert tc.output_data == [CLOCK_START, 11.0, 'NA', 'NA', 'c', 'NA', 'NA']


def test_c_between_trials_adds_a_row_without_a_trial(make_controller):
    tc = make_controller()
    press(tc, 's')
    simulate_frame_after_start(tc, 41)
    press(tc, 'y')

    press(tc, 'c')

    # QUIRK: 'c' between trials still appends navigation/freezing/grasping and the
    # key, producing a padded row that belongs to no trial.
    assert tc.output_data[7:] == ['NA', 'NA', 'NA', 'c', 'NA', 'NA', 'NA']


# --- output_data rows --------------------------------------------------------

def test_output_data_has_one_row_per_trial(make_controller):
    tc = make_controller(target_objs=['cup', 'bottle', 'apple'])
    for class_id, key in [(41, 'y'), (39, 'n'), (47, 't')]:
        press(tc, 's')
        simulate_frame_after_start(tc, class_id)
        press(tc, key)

    assert len(tc.output_data) == 3 * len(COLUMNS)
    rows = read_csv(tc)
    assert len(rows) == 1 + 3  # header + one row per trial
    assert [row[-1] for row in rows[1:]] == ['y', 'n', 't']


# --- CSV ---------------------------------------------------------------------

def test_csv_path_uses_condition_and_participant(make_controller, tmp_path):
    tc = make_controller(target_objs=['cup'])
    press(tc, 's')
    press(tc, 'y')

    assert (tmp_path / 'results' / 'grasping' / 'grasping_participant_7.csv').is_file()


def test_csv_path_is_plain_string_concatenation(make_controller, tmp_path):
    tc = make_controller(target_objs=['cup'], output_path=str(tmp_path / 'results' / 'grasping'))
    press(tc, 's')
    press(tc, 'y')

    # QUIRK: output_path is joined by string concatenation, so without a trailing
    # slash the file lands next to the folder with the folder name as prefix.
    assert (tmp_path / 'results' / 'graspinggrasping_participant_7.csv').is_file()


def test_csv_has_seven_named_columns_plus_index(make_controller):
    tc = make_controller(target_objs=['cup'])
    press(tc, 's')
    press(tc, 'y')

    header = read_csv(tc)[0]
    # QUIRK: DataFrame.to_csv writes the pandas index as an unnamed first column.
    assert header == [''] + COLUMNS
    assert read_csv(tc)[1][0] == '0'


def test_csv_row_content_in_real_loop_order(make_controller):
    tc = make_controller(target_objs=['cup'])
    tc.bracelet_controller.navigation_time = 11.5
    tc.bracelet_controller.freezing_time = 12.5
    tc.bracelet_controller.grasping_time = 13.5

    press(tc, 's')                       # start time 1000.0
    simulate_frame_after_start(tc, 41)   # experiment_loop appends the class
    press(tc, 'y')                       # end time 1001.0

    row = dict(zip(COLUMNS, read_csv(tc)[1][1:]))
    # QUIRK: values are appended as start, class, end, nav, freeze, grasp, key but
    # the columns are class, start, nav, freeze, grasp, end, key, so every column
    # except 'key' holds a different variable.
    assert row == {
        'object_class': '1000.0',        # start time
        'start_time': '41',              # object class
        'navigation_time': '1001.0',     # end time
        'freezing_time': '11.5',         # navigation time
        'grasping_time': '12.5',         # freezing time
        'end_time': '13.5',              # grasping time
        'key': 'y',
    }


def test_csv_keeps_na_for_unset_bracelet_times(make_controller):
    tc = make_controller(target_objs=['cup'])
    press(tc, 's')
    simulate_frame_after_start(tc, 41)
    press(tc, 'f')

    assert read_csv(tc)[1][4:7] == ['NA', 'NA', 'NA']


def test_save_output_data_writes_nothing_when_empty(make_controller):
    tc = make_controller()

    tc.save_output_data()

    assert not csv_path(tc).exists()


def test_save_output_data_pads_last_row_with_na(make_controller):
    tc = make_controller(output_data=[1, 2, 3])

    tc.save_output_data()

    assert tc.output_data == [1, 2, 3, 'NA', 'NA', 'NA', 'NA']
    assert read_csv(tc)[1] == ['0', '1', '2', '3', 'NA', 'NA', 'NA', 'NA']


def test_save_output_data_overwrites_existing_file(make_controller):
    tc = make_controller(output_data=[1, 2, 3, 4, 5, 6, 'y'])
    csv_path(tc).write_text('old\n')

    tc.save_output_data()

    # QUIRK: a rerun with the same condition and participant overwrites the
    # earlier session's CSV without warning.
    assert read_csv(tc)[0] == [''] + COLUMNS
