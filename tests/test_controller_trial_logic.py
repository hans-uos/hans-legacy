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
UNNAMED_INDEX_COLUMN = ''  # header pandas writes for its index column

CLOCK_START = 1000.0
NOT_SET = 'NA'  # what BraceletController holds in a time field before it is set

CUP_CLASS = 41
BOTTLE_CLASS = 39
APPLE_CLASS = 47
ALL_OBJECT_CLASSES = [1, BOTTLE_CLASS, CUP_CLASS]
NO_TARGET_CLASS = -1

NAVIGATION_TIME = 11.0
FREEZING_TIME = 12.0
GRASPING_TIME = 13.0

NO_KEY_PRESSED = -1  # what cv2.waitKey returns when no key was pressed
END_KEYS = ['y', 'n', 'f', 't']


class CountingClock:
    """Stands in for the `time` module: each call to time() is one second later."""

    def __init__(self, start):
        self.now = start - 1

    def time(self):
        self.now += 1
        return self.now


class FakeBelt:
    """Stands in for pybelt's BeltController: counts stop_vibration calls."""

    def __init__(self):
        self.stop_calls = 0

    def stop_vibration(self):
        self.stop_calls += 1


def fake_bracelet():
    """Stands in for BraceletController: only the fields C16 reads and writes."""
    return SimpleNamespace(navigation_time=NOT_SET, freezing_time=NOT_SET,
                           grasping_time=NOT_SET, vibrate=False, frozen=True)


@pytest.fixture
def clock(monkeypatch):
    monkeypatch.setattr(controller, 'time', CountingClock(CLOCK_START))


@pytest.fixture
def make_controller(tmp_path, clock):
    def make(target_objs=('cup', 'bottle'), belt=None, **overrides):
        output_folder = tmp_path / 'results' / 'grasping'
        output_folder.mkdir(parents=True, exist_ok=True)
        kwargs = dict(
            target_objs=list(target_objs),
            output_data=[],
            output_path=str(output_folder) + '/',  # master.py passes a trailing slash
            condition='grasping',
            participant='7',
            belt_controller=belt,
            bracelet_controller=fake_bracelet(),
            # State that experiment_loop sets before the first frame
            obj_index=0,
            ready_for_next_trial=True,
            target_entered=True,
            class_target_obj=NO_TARGET_CLASS,
            classes_obj=[CUP_CLASS],
            orig_classes_obj=ALL_OBJECT_CLASSES,
        )
        kwargs.update(overrides)
        return TaskController(**kwargs)
    return make


# --- helpers -----------------------------------------------------------------

def press(tc, key):
    return tc.experiment_trial_logic(ord(key))


def set_bracelet_times(tc, navigation=NAVIGATION_TIME, freezing=FREEZING_TIME,
                       grasping=GRASPING_TIME):
    """Set the times BraceletController records during a trial."""
    tc.bracelet_controller.navigation_time = navigation
    tc.bracelet_controller.freezing_time = freezing
    tc.bracelet_controller.grasping_time = grasping


def simulate_frame_after_start(tc, class_id):
    """What the `if not self.target_entered:` block in `experiment_loop` does
    on the first frame after 's' (automatic target entry)."""
    tc.output_data.append(class_id)
    tc.target_entered = True


def run_trial(tc, class_id, outcome_key):
    """One full trial as the real loop sees it: start, first frame, end key."""
    press(tc, 's')
    simulate_frame_after_start(tc, class_id)
    return press(tc, outcome_key)


def csv_path(tc):
    return Path(tc.output_path) / f'{tc.condition}_participant_{tc.participant}.csv'


def read_csv_lines(tc):
    with open(csv_path(tc), newline='') as f:
        return list(csv.reader(f))


def csv_header(tc):
    return read_csv_lines(tc)[0]


def first_data_row(tc):
    """The first CSV row after the header, as {column name: value}."""
    header, first_row = read_csv_lines(tc)[:2]
    return dict(zip(header, first_row))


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

@pytest.mark.parametrize('key', END_KEYS)
def test_end_key_ends_trial_with_matching_outcome(make_controller, key):
    tc = make_controller()
    set_bracelet_times(tc)
    press(tc, 's')
    end_time = CLOCK_START + 1

    result = press(tc, key)

    assert result is None
    assert tc.output_data == [CLOCK_START, end_time,
                              NAVIGATION_TIME, FREEZING_TIME, GRASPING_TIME, key]


@pytest.mark.parametrize('key', END_KEYS)
def test_end_key_moves_to_next_target(make_controller, key):
    tc = make_controller()
    tc.class_target_obj = CUP_CLASS
    press(tc, 's')

    press(tc, key)

    assert tc.obj_index == 1
    assert tc.ready_for_next_trial is True
    assert tc.class_target_obj == NO_TARGET_CLASS


def test_end_key_resets_bracelet_times_and_freeze(make_controller):
    tc = make_controller()
    set_bracelet_times(tc)
    press(tc, 's')

    press(tc, 'y')

    assert tc.bracelet_controller.navigation_time == NOT_SET
    assert tc.bracelet_controller.freezing_time == NOT_SET
    assert tc.bracelet_controller.grasping_time == NOT_SET
    assert tc.bracelet_controller.frozen is False


def test_end_key_restores_all_object_classes(make_controller):
    tc = make_controller()
    press(tc, 's')

    press(tc, 'y')

    assert tc.classes_obj == ALL_OBJECT_CLASSES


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


@pytest.mark.parametrize('key_code', [NO_KEY_PRESSED, ord('x')], ids=['no key', 'x'])
def test_unknown_key_during_trial_changes_nothing(make_controller, key_code):
    tc = make_controller()
    press(tc, 's')

    result = tc.experiment_trial_logic(key_code)

    assert result is None
    assert tc.output_data == [CLOCK_START]
    assert tc.ready_for_next_trial is False


# --- quit key ----------------------------------------------------------------

def test_c_quits_saves_and_stops_belt(make_controller):
    belt = FakeBelt()
    tc = make_controller(belt=belt)
    press(tc, 's')

    result = press(tc, 'c')

    assert result == 'break'
    assert belt.stop_calls == 1
    assert csv_path(tc).exists()


def test_c_without_belt_still_quits_and_saves(make_controller):
    tc = make_controller(belt=None)

    result = press(tc, 'c')

    assert result == 'break'
    assert csv_path(tc).exists()


def test_c_mid_trial_writes_no_end_time(make_controller):
    tc = make_controller()
    set_bracelet_times(tc, navigation=NAVIGATION_TIME, freezing=NOT_SET, grasping=NOT_SET)
    press(tc, 's')
    simulate_frame_after_start(tc, CUP_CLASS)

    press(tc, 'c')

    # QUIRK (#38): quitting mid-trial records no end time, so the row has six
    # values; save_output_data pads it with one 'NA' at the end, so 'c' lands
    # in the end_time slot and the key slot gets 'NA'.
    assert tc.output_data == [CLOCK_START, CUP_CLASS, NAVIGATION_TIME,
                              NOT_SET, NOT_SET, 'c', 'NA']


def test_c_between_trials_adds_a_row_without_a_trial(make_controller):
    tc = make_controller()
    run_trial(tc, CUP_CLASS, 'y')

    press(tc, 'c')

    quit_row = tc.output_data[len(COLUMNS):]
    # QUIRK (#40): 'c' between trials still appends navigation, freezing and
    # grasping time and the key, producing a padded row that belongs to no trial.
    assert quit_row == [NOT_SET, NOT_SET, NOT_SET, 'c', 'NA', 'NA', 'NA']


# --- output_data rows --------------------------------------------------------

def test_output_data_has_one_row_per_trial(make_controller):
    tc = make_controller(target_objs=['cup', 'bottle', 'apple'])

    run_trial(tc, CUP_CLASS, 'y')
    run_trial(tc, BOTTLE_CLASS, 'n')
    run_trial(tc, APPLE_CLASS, 't')

    rows_in_output_data, leftover_values = divmod(len(tc.output_data), len(COLUMNS))
    assert rows_in_output_data == 3
    assert leftover_values == 0


# --- CSV ---------------------------------------------------------------------

def test_csv_has_one_line_per_trial_with_its_outcome_key(make_controller):
    tc = make_controller(target_objs=['cup', 'bottle', 'apple'])

    run_trial(tc, CUP_CLASS, 'y')
    run_trial(tc, BOTTLE_CLASS, 'n')
    run_trial(tc, APPLE_CLASS, 't')

    header, *data_rows = read_csv_lines(tc)
    key_column = header.index('key')
    outcome_keys = [row[key_column] for row in data_rows]
    assert outcome_keys == ['y', 'n', 't']


def test_csv_path_uses_condition_and_participant(make_controller, tmp_path):
    tc = make_controller(target_objs=['cup'])

    run_trial(tc, CUP_CLASS, 'y')

    expected_file = tmp_path / 'results' / 'grasping' / 'grasping_participant_7.csv'
    assert expected_file.is_file()


def test_csv_path_is_plain_string_concatenation(make_controller, tmp_path):
    folder_without_slash = str(tmp_path / 'results' / 'grasping')
    tc = make_controller(target_objs=['cup'], output_path=folder_without_slash)

    run_trial(tc, CUP_CLASS, 'y')

    # QUIRK (#42): output_path is joined by string concatenation, so without a
    # trailing slash the file lands next to the folder, with the folder name as prefix.
    misplaced_file = tmp_path / 'results' / 'graspinggrasping_participant_7.csv'
    assert misplaced_file.is_file()


def test_csv_has_seven_named_columns_plus_index(make_controller):
    tc = make_controller(target_objs=['cup'])

    run_trial(tc, CUP_CLASS, 'y')

    # QUIRK (#44): DataFrame.to_csv writes the pandas index as an unnamed first column.
    assert csv_header(tc) == [UNNAMED_INDEX_COLUMN] + COLUMNS
    assert first_data_row(tc)[UNNAMED_INDEX_COLUMN] == '0'


def test_csv_row_content_in_real_loop_order(make_controller):
    tc = make_controller(target_objs=['cup'])
    set_bracelet_times(tc, navigation=11.5, freezing=12.5, grasping=13.5)
    end_time = CLOCK_START + 1

    run_trial(tc, CUP_CLASS, 'y')

    row = first_data_row(tc)
    # QUIRK (#37): values are appended as start, class, end, navigation, freezing,
    # grasping, key, but the columns are class, start, navigation, freezing,
    # grasping, end, key. So every column except 'key' holds a different variable.
    assert row['object_class'] == str(CLOCK_START)   # start time
    assert row['start_time'] == str(CUP_CLASS)       # object class
    assert row['navigation_time'] == str(end_time)   # end time
    assert row['freezing_time'] == '11.5'            # navigation time
    assert row['grasping_time'] == '12.5'            # freezing time
    assert row['end_time'] == '13.5'                 # grasping time
    assert row['key'] == 'y'


def test_csv_keeps_na_for_unset_bracelet_times(make_controller):
    tc = make_controller(target_objs=['cup'])

    run_trial(tc, CUP_CLASS, 'f')

    row = first_data_row(tc)
    # Shifted by #37: navigation, freezing and grasping time sit in these columns.
    assert row['freezing_time'] == NOT_SET
    assert row['grasping_time'] == NOT_SET
    assert row['end_time'] == NOT_SET


def test_save_output_data_writes_nothing_when_empty(make_controller):
    tc = make_controller()

    tc.save_output_data()

    assert not csv_path(tc).exists()


def test_save_output_data_pads_last_row_with_na(make_controller):
    tc = make_controller(output_data=[1, 2, 3])

    tc.save_output_data()

    assert tc.output_data == [1, 2, 3, 'NA', 'NA', 'NA', 'NA']
    row = first_data_row(tc)
    filled_columns = ['object_class', 'start_time', 'navigation_time']
    padded_columns = ['freezing_time', 'grasping_time', 'end_time', 'key']
    assert [row[column] for column in filled_columns] == ['1', '2', '3']
    assert [row[column] for column in padded_columns] == ['NA', 'NA', 'NA', 'NA']


def test_save_output_data_overwrites_existing_file(make_controller):
    tc = make_controller(output_data=[1, 2, 3, 4, 5, 6, 'y'])
    csv_path(tc).write_text('old\n')

    tc.save_output_data()

    # QUIRK (#47): a rerun with the same condition and participant overwrites the
    # earlier session's CSV without warning.
    assert csv_header(tc) == [UNNAMED_INDEX_COLUMN] + COLUMNS
