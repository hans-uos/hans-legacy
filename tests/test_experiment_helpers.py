"""Characterization tests for the pure helpers of C14, and calibration loading (C1, C18).

From `aibox/experiment.py`: `build_plan`, `parse_cond`, `get_orders`,
`str2bool`, `decode_key`, `bb_values`, `point_xy`, `load_calibration`.

From `aibox/master.py`: its own copy of `str2bool`, and the calibration
loading in its `__main__` block. That block is a script, not a function, so
the tests run the whole file with `runpy` and replace the slow parts
(`controller.TaskController`, `controller.close_app`) with fakes.

The calibration file (C18) is written by `aibox/paradigm/1. bracelet_calibration.py`:
`results/calibration/calibration_participant_<p>.json` holding
`{"bottom": ..., "top": ..., "left": ..., "right": ...}`. Both loaders read it
relative to the current working directory, so the tests `chdir` to `tmp_path`.
"""

import argparse
import json
import random
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

import controller
import experiment
import master
from experiment import (
    bb_values,
    build_plan,
    decode_key,
    get_orders,
    load_calibration,
    parse_cond,
    point_xy,
)

MASTER_SCRIPT = Path(master.__file__)

TASK_ORDER = ["grasping", "multiple_objects", "depth_navigation"]
GRASPING_TARGETS = ["bottle", "bicycle", "potted plant", "bowl", "cup"]

BASELINE_INTENSITIES = {"bottom": 50, "top": 50, "left": 50, "right": 50}
PARTICIPANT_CALIBRATION = {"bottom": 35, "top": 60, "left": 45, "right": 80}

NO_KEY_PRESSED = -1  # what cv2.waitKey returns when no key was pressed
NOT_AVAILABLE = "NA"


# --- Helpers -----------------------------------------------------------------


def all_tactile_first():
    return {task: "tactile" for task in TASK_ORDER}


def blocks_of(plan, task_name):
    for task, blocks in plan:
        if task == task_name:
            return blocks
    raise KeyError(task_name)


def targets_in_order(blocks, condition):
    targets = []
    for block in blocks:
        if block["condition"] == condition:
            targets.extend(target for _trial_number, target in block["trials"])
    return targets


def trial_numbers_in_order(blocks, condition):
    trial_numbers = []
    for block in blocks:
        if block["condition"] == condition:
            trial_numbers.extend(number for number, _target in block["trials"])
    return trial_numbers


def all_blocks(plan):
    """Every block of every task, in plan order."""
    blocks_of_all_tasks = []
    for _task, blocks in plan:
        blocks_of_all_tasks.extend(blocks)
    return blocks_of_all_tasks


class ScriptedInput:
    """Stands in for `input`: returns the given answers in order and records each prompt."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def __call__(self, prompt=""):
        self.prompts.append(prompt)
        return self.answers.pop(0)


def write_calibration_file(folder, participant, intensities):
    calibration_folder = folder / "results" / "calibration"
    calibration_folder.mkdir(parents=True)
    path = calibration_folder / f"calibration_participant_{participant}.json"
    path.write_text(json.dumps(intensities))
    return path


class FakeTaskController:
    """Stands in for `controller.TaskController`: keeps the kwargs, run() does nothing."""

    last_kwargs = None

    def __init__(self, **kwargs):
        FakeTaskController.last_kwargs = kwargs

    def run(self):
        pass


def run_master_script(monkeypatch, participant):
    """Run master.py as `python master.py -p <participant> -c grasping --mock_navigate`.

    Returns the intensities master.py handed to the TaskController.
    """
    FakeTaskController.last_kwargs = None
    monkeypatch.setattr(controller, "TaskController", FakeTaskController)
    monkeypatch.setattr(controller, "close_app", lambda belt_controller: None)
    monkeypatch.setattr(
        "sys.argv",
        ["master.py", "-p", str(participant), "-c", "grasping", "--mock_navigate"],
    )
    monkeypatch.setattr(sys, "path", list(sys.path))  # master.py appends to sys.path
    runpy.run_path(str(MASTER_SCRIPT), run_name="__main__")
    return FakeTaskController.last_kwargs["participant_vibration_intensities"]


# --- build_plan --------------------------------------------------------------


def test_build_plan_runs_tasks_in_fixed_order():
    plan = build_plan(trials=4, block_size=2, orders=all_tactile_first(),
                      shuffle=False, rng=random.Random(0))

    task_names = [task for task, _blocks in plan]

    assert task_names == TASK_ORDER


@pytest.mark.parametrize(
    "trials, block_size, expected_blocks_per_condition, expected_block_sizes",
    [
        (4, 2, 2, [2, 2]),
        (5, 2, 3, [2, 2, 1]),  # the last block takes what is left
        (3, 5, 1, [3]),  # block_size larger than trials: one short block
        (6, 1, 6, [1, 1, 1, 1, 1, 1]),
    ],
)
def test_build_plan_splits_trials_into_blocks(trials, block_size,
                                              expected_blocks_per_condition,
                                              expected_block_sizes):
    plan = build_plan(trials, block_size, all_tactile_first(), shuffle=False,
                      rng=random.Random(0))

    for _task, blocks in plan:
        tactile_blocks = [block for block in blocks if block["condition"] == "tactile"]
        assert len(blocks) == 2 * expected_blocks_per_condition
        assert [len(block["trials"]) for block in tactile_blocks] == expected_block_sizes
        assert all(block["n_blocks"] == expected_blocks_per_condition for block in blocks)


def test_build_plan_gives_every_condition_all_trials():
    plan = build_plan(trials=5, block_size=2, orders=all_tactile_first(),
                      shuffle=False, rng=random.Random(0))

    for _task, blocks in plan:
        for condition in ("auditory", "tactile"):
            assert trial_numbers_in_order(blocks, condition) == [1, 2, 3, 4, 5]


@pytest.mark.parametrize(
    "first_condition, expected_conditions",
    [
        ("auditory", ["auditory", "tactile", "auditory", "tactile"]),
        ("tactile", ["tactile", "auditory", "tactile", "auditory"]),
    ],
)
def test_build_plan_alternates_conditions_starting_with_first(first_condition,
                                                              expected_conditions):
    orders = {task: first_condition for task in TASK_ORDER}

    plan = build_plan(trials=4, block_size=2, orders=orders, shuffle=False,
                      rng=random.Random(0))

    for _task, blocks in plan:
        assert [block["condition"] for block in blocks] == expected_conditions
        assert all(block["first_condition"] == first_condition for block in blocks)


def test_build_plan_maps_orders_string_to_first_condition_per_task():
    orders = get_orders("ATA")

    plan = build_plan(trials=2, block_size=2, orders=orders, shuffle=False,
                      rng=random.Random(0))

    first_conditions = [blocks[0]["condition"] for _task, blocks in plan]
    assert first_conditions == ["auditory", "tactile", "auditory"]


def test_build_plan_numbers_blocks_within_task_and_globally():
    plan = build_plan(trials=4, block_size=2, orders=all_tactile_first(),
                      shuffle=False, rng=random.Random(0))

    block_numbers = [block["block"] for block in all_blocks(plan)]
    global_numbers = [block["block_global"] for block in all_blocks(plan)]

    assert block_numbers == [1, 1, 2, 2] * 3
    assert global_numbers == list(range(1, 13))


def test_build_plan_without_shuffle_cycles_through_task_targets():
    plan = build_plan(trials=7, block_size=7, orders=all_tactile_first(),
                      shuffle=False, rng=random.Random(0))

    grasping_targets = targets_in_order(blocks_of(plan, "grasping"), "tactile")
    multiple_objects_targets = targets_in_order(blocks_of(plan, "multiple_objects"), "tactile")

    assert grasping_targets == GRASPING_TARGETS + ["bottle", "bicycle"]
    assert multiple_objects_targets == ["bottle"] * 7


def test_build_plan_with_shuffle_keeps_the_same_targets_in_new_order():
    plan = build_plan(trials=10, block_size=5, orders=all_tactile_first(),
                      shuffle=True, rng=random.Random(1))

    grasping_targets = targets_in_order(blocks_of(plan, "grasping"), "tactile")

    assert sorted(grasping_targets) == sorted(GRASPING_TARGETS * 2)
    assert grasping_targets != GRASPING_TARGETS * 2


def test_build_plan_with_same_seed_gives_same_plan():
    first_plan = build_plan(10, 5, all_tactile_first(), shuffle=True, rng=random.Random(42))
    second_plan = build_plan(10, 5, all_tactile_first(), shuffle=True, rng=random.Random(42))

    assert first_plan == second_plan


def test_build_plan_gives_both_conditions_the_same_targets():
    plan = build_plan(trials=10, block_size=5, orders=all_tactile_first(),
                      shuffle=True, rng=random.Random(3))

    grasping_blocks = blocks_of(plan, "grasping")

    assert (targets_in_order(grasping_blocks, "auditory")
            == targets_in_order(grasping_blocks, "tactile"))


# --- parse_cond and get_orders ----------------------------------------------


@pytest.mark.parametrize(
    "text, expected_condition",
    [
        ("a", "auditory"),
        ("A", "auditory"),
        ("auditory", "auditory"),
        ("  Auditory  ", "auditory"),
        ("t", "tactile"),
        ("T", "tactile"),
        ("tactile", "tactile"),
        # QUIRK: only the first letter counts, so any word starting with a or t is accepted
        # (hans-study-project#71).
        ("apple", "auditory"),
        ("true", "tactile"),
    ],
)
def test_parse_cond_reads_first_letter(text, expected_condition):
    assert parse_cond(text) == expected_condition


@pytest.mark.parametrize("text", ["", "x", "visual", "1"])
def test_parse_cond_rejects_other_text(text):
    with pytest.raises(ValueError):
        parse_cond(text)


@pytest.mark.parametrize(
    "orders_argument",
    ["ATA", "ata", "aTa", "A,T,A", "a t a", "auditory,tactile,auditory", "A, T, A"],
)
def test_get_orders_accepts_letters_commas_and_spaces(orders_argument):
    assert get_orders(orders_argument) == {
        "grasping": "auditory",
        "multiple_objects": "tactile",
        "depth_navigation": "auditory",
    }


@pytest.mark.parametrize("orders_argument", ["AT", "ATAT", "AT A", "A,T"])
def test_get_orders_with_wrong_number_of_entries_exits(orders_argument):
    with pytest.raises(SystemExit, match="--orders needs 3 entries"):
        get_orders(orders_argument)


def test_get_orders_with_unknown_letter_raises_value_error():
    # QUIRK: a wrong letter gives a ValueError traceback, not the SystemExit
    # usage message a wrong length gives (hans-study-project#72).
    with pytest.raises(ValueError):
        get_orders("ATX")


@pytest.mark.parametrize("empty_argument", [None, ""])
def test_get_orders_without_argument_asks_once_per_task(monkeypatch, empty_argument):
    scripted_input = ScriptedInput(["t", "a", "T"])
    monkeypatch.setattr("builtins.input", scripted_input)

    orders = get_orders(empty_argument)

    assert orders == {
        "grasping": "tactile",
        "multiple_objects": "auditory",
        "depth_navigation": "tactile",
    }
    assert len(scripted_input.prompts) == 3
    assert "'grasping'" in scripted_input.prompts[0]


def test_get_orders_asks_again_after_invalid_answer(monkeypatch):
    scripted_input = ScriptedInput(["x", "a", "t", "a"])
    monkeypatch.setattr("builtins.input", scripted_input)

    orders = get_orders(None)

    assert orders["grasping"] == "auditory"
    assert len(scripted_input.prompts) == 4


# --- str2bool (both copies) --------------------------------------------------

STR2BOOL_COPIES = [
    pytest.param(experiment.str2bool, id="experiment"),
    pytest.param(master.str2bool, id="master"),
]


@pytest.mark.parametrize("str2bool", STR2BOOL_COPIES)
@pytest.mark.parametrize(
    "text",
    ["yes", "true", "t", "y", "1", "YES", "True", "T", "Y"],
)
def test_str2bool_true_spellings(str2bool, text):
    assert str2bool(text) is True


@pytest.mark.parametrize("str2bool", STR2BOOL_COPIES)
@pytest.mark.parametrize(
    "text",
    ["no", "false", "f", "n", "0", "NO", "False", "F", "N"],
)
def test_str2bool_false_spellings(str2bool, text):
    assert str2bool(text) is False


@pytest.mark.parametrize("str2bool", STR2BOOL_COPIES)
@pytest.mark.parametrize("value", [True, False])
def test_str2bool_passes_booleans_through(str2bool, value):
    assert str2bool(value) is value


@pytest.mark.parametrize("str2bool", STR2BOOL_COPIES)
@pytest.mark.parametrize("text", ["maybe", "", "2", " yes", "on"])
def test_str2bool_rejects_other_text(str2bool, text):
    with pytest.raises(argparse.ArgumentTypeError):
        str2bool(text)


@pytest.mark.parametrize(
    "str2bool, expected_message",
    [
        (experiment.str2bool, "Boolean value expected."),
        (master.str2bool, "Boolean value expected (true/false)."),
    ],
    ids=["experiment", "master"],
)
def test_str2bool_copies_differ_only_in_error_message(str2bool, expected_message):
    with pytest.raises(argparse.ArgumentTypeError) as error:
        str2bool("maybe")

    assert str(error.value) == expected_message


# --- decode_key --------------------------------------------------------------


def test_decode_key_returns_none_when_no_key_was_pressed():
    assert decode_key(NO_KEY_PRESSED) is None


@pytest.mark.parametrize(
    "key_code, expected_character",
    [
        (ord("s"), "s"),
        (ord("S"), "s"),  # upper case is lowered
        (ord("y"), "y"),
        (ord(" "), " "),
        (ord("~"), "~"),
        (0x100000 + ord("c"), "c"),  # modifier bits above the low byte are ignored
    ],
)
def test_decode_key_turns_printable_codes_into_characters(key_code, expected_character):
    assert decode_key(key_code) == expected_character


@pytest.mark.parametrize(
    "key_code, expected_arrow",
    [
        (2424832, "left"),  # Windows
        (2490368, "up"),
        (2555904, "right"),
        (2621440, "down"),
        (65361, "left"),  # Linux
        (65362, "up"),
        (65363, "right"),
        (65364, "down"),
        (63234, "left"),  # macOS
        (63232, "up"),
        (63235, "right"),
        (63233, "down"),
        (0x100000 + 65361, "left"),  # Linux code with modifier bits above 16 bits
    ],
)
def test_decode_key_turns_arrow_codes_into_directions(key_code, expected_arrow):
    assert decode_key(key_code) == expected_arrow


@pytest.mark.parametrize("key_code", [13, 27, 9, 127, 0])
def test_decode_key_ignores_non_printable_codes(key_code):
    assert decode_key(key_code) is None


# --- bb_values ---------------------------------------------------------------

#                xc     yc     w     h    track cls  conf     depth
FULL_BB = [100.26, 200.74, 50.06, 30.0, 7, 39, 0.87654, 1.23456]


def test_bb_values_of_none_is_all_na():
    assert bb_values(None) == [NOT_AVAILABLE] * 6


@pytest.mark.parametrize(
    "bb",
    [
        pytest.param(FULL_BB, id="list"),
        pytest.param(np.array(FULL_BB), id="ndarray"),
        pytest.param(np.array([FULL_BB]), id="ndarray-1x8"),
    ],
)
def test_bb_values_picks_box_confidence_and_depth(bb):
    assert bb_values(bb) == [100.3, 200.7, 50.1, 30.0, 0.877, 1.235]


def test_bb_values_without_depth_field_gives_na_depth():
    bb_without_depth = FULL_BB[:7]

    assert bb_values(bb_without_depth) == [100.3, 200.7, 50.1, 30.0, 0.877, NOT_AVAILABLE]


@pytest.mark.parametrize(
    "bb",
    [
        pytest.param([1, 2, 3, 4], id="too-short"),
        pytest.param(["a"] * 8, id="not-numbers"),
    ],
)
def test_bb_values_of_unreadable_bb_is_all_na(bb):
    assert bb_values(bb) == [NOT_AVAILABLE] * 6


# --- point_xy ----------------------------------------------------------------


@pytest.mark.parametrize(
    "point",
    [
        pytest.param([12.34, 56.78], id="list"),
        pytest.param((12.34, 56.78), id="tuple"),
        pytest.param(np.array([12.34, 56.78]), id="ndarray"),
        pytest.param(np.array([[12.34, 56.78]]), id="ndarray-1x2"),
        pytest.param([12.34, 56.78, 99.0], id="extra-values-ignored"),
    ],
)
def test_point_xy_rounds_first_two_values(point):
    assert point_xy(point) == (12.3, 56.8)


@pytest.mark.parametrize(
    "point",
    [
        pytest.param(None, id="none"),
        pytest.param([5.0], id="one-value"),
        pytest.param(["x", "y"], id="not-numbers"),
    ],
)
def test_point_xy_of_unreadable_point_is_na(point):
    assert point_xy(point) == (NOT_AVAILABLE, NOT_AVAILABLE)


# --- load_calibration (experiment.py) ----------------------------------------


def test_load_calibration_reads_participant_file(monkeypatch, tmp_path):
    write_calibration_file(tmp_path, participant=3, intensities=PARTICIPANT_CALIBRATION)
    monkeypatch.chdir(tmp_path)

    intensities, source = load_calibration(3)

    assert intensities == PARTICIPANT_CALIBRATION
    assert source == "file"


def test_load_calibration_reads_only_the_given_participant(monkeypatch, tmp_path):
    write_calibration_file(tmp_path, participant=3, intensities=PARTICIPANT_CALIBRATION)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", ScriptedInput(["y"]))

    _intensities, source = load_calibration(4)

    assert source == "baseline_fallback"


def test_load_calibration_missing_file_falls_back_to_50_per_motor(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    scripted_input = ScriptedInput(["y"])
    monkeypatch.setattr("builtins.input", scripted_input)

    intensities, source = load_calibration(3)

    assert intensities == BASELINE_INTENSITIES
    assert source == "baseline_fallback"
    assert len(scripted_input.prompts) == 1


def test_load_calibration_broken_json_is_treated_like_missing_file(monkeypatch, tmp_path):
    path = write_calibration_file(tmp_path, participant=3, intensities={})
    path.write_text("{not json")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", ScriptedInput(["y"]))

    intensities, source = load_calibration(3)

    assert intensities == BASELINE_INTENSITIES
    assert source == "baseline_fallback"


def test_load_calibration_asks_again_until_y_or_n(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    scripted_input = ScriptedInput(["", "Y", "yes", "y"])  # only a lower-case "y" counts
    monkeypatch.setattr("builtins.input", scripted_input)

    intensities, _source = load_calibration(3)

    assert intensities == BASELINE_INTENSITIES
    assert len(scripted_input.prompts) == 4


def test_load_calibration_answer_n_aborts_with_message(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", ScriptedInput(["n"]))

    with pytest.raises(SystemExit) as exit_info:
        load_calibration(3)

    assert exit_info.value.code == "Please re-import the calibration file. Aborting."


# --- calibration loading in master.py ----------------------------------------


def test_master_reads_participant_calibration_file(monkeypatch, tmp_path):
    write_calibration_file(tmp_path, participant=7, intensities=PARTICIPANT_CALIBRATION)
    monkeypatch.chdir(tmp_path)

    intensities = run_master_script(monkeypatch, participant=7)

    assert intensities == PARTICIPANT_CALIBRATION


def test_master_missing_file_falls_back_to_50_per_motor(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    scripted_input = ScriptedInput(["maybe", "Y", "y"])  # only a lower-case "y" counts
    monkeypatch.setattr("builtins.input", scripted_input)

    intensities = run_master_script(monkeypatch, participant=7)

    assert intensities == BASELINE_INTENSITIES
    assert len(scripted_input.prompts) == 3


def test_master_answer_n_aborts_with_exit_code_zero(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", ScriptedInput(["n"]))

    with pytest.raises(SystemExit) as exit_info:
        run_master_script(monkeypatch, participant=7)

    # QUIRK: master.py aborts with sys.exit() and no message, so the shell sees
    # exit code 0 (success); experiment.py exits with an error message
    # (hans-study-project#73).
    assert exit_info.value.code is None
