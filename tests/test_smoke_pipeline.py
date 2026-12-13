"""Smoke tests for the I/O glue around the pipeline.

C2 `TaskController.experiment_loop` (old flow), C14 `ExperimentController._run_block`
(new flow), C3 `Camera`, C4/C5 `ExperimentController.perceive`, C15 `connect_belt`
and C17 `render` / `draw_text`.

Each test runs two or three frames through one piece of glue with fakes for the
models, the camera, the belt and the OpenCV window. It checks only that the flow
runs and hands its result to the next stage. The stages themselves have their
own tests (C6-C14, C16).
"""

import csv
import time
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import auto_connect
import bracelet
import controller
import detection_normalizer
import experiment
from controller import TaskController
from experiment import ExperimentController
from helpers.fake_belt import FakeBelt

FRAME_HEIGHT = 48
FRAME_WIDTH = 64

NO_KEY_PRESSED = -1  # what cv2.waitKey returns when no key was pressed
OLD_FLOW_KEY_DELAY_MS = 1  # experiment_loop polls with cv2.waitKey(1)

BOTTLE = 39
CUP = 41
HAND_MODEL_HAND_CLASS = 0  # class 0 of the hand model
OBJECT_CLASS_COUNT = 80  # hand classes come after the 80 COCO classes
HAND = HAND_MODEL_HAND_CLASS + OBJECT_CLASS_COUNT

# Raw detector rows: (x1, y1, x2, y2, confidence, class)
BOTTLE_DETECTION = [10.0, 10.0, 30.0, 40.0, 0.9, BOTTLE]
HAND_DETECTION = [40.0, 20.0, 50.0, 30.0, 0.8, HAND_MODEL_HAND_CLASS]

NAMES_OBJ = {BOTTLE: 'bottle', CUP: 'cup'}
MASTER_LABEL = {BOTTLE: 'bottle', CUP: 'cup', HAND: 'hand'}
INTENSITIES = {'bottom': 50, 'top': 50, 'left': 50, 'right': 50}


# --- frames ------------------------------------------------------------------

def blank_frame():
    """A black BGR frame, as the camera would deliver it."""
    return np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)


def frame_of_brightness(brightness):
    return np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), brightness, dtype=np.uint8)


def wait_until(condition, timeout_s=2.0):
    """Wait for a background thread to get somewhere; fails the test instead of hanging."""
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, 'background thread did not get there in time'
        time.sleep(0.005)


# --- yolov5 helpers, written out (yolov5 is faked in conftest.py) -------------

def xyxy_rows_to_xywh(boxes):
    """yolov5's xyxy2xywh on a tensor of (x1, y1, x2, y2) rows."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    return torch.stack(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), dim=1)


def xyxy_box_to_xywh(box):
    """yolov5's xyxy2xywh on one (x1, y1, x2, y2) box."""
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])


def xywh_box_to_xyxy(box):
    """yolov5's xywh2xyxy on one (x_center, y_center, width, height) box."""
    x_center, y_center, width, height = box
    return np.array([x_center - width / 2, y_center - height / 2,
                     x_center + width / 2, y_center + height / 2])


def boxes_unchanged(model_input_shape, boxes, frame_shape):
    """scale_boxes for a frame that was not resized: the boxes stay as they are."""
    return boxes


# --- fake models (C4, C5) ----------------------------------------------------

class FakeDetector:
    """Stands in for a YOLOv5 model: returns its own name as the raw prediction,
    so fake_non_max_suppression knows which model's detections to return."""

    device = 'cpu'
    fp16 = False

    def __init__(self, name):
        self.name = name
        self.calls = 0

    def __call__(self, image, **kwargs):
        self.calls += 1
        return self.name


def fake_non_max_suppression(prediction, *args, **kwargs):
    """One bottle from the object model, one hand from the hand model.

    Like the real one it returns a list with one tensor per image, and a new
    tensor every call (the code under test shifts hand classes in place).
    """
    if prediction == 'objects':
        return [torch.tensor([BOTTLE_DETECTION])]
    return [torch.tensor([HAND_DETECTION])]


class FakeTracker:
    """Stands in for StrongSORT: gives every detection a track ID (1, 2, ...)
    and records what it was given."""

    def __init__(self):
        self.tracker = SimpleNamespace(camera_update=self.camera_update)
        self.camera_updates = []  # (previous frame, current frame)
        self.updates = []         # classes given to update(), one list per frame

    def camera_update(self, previous_frame, current_frame):
        self.camera_updates.append((previous_frame, current_frame))

    def update(self, xywhs, confs, clss, frame):
        self.updates.append(clss.tolist())
        tracks = []
        for track_id, (box, conf, cls) in enumerate(zip(xywhs.tolist(), confs.tolist(), clss.tolist()), start=1):
            x_center, y_center, width, height = box
            tracks.append([x_center - width / 2, y_center - height / 2,
                           x_center + width / 2, y_center + height / 2, track_id, cls, conf])
        return np.array(tracks)


@pytest.fixture
def fake_detection(monkeypatch):
    """Patch the vendored yolov5 helpers both flows use around the two models."""
    for module in (controller, experiment):
        monkeypatch.setattr(module, 'non_max_suppression', fake_non_max_suppression)
        monkeypatch.setattr(module, 'scale_boxes', boxes_unchanged)
        monkeypatch.setattr(module, 'xyxy2xywh', xyxy_rows_to_xywh)
    monkeypatch.setattr(detection_normalizer, 'xyxy2xywh', xyxy_box_to_xywh)


# --- fake bracelet -----------------------------------------------------------

class RecordingBracelet:
    """Stands in for BraceletController in the old flow: records the
    detections navigate_hand gets and never reports a grasp."""

    def __init__(self):
        self.navigated_outputs = []
        self.belts_given = []
        self.navigation_time = 'NA'
        self.freezing_time = 'NA'
        self.grasping_time = 'NA'
        self.frozen = False
        self.vibrate = False

    def navigate_hand(self, belt_controller, outputs, target_cls, hand_ids,
                      depth_img, vibration_intensities, metric):
        self.navigated_outputs.append(outputs)
        self.belts_given.append(belt_controller)
        return False, None


# --- C2: TaskController.experiment_loop (old flow) ----------------------------

class ScriptedOldFlowKeys:
    """Stands in for cv2.waitKey in controller.py: answers the loop's
    waitKey(1) calls from a script, one key per frame."""

    def __init__(self, keys):
        self.keys = list(keys)
        self.loop_calls = 0
        self.listener_calls = 0

    def __call__(self, delay):
        # experiment_loop also starts key_listener on a thread, which calls
        # waitKey(50) once (see the QUIRK test below). Only the loop's own
        # waitKey(1) takes keys from the script, so the test does not depend
        # on which thread runs first.
        if delay != OLD_FLOW_KEY_DELAY_MS:
            self.listener_calls += 1
            return NO_KEY_PRESSED
        self.loop_calls += 1
        if self.keys:
            return self.keys.pop(0)
        return NO_KEY_PRESSED


class WindowRecorder:
    """Stands in for cv2.imshow: records the window name of every frame shown."""

    def __init__(self):
        self.window_names = []

    def __call__(self, window_name, image):
        self.window_names.append(window_name)


def camera_stream(frame_count):
    """What LoadStreams yields: (paths, model input, original frames, capture, log)."""
    stream = []
    for _ in range(frame_count):
        model_input = np.zeros((1, 3, FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)
        stream.append((['0'], model_input, [blank_frame()], None, ''))
    return stream


def make_task_controller(tmp_path, frame_count):
    """A TaskController set up the way run() leaves it, minus the models."""
    task_controller = TaskController(
        dataset=camera_stream(frame_count),
        model_obj=FakeDetector('objects'),
        model_hand=FakeDetector('hands'),
        dt=(nullcontext(), nullcontext(), nullcontext()),  # the three Profile timers
        augment=False, visualize=False, conf_thres=0.7, iou_thres=0.45,
        classes_obj=[BOTTLE], classes_hand=[HAND_MODEL_HAND_CLASS],
        agnostic_nms=False, max_det=1000,
        run_object_tracker=False, run_depth_estimator=False,
        names_obj=NAMES_OBJ, master_label=MASTER_LABEL, line_thickness=2,
        view_img=True, save_crop=False, hide_labels=False, hide_conf=False,
        manual_entry=False, target_objs=['bottle'], obj_index=0, output_data=[],
        bracelet_controller=RecordingBracelet(), belt_controller=FakeBelt(),
        participant_vibration_intensities=INTENSITIES, metric=True,
        output_path=str(tmp_path) + '/', condition='grasping', participant=7,
    )
    return task_controller


class FakeOldFlowOpenCv:
    """Stands in for the `cv2` that controller.py uses (it comes from the faked
    yolov5, so it is a MagicMock in tests): records the window, scripts the keys."""

    FONT_HERSHEY_SIMPLEX = 0
    WND_PROP_TOPMOST = 5

    def __init__(self):
        self.imshow = WindowRecorder()
        self.waitKey = ScriptedOldFlowKeys([])

    def putText(self, *args):
        pass

    def setWindowProperty(self, *args):
        pass


@pytest.fixture
def old_flow_window(monkeypatch):
    """Patch the OpenCV window calls of controller.py; returns (window, keys)."""
    fake_cv2 = FakeOldFlowOpenCv()
    monkeypatch.setattr(controller, 'cv2', fake_cv2)
    yield fake_cv2.imshow, fake_cv2.waitKey
    # Every experiment_loop starts a key_listener thread that looks up
    # controller.cv2 when it runs. Wait for it here, so a late listener is
    # never counted by the next test's fake.
    wait_until(lambda: fake_cv2.waitKey.listener_calls >= 1)


def run_old_flow(task_controller, tmp_path):
    task_controller.experiment_loop(save_dir=tmp_path, save_img=False,
                                    index_add=OBJECT_CLASS_COUNT,
                                    vid_path=[None], vid_writer=[None])


def test_experiment_loop_runs_both_models_on_every_frame(tmp_path, fake_detection, old_flow_window):
    task_controller = make_task_controller(tmp_path, frame_count=3)

    run_old_flow(task_controller, tmp_path)

    assert task_controller.model_obj.calls == 3
    assert task_controller.model_hand.calls == 3


def test_experiment_loop_navigates_and_shows_every_frame(tmp_path, fake_detection, old_flow_window):
    window, keys = old_flow_window
    task_controller = make_task_controller(tmp_path, frame_count=3)

    run_old_flow(task_controller, tmp_path)

    assert len(task_controller.bracelet_controller.navigated_outputs) == 3
    assert task_controller.bracelet_controller.belts_given == [task_controller.belt_controller] * 3
    assert window.window_names == ['AIBox', 'AIBox', 'AIBox']
    assert keys.loop_calls == 3


def test_experiment_loop_hands_navigation_the_bottle_and_the_shifted_hand(tmp_path, fake_detection,
                                                                          old_flow_window):
    task_controller = make_task_controller(tmp_path, frame_count=2)

    run_old_flow(task_controller, tmp_path)

    first_frame_outputs = task_controller.bracelet_controller.navigated_outputs[0]
    classes = [int(bb[5]) for bb in first_frame_outputs]
    assert classes == [BOTTLE, HAND]


def test_experiment_loop_start_and_success_keys_write_the_trial_csv(tmp_path, fake_detection,
                                                                    old_flow_window):
    window, keys = old_flow_window
    keys.keys = [ord('s'), NO_KEY_PRESSED, ord('y')]
    task_controller = make_task_controller(tmp_path, frame_count=5)

    run_old_flow(task_controller, tmp_path)

    # 'y' on the last target ends the loop at frame 3 of 5.
    assert len(window.window_names) == 3
    assert (tmp_path / 'grasping_participant_7.csv').exists()


def test_experiment_loop_starts_a_key_listener_that_reads_one_key(tmp_path, fake_detection,
                                                                  old_flow_window):
    window, keys = old_flow_window
    task_controller = make_task_controller(tmp_path, frame_count=2)

    run_old_flow(task_controller, tmp_path)
    wait_until(lambda: keys.listener_calls >= 1)

    # QUIRK: the key_listener thread calls waitKey(50) once and throws the key
    # away, so a key pressed at that moment is lost (hans-study-project#83).
    assert keys.listener_calls == 1


# --- C4/C5: ExperimentController.perceive (new flow) -------------------------

def letterbox_without_resizing(frame, new_shape, stride, auto):
    """yolov5's letterbox for a frame that needs no padding: (frame, ratio, pad)."""
    return frame, (1.0, 1.0), (0.0, 0.0)


@pytest.fixture
def perceiving_controller(fake_detection, monkeypatch):
    """An ExperimentController set up the way setup() leaves it, minus the models."""
    monkeypatch.setattr(experiment, 'letterbox', letterbox_without_resizing)
    experiment_controller = ExperimentController(
        model_obj=FakeDetector('objects'),
        model_hand=FakeDetector('hands'),
        tracker=FakeTracker(),
        stride=32, pt_obj=True, augment=False, conf_thres=0.7, iou_thres=0.45,
        agnostic_nms=False, max_det=1000,
        classes_hand=[HAND_MODEL_HAND_CLASS], index_add=OBJECT_CLASS_COUNT,
    )
    experiment_controller.hand_ids = [HAND]
    experiment_controller.reset_perception()
    return experiment_controller


def perceive_frames(experiment_controller, frames, running=False):
    """Run perceive on each frame; returns the detections of each frame."""
    outputs_per_frame = []
    for frame_idx, frame in enumerate(frames):
        outputs, depth_img = experiment_controller.perceive(frame, frame_idx, [BOTTLE], running)
        outputs_per_frame.append(outputs)
    return outputs_per_frame


def classes_of(outputs):
    return [int(bb[5]) for bb in outputs]


def test_perceive_shifts_hand_classes_by_80(perceiving_controller):
    outputs_per_frame = perceive_frames(perceiving_controller, [blank_frame(), blank_frame()])

    for outputs in outputs_per_frame:
        assert classes_of(outputs) == [BOTTLE, HAND]


def test_perceive_without_tracker_returns_untracked_bbs(perceiving_controller):
    outputs_per_frame = perceive_frames(perceiving_controller, [blank_frame(), blank_frame()])

    first_bottle = outputs_per_frame[0][0]
    assert len(first_bottle) == 8  # x, y, w, h, track_id, cls, conf, depth
    assert first_bottle[4] == -1  # no track ID without a tracker
    assert perceiving_controller.tracker.updates == []


def test_perceive_with_tracker_gives_the_tracker_shifted_classes(perceiving_controller):
    perceiving_controller.configure_task('multiple_objects')

    outputs_per_frame = perceive_frames(perceiving_controller, [blank_frame(), blank_frame(), blank_frame()])

    assert perceiving_controller.tracker.updates == [[BOTTLE, HAND]] * 3
    track_ids = [int(bb[4]) for bb in outputs_per_frame[-1]]
    assert track_ids == [1, 2]


def test_perceive_with_tracker_updates_camera_motion_with_the_previous_frame(perceiving_controller):
    perceiving_controller.configure_task('multiple_objects')
    first_frame = frame_of_brightness(10)
    second_frame = frame_of_brightness(20)

    perceive_frames(perceiving_controller, [first_frame, second_frame])

    previous_frames = [previous for previous, current in perceiving_controller.tracker.camera_updates]
    assert previous_frames[0] is None
    assert previous_frames[1] is first_frame


def test_perceive_while_running_keeps_only_target_and_hand_tracks(perceiving_controller, monkeypatch):
    perceiving_controller.configure_task('multiple_objects')
    cup_track = [0.0, 0.0, 5.0, 5.0, 3, CUP, 0.9]
    original_update = perceiving_controller.tracker.update

    def update_with_an_extra_cup(*args):
        return np.vstack((original_update(*args), cup_track))

    monkeypatch.setattr(perceiving_controller.tracker, 'update', update_with_an_extra_cup)

    outputs_per_frame = perceive_frames(perceiving_controller, [blank_frame(), blank_frame()],
                                        running=True)

    assert classes_of(outputs_per_frame[-1]) == [BOTTLE, HAND]


# --- C14: ExperimentController._run_block (new flow) --------------------------

class FakeCamera:
    """Stands in for experiment.Camera: a blank frame on every read()."""

    def __init__(self):
        self.reads = 0

    def read(self):
        self.reads += 1
        return blank_frame(), 'NA'


class ScriptedKeys:
    """Stands in for cv2.waitKeyEx: one scripted key per frame, then none."""

    def __init__(self, keys):
        self.keys = list(keys)

    def __call__(self, delay):
        if self.keys:
            return self.keys.pop(0)
        return NO_KEY_PRESSED


class RecordingPerception:
    """Stands in for ExperimentController.perceive: no detections, records its calls."""

    def __init__(self):
        self.calls = []  # (classes, running), one per frame

    def __call__(self, im0, frame_idx, classes_obj, running):
        self.calls.append((classes_obj, running))
        return [], None


def tactile_block():
    return dict(condition='tactile', first_condition='tactile', block=1, n_blocks=1,
                block_global=1, trials=[(1, 'bottle')])


def auditory_block():
    return dict(condition='auditory', first_condition='auditory', block=1, n_blocks=1,
                block_global=1, trials=[(1, 'bottle')])


@pytest.fixture
def block_window(monkeypatch):
    """Patch the OpenCV window of experiment.py; returns (window, keys)."""
    window = WindowRecorder()
    keys = ScriptedKeys([])
    monkeypatch.setattr(experiment.cv2, 'imshow', window)
    monkeypatch.setattr(experiment.cv2, 'waitKeyEx', keys)
    return window, keys


@pytest.fixture
def block_controller(tmp_path):
    """An ExperimentController with a fake camera, a fake belt and fake perception."""
    experiment_controller = ExperimentController(
        belt_controller=FakeBelt(), participant=7,
        participant_vibration_intensities=INTENSITIES, metric=True, time_limit=0,
        csv_path=tmp_path / 'trials.csv', frames_path=tmp_path / 'frames.csv',
        save_frames=False, save_video='none',
        classes_obj=[BOTTLE, CUP], names_obj=NAMES_OBJ, master_label=MASTER_LABEL, line_thickness=2,
    )
    experiment_controller.camera = FakeCamera()
    experiment_controller.hand_ids = [HAND]
    experiment_controller.perceive = RecordingPerception()
    experiment_controller.configure_task('grasping')
    return experiment_controller


def read_csv_rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def test_run_block_start_frame_success_ends_the_block(block_controller, block_window):
    window, keys = block_window
    keys.keys = [ord('s'), NO_KEY_PRESSED, ord('y')]

    result = block_controller._run_block(tactile_block())

    assert result == 'done'
    assert block_controller.camera.reads == 3
    assert window.window_names == ['Experiment'] * 3


def test_run_block_tactile_perceives_every_frame_and_narrows_to_the_target(block_controller, block_window):
    window, keys = block_window
    keys.keys = [ord('s'), NO_KEY_PRESSED, ord('y')]

    block_controller._run_block(tactile_block())

    assert block_controller.perceive.calls == [
        ([BOTTLE, CUP], False),  # ready: every object class in classes_obj
        ([BOTTLE], True),        # running: only the target class
        ([BOTTLE], True),
    ]


def test_run_block_tactile_trial_reaches_the_belt(block_controller, block_window):
    window, keys = block_window
    keys.keys = [ord('s'), NO_KEY_PRESSED, ord('y')]

    block_controller._run_block(tactile_block())

    # One stop when the block starts and one when the trial finishes. In between,
    # navigate_hand sees nothing on each of the two running frames, so it stops
    # the belt twice per frame: once for "no hand", once for "no target" (C13).
    block_start, two_running_frames, trial_finish = 1, 2 * 2, 1
    assert block_controller.belt_controller.method_names == (
        ['stop_vibration'] * (block_start + two_running_frames + trial_finish))


def test_run_block_writes_one_trial_row(block_controller, block_window):
    window, keys = block_window
    keys.keys = [ord('s'), NO_KEY_PRESSED, ord('y')]

    block_controller._run_block(tactile_block())

    rows = read_csv_rows(block_controller.csv_path)
    assert len(rows) == 1
    assert rows[0]['outcome'] == 'success'
    assert rows[0]['n_frames'] == '2'  # the two running frames


def test_run_block_auditory_runs_no_models(block_controller, block_window):
    window, keys = block_window
    keys.keys = [ord('s'), NO_KEY_PRESSED, ord('y')]

    result = block_controller._run_block(auditory_block())

    assert result == 'done'
    assert block_controller.perceive.calls == []
    assert read_csv_rows(block_controller.csv_path)[0]['outcome'] == 'success'


def test_run_block_abort_before_the_first_trial_writes_nothing(block_controller, block_window):
    window, keys = block_window
    keys.keys = [NO_KEY_PRESSED, ord('c')]

    result = block_controller._run_block(tactile_block())

    assert result == 'abort'
    assert not block_controller.csv_path.exists()


# --- C3: Camera -------------------------------------------------------------

class FakeVideoCapture:
    """Stands in for cv2.VideoCapture: frame n has brightness n (up to 255)."""

    def __init__(self, source, opens=True):
        self.source = source
        self.opens = opens
        self.reads = 0
        self.released = False

    def isOpened(self):
        return self.opens

    def read(self):
        time.sleep(0.001)  # a camera delivers frames at a rate, not in a busy loop
        self.reads += 1
        return True, frame_of_brightness(min(self.reads, 255))

    def get(self, property_id):
        return 30.0

    def release(self):
        self.released = True


@pytest.fixture
def fake_capture(monkeypatch):
    """Patch cv2.VideoCapture; the capture the Camera opened lands in `opened`."""
    opened = []

    def open_capture(source):
        capture = FakeVideoCapture(source)
        opened.append(capture)
        return capture

    monkeypatch.setattr(experiment.cv2, 'VideoCapture', open_capture)
    return opened


@pytest.fixture
def camera(fake_capture):
    cam = experiment.Camera('1')
    yield cam
    cam.release()


def test_camera_opens_a_numeric_source_as_a_device_index(camera, fake_capture):
    assert fake_capture[0].source == 1


def test_camera_read_returns_the_latest_frame_from_its_thread(camera, fake_capture):
    wait_until(lambda: fake_capture[0].reads >= 3)

    frame, raw_index = camera.read()

    assert frame.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert frame[0, 0, 0] > 1  # newer than the frame read in __init__
    assert raw_index == 'NA'  # not recording


def test_camera_release_stops_the_thread(fake_capture):
    cam = experiment.Camera('1')
    capture = fake_capture[0]

    cam.release()
    reads_after_release = capture.reads
    time.sleep(0.05)

    assert capture.released
    assert capture.reads == reads_after_release


def test_camera_raw_recording_writes_a_video_and_its_timestamps(camera, tmp_path):
    video_path = tmp_path / 'block_raw.mp4'

    camera.start_recording(video_path)
    wait_until(lambda: camera.rec_count >= 3)
    camera.stop_recording()

    assert video_path.stat().st_size > 0
    timestamp_rows = read_csv_rows(tmp_path / 'block_raw_timestamps.csv')
    assert len(timestamp_rows) == camera.rec_count


def test_camera_that_does_not_open_raises_ioerror(monkeypatch):
    monkeypatch.setattr(experiment.cv2, 'VideoCapture',
                        lambda source: FakeVideoCapture(source, opens=False))

    with pytest.raises(IOError, match='Cannot open camera source 1'):
        experiment.Camera('1')


# --- C15: connect_belt ------------------------------------------------------

class FakeBeltController:
    """Stands in for pybelt's BeltController: records connect and set_belt_mode."""

    def __init__(self, delegate):
        self.connected_to = []
        self.belt_modes = []

    def connect(self, belt_or_port):
        self.connected_to.append(belt_or_port)

    def get_connection_state(self):
        if self.connected_to:
            return bracelet.BeltConnectionState.CONNECTED
        return bracelet.BeltConnectionState.DISCONNECTED

    def set_belt_mode(self, mode):
        self.belt_modes.append(mode)


class FakeBeltDelegate:
    """Stands in for bracelet.Delegate (pybelt's BeltControllerDelegate)."""


class FakeBeltScanner:
    """Stands in for pybelt's BLE scanner (a context manager)."""

    def __init__(self, belts):
        self.belts = belts

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def scan(self):
        return self.belts


BLE_BELT = SimpleNamespace(name='naviGuertel', address='AA:BB:CC:DD:EE:FF')
USB_PORT = SimpleNamespace(device='/dev/ttyACM0', description='feelSpace belt', vid=0x1234)


@pytest.fixture
def stubbed_pybelt(monkeypatch):
    """Patch pybelt, the belt controller and the serial port list."""
    fake_pybelt = SimpleNamespace(
        logger=SimpleNamespace(setLevel=lambda level: None, addHandler=lambda handler: None),
        belt_scanner=SimpleNamespace(create=lambda: FakeBeltScanner([BLE_BELT])),
    )
    monkeypatch.setattr(auto_connect, 'pybelt', fake_pybelt)
    monkeypatch.setattr(auto_connect.serial.tools.list_ports, 'comports', lambda: [USB_PORT])
    monkeypatch.setattr(bracelet, 'BeltController', FakeBeltController)
    # Delegate subclasses the faked pybelt delegate, which makes it a MagicMock
    # that can be called only once per test run. A plain class avoids that.
    monkeypatch.setattr(bracelet, 'Delegate', FakeBeltDelegate)


def answer_input_with(monkeypatch, answer):
    """Patch input() to type `answer`; returns the list of prompts it was shown."""
    prompts = []

    def fake_input(prompt=None):
        prompts.append(prompt)
        return answer

    monkeypatch.setattr('builtins.input', fake_input)
    return prompts


@pytest.mark.parametrize(
    "choice, expected_connection",
    [
        ('b', BLE_BELT),
        ('u', USB_PORT.device),
    ],
    ids=["bluetooth", "usb"],
)
def test_connect_belt_connects_through_the_chosen_interface(stubbed_pybelt, monkeypatch,
                                                            choice, expected_connection):
    answer_input_with(monkeypatch, choice)

    connected, belt_controller = bracelet.connect_belt()

    assert connected is True
    assert belt_controller.connected_to == [expected_connection]
    assert belt_controller.belt_modes == [bracelet.BeltMode.APP_MODE]


def test_connect_belt_with_an_unknown_choice_does_not_connect(stubbed_pybelt, monkeypatch):
    answer_input_with(monkeypatch, 'x')

    connected, belt_controller = bracelet.connect_belt()

    assert connected is False
    assert belt_controller.connected_to == []
    assert belt_controller.belt_modes == []


def test_connect_belt_waits_for_the_choice_without_a_prompt(stubbed_pybelt, monkeypatch):
    prompts = answer_input_with(monkeypatch, 'b')

    bracelet.connect_belt()

    # QUIRK: input() is called with no prompt, so the experimenter sees nothing
    # while the program waits for b or u (hans-study-project#84).
    assert prompts == [None]


# --- C17: render and draw_text ----------------------------------------------

class RecordingAnnotator:
    """Stands in for yolov5's Annotator: records labels and returns the image unchanged."""

    instances = []

    def __init__(self, image, line_width=None, example=''):
        self.image = image
        self.labels = []
        RecordingAnnotator.instances.append(self)

    def box_label(self, box, label='', color=None):
        self.labels.append(label)

    def result(self):
        return self.image


def side_by_side(image, depth, grayscale):
    """midas create_side_by_side: the depth map, as a BGR image, next to the frame."""
    depth_bgr = np.repeat(depth[:, :, None], 3, axis=2).astype(np.uint8)
    return np.hstack((image, depth_bgr))


@pytest.fixture
def renderer(monkeypatch):
    RecordingAnnotator.instances = []
    monkeypatch.setattr(experiment, 'Annotator', RecordingAnnotator)
    monkeypatch.setattr(experiment, 'xywh2xyxy', xywh_box_to_xyxy)
    monkeypatch.setattr(experiment, 'create_side_by_side', side_by_side)
    return ExperimentController(names_obj=NAMES_OBJ, master_label=MASTER_LABEL, line_thickness=2)


BOTTLE_BB = np.array([20.0, 25.0, 20.0, 30.0, 3, BOTTLE, 0.9, 1.5])
HAND_BB = np.array([45.0, 25.0, 10.0, 10.0, 4, HAND, 0.8, 1.2])


def test_draw_text_draws_on_a_blank_image():
    image = blank_frame()

    returned = experiment.draw_text(image, ['READY', 'FPS 30'])

    assert returned is image
    assert image.any()


def test_render_with_nothing_detected_draws_only_the_hud(renderer):
    shown = renderer.render(blank_frame(), [], None, None, ['READY'], (0, 255, 0))

    assert shown.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert shown.any()
    assert RecordingAnnotator.instances == []


def test_render_labels_every_detection_and_the_target(renderer):
    renderer.render(blank_frame(), [BOTTLE_BB, HAND_BB], BOTTLE_BB, None, ['RUNNING'], (0, 255, 0))

    labels = RecordingAnnotator.instances[0].labels
    assert labels == ['ID: 3 bottle 0.90 1.50', 'ID: 4 hand 0.80 1.20', 'Target object']


def test_render_with_a_depth_map_shows_it_side_by_side(renderer):
    depth = np.full((FRAME_HEIGHT, FRAME_WIDTH), 7, dtype=np.float32)

    shown = renderer.render(blank_frame(), [], None, depth, ['RUNNING'], (0, 255, 0))

    assert shown.shape == (FRAME_HEIGHT, 2 * FRAME_WIDTH, 3)


def test_render_marks_the_obstacle_detour_point_in_red(renderer):
    renderer.bracelet_controller = SimpleNamespace(obstacle_target=[50, 35])

    shown = renderer.render(blank_frame(), [], None, None, [], (0, 255, 0))

    blue, green, red = shown[35, 50]
    assert (blue, green, red) == (0, 0, 255)
