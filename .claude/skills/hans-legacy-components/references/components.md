# hans-legacy: components and connections

## Scope

The repo has two halves:

- `aibox/`: the AI pipeline (camera → YOLOv5 → optional StrongSORT / depth → guidance → bracelet). This is the part that matters for HANS and is mapped in detail.
- `flobox/`: the earlier blindfolded study (`flobox/Experiment/tactile_exp_original.py`). There is no computer vision: the experimenter triggers fixed bracelet patterns from the keyboard. Listed once (C20) and not mapped further.

## Tech stack

| Area | Technology | Used for |
|---|---|---|
| Language | Python 3.11.5 | everything |
| ML framework | PyTorch 2.2.0, torchvision 0.17.0 (CUDA 11.8), xformers | running all models on the GPU |
| Detection | YOLOv5 (vendored in `aibox/yolov5/`), weights `yolov5s.pt` + `hand.pt` | objects and hands (C4) |
| Tracking | StrongSORT (vendored) + OSNet x0.25 ReID (`torchreid`) | stable IDs across frames (C5) |
| Depth | UniDepth V1/V2 (metric, from HuggingFace Hub), MiDaS (relative, vendored) | depth map (C7) |
| Vision / arrays | OpenCV, NumPy 1.26.4 | frames, drawing, window, obstacle mask |
| Bracelet | pybelt (feelSpace), over BLE or USB serial | sending vibration commands (C15) |
| Input / sound | keyboard, pynput, evdev, playsound | experimenter keys, audio cues |
| Data / logging | pandas, CSV, JSON | trial and frame logs (C14, C16) |
| Model export | TensorFlow, tflite_support | YOLO → TFLite for the Android app (C19) |
| Other (in requirements) | timm, einops, open3d, huggingface-hub, gdown, tensorboard, wandb | model dependencies and tooling |
| flobox only | pygame | old blindfolded study (C20) |

## Component table

| # | Component | Responsibility | Inputs → outputs | Dependencies | Location | Pure / I/O |
|---|---|---|---|---|---|---|
| C1 | **CLI launcher** | • Parses CLI flags<br>• Loads calibration<br>• Connects the belt<br>• Builds and runs a `TaskController` | argv (`-p`, `-c`, `-m`, `--mock_navigate`) + `results/calibration/calibration_participant_<p>.json` → configured `TaskController.run()` | C2, C15, C18 file; stdin (fallback prompt) | `aibox/master.py` (`__main__`, `str2bool`) | I/O (script). `str2bool` is pure |
| C2 | **TaskController (per-frame loop, old flow)** | • Loads models<br>• Opens the stream<br>• Runs the per-frame loop: detect → track → depth → navigate → draw → handle keys | kwargs config → per-frame calls; CSV of trial times | C3–C9, C13, C16, C17; GPU; OpenCV window | `aibox/controller.py`: `TaskController.run`, `experiment_loop`, `load_object_detector`, `load_object_tracker`, `load_depth_estimator`, `warmup_model` | I/O-heavy; needs fakes for models, stream, belt, `cv2.imshow/waitKey` |
| C3 | **Frame source** | • Delivers camera frames | camera index / path / URL → `(path, im, im0s, vid_cap, _)` (C2) or `(im0, raw_idx)` (C14) | camera; OpenCV; reader thread | C2: `yolov5/utils/dataloaders.py` `LoadStreams` (daemon thread, line 392). C14: `aibox/experiment.py` `Camera` (daemon `_loop` thread, optional raw recording) + `open_camera` | I/O. `Camera` could be faked behind `read()` |
| C4 | **Object + hand detection** | • Runs two YOLOv5 models (objects, hands) on the same frame<br>• Applies NMS<br>• Offsets hand class IDs by 80<br>• Concatenates the results | `im` tensor → `preds` `(x1,y1,x2,y2,conf,cls)` in `im0` pixels | `yolov5s.pt`, `hand.pt` (repo root of `aibox/`), `DetectMultiBackend`, `non_max_suppression`, `scale_boxes`; GPU optional | `controller.py` `experiment_loop` lines 486–525; `experiment.py` `ExperimentController.perceive` lines 436–452 (duplicate) | I/O-bound (model). NMS/scaling are pure but vendored |
| C5 | **Tracker (StrongSORT)** | • Gives stable track IDs across frames (only in `multiple_objects`)<br>• ECC camera-motion compensation | `xywhs, confs, clss, im0` → list of `[x1,y1,x2,y2,track_id,cls,conf]` | `osnet_x0_25_market1501.pt` ReID weights; `strongsort/` | `controller.py` `load_object_tracker` (max_dist 0.5, max_iou 0.7, `max_age`, `n_init`); calls at `experiment_loop` 511–535, `perceive` 449–460. `ExperimentController.reset_perception` clears tracks | I/O-bound (ReID model); needs a fake |
| C6 | **Detection normalizer** | • Converts tracker or raw output to the 8-field `bb`: `[xc, yc, w, h, track_id, cls, conf, depth]`<br>• Fills `track_id=-1` and `depth=-1` placeholders<br>• **Drops all detections if mean frame diff > 30**<br>• During a trial, keeps only target + hand classes | tracker/raw arrays + prev frame → `list[bb]` | `xyxy2xywh`; cv2 (diff) | Inline in `controller.py` 537–554 and `experiment.py` `perceive` 457–470 (duplicated, not a function) | Pure logic, but not extracted; needs a refactor seam to test |
| C7 | **Depth estimator** | • Produces a depth map per frame: UniDepth V1/V2 (metric) or MiDaS (relative)<br>• Pins the HF checkpoint<br>• Monkey-patches UniDepthV2 configs at runtime | `im0` BGR → `(depth, inference_time)`; normalized to an H×W float32 map without NaN/inf | GPU; HuggingFace Hub (`lpiccinelli/unidepth-<type>`, network on first load); `midas/weights/<type>.pt`; `xformers` (shim in `experiment.py` `_ensure_xformers_nystrom`) | `aibox/unidepth_estimator.py` `UniDepthEstimator.predict_depth`; `aibox/midas_estimator.py` `MidasDepthEstimator.predict_depth`; `controller.py` `_patch_unidepth_v2`, `_deep_merge_missing`, `TaskController._predict_and_normalize_depth` | I/O-bound (model, network). `_deep_merge_missing` and the normalization step are pure |
| C8 | **BB depth assignment** | • Gives each `bb` the mean depth inside its box<br>• Recomputes the depth map every 10th frame<br>• In between, copies depth from the previous box with the same track ID (or class) | depth map + `list[bb]` (+ `prev_outputs` ndarray N×8) → `list[bb]` with `bb[7]` filled (`-1.0` if no valid pixels) | numpy | `controller.py` `bbs_to_depth` (pure), `TaskController.get_depth` (`frame_factor=10`) | `bbs_to_depth`: **pure, testable as is**. `get_depth`: pure except that it calls C7; easy to fake |
| C9 | **Target / hand selection** | • Picks one hand and one target from candidate boxes<br>• Score = track-ID bonus × confidence (`2**conf − 1`) × inverse distance to previous pick<br>• Boxes centered beyond 1920×1080 score 0 | `list[bb]`, `previous_bbox`, `hand` flag, `self.is_inside/is_touched` → chosen `bb` or `None` (target: keeps `previous_bbox` while touching/inside and nothing is detected) | numpy; state `is_inside`, `is_touched` | `aibox/bracelet.py` `BraceletController.choose_detection` (59–120) | **Pure** (reads 2 state fields). Needs `bb` as `np.ndarray` (subtracts `bb[:2]`) |
| C10 | **Guidance geometry** | • Turns the hand→target vector into four motor intensities<br>• Angle = `atan2(y_hand − y_target, x_target − x_hand)` mod 360<br>• Octants: dominant direction gets max, neighbour is linear in the angle<br>• 5th return value is always `50` (depth code after `return` is dead) | `handBB`, `targetBB` (only `[:2]` used, pixels), `vibration_intensities` dict → `(right, left, top, bottom, 50)` ints | numpy | `bracelet.py` `get_intensity` (135–250), `get_bb_bounds` (123–132) | **Pure, testable as is** |
| C11 | **Overlap / grasp check** | • Decides if the hand touches or is inside the target (`is_touched`, `is_inside`)<br>• Grasp = hand **center** inside the target box<br>• Freezes the target box size while touching (occlusion shrinks it) | `handBB`, `targetBB` (center xywh pixels), `frozen` → `(grasp: bool, x, y, w, h, frozen: bool)` | — | `bracelet.py` `check_overlap` (253–305) | **Pure** (writes 2 state fields) |
| C12 | **Obstacle avoidance (depth task)** | • Builds an obstacle mask (pixels closer than the hand)<br>• Checks for an obstacle between hand and target<br>• Finds a detour point from Harris corners | `handBB`, `targetBB` (needs `bb[7]` depth), depth map, `metric` → mask (uint8 H×W); bool; `(target_point [x,y], roi_min_y)` | OpenCV (`dilate`, `cornerHarris`, **`imshow`/`waitKey` inside the logic**) | `aibox/resources/depth_navigation_functions.py`: `map_obstacles`, `check_obstacles_between_points`, `find_obstacle_target_point`. Unused here: `astar`, `dijkstra`, `fast_pathfinding`, `smooth_path` | Mostly pure numpy, but calls `cv2.imshow` → needs a headless stub (or `cv2` patch) |
| C13 | **Navigation state machine** | • Selects hand and target (C9)<br>• Computes guidance (C10 / C12)<br>• Checks overlap (C11)<br>• Picks a state (see diagram below) and sends belt commands (C15) | belt controller (or `None`), `list[bb]`, `target_cls` int, `hand_clss` list, `depth_img` or `None`, intensities, `metric` → `(grasped: bool, frozen_target bb or None)`; side effects on belt and on ~15 instance fields (`prev_hand`, `prev_target`, `frozen*`, `searching`, `timer`, `vibrate`, `obstacle_target`, `roi_min_y`, `*_time`) | C9–C12, C15, `time.time()` | `bracelet.py` `BraceletController.navigate_hand` (308–575) | Logic + I/O mixed. Testable with a **fake belt** (records `send_vibration_command` / `send_pulse_command` / `stop_vibration`); `belt_controller=None` already disables output |
| C14 | **ExperimentController (session flow, new)** | • Runs the combined auditory/tactile study<br>• Plans tasks and blocks<br>• Runs the READY/RUNNING trial loop<br>• Logs per frame and per trial, records video<br>• Reuses C4–C8; creates a **new `BraceletController` per tactile trial** | CLI flags + calibration → `results/experiment/participant_<p>_<stamp>_{trials,frames}.csv`, `_config.json`, videos | C3 (`Camera`), C4–C8, C13, C15, C16, C17 | `aibox/experiment.py`: `main`, `build_plan`, `ExperimentController.setup / perceive / navigation_step / log_frame / start_trial / finish_trial / _run_block / run_session / close` | Mixed. **Pure helpers testable as is:** `build_plan`, `decode_key`, `bb_values`, `point_xy`, `parse_cond`, `get_orders(arg)`, `str2bool` |
| C15 | **Belt I/O (pybelt)** | • Connects to the feelSpace belt over BLE or USB serial<br>• Sets APP mode<br>• Sends vibration / pulse commands | stdin choice `b`/`u` (no prompt shown) → `BeltController` | `pybelt`, `pyserial`, BLE / USB hardware | `bracelet.py` `connect_belt`, `Delegate`; `aibox/auto_connect.py` `interactive_belt_connect`, `setup_logger`; `controller.py` `close_app` | I/O; HIL only, or fake `BeltController` |
| C16 | **Trial logic + logging (old flow)** | • Handles keys: `s` start, `y/n/f/t` end, `c` quit<br>• Collects trial times<br>• Writes a 7-column CSV | key code → `output_data` list → `results/<condition>/<condition>_participant_<p>.csv` | pandas | `controller.py` `TaskController.experiment_trial_logic`, `save_output_data` | Logic with file I/O; testable with `tmp_path` |
| C17 | **Visualization** | • Draws boxes, labels, target box, obstacle marker and HUD<br>• Shows depth side by side | `im0`, `list[bb]`, target, depth → annotated image / window | `yolov5.utils.plots.Annotator`, `midas/run.py` `create_side_by_side`, cv2 GUI | `controller.py` `experiment_loop` 621–656; `experiment.py` `render`, `draw_text`, `wait_screen`, `write_annotated` | I/O (GUI); `draw_text` is pure on arrays |
| C18 | **Calibration + paradigm scripts** | • `1.` participant tunes each motor (5–100, steps of 5) → calibration JSON<br>• `2.` shape-drawing localization task via `get_intensity`<br>• `3.`–`5.` copies of `master.py` with hard-coded parameters | keyboard → `results/calibration/calibration_participant_<p>.json` `{bottom,top,left,right}` | `keyboard` lib, pybelt, C10, C1 path | `aibox/paradigm/1. bracelet_calibration.py` (`calibrate_intensity`), `2. localization_task.py` (`draw_shapes_bracelet`), `3. grasping_task.py`, `4. multiple_objects_task.py`, `5. depth_navigation_task.py`; empty: `partial_occlusion_task.py`, `restricted_exploration_task.py` | I/O scripts |
| C19 | **Label tables + model export** | • Maps COCO IDs to names<br>• Exports YOLO models to TFLite for the Android app | — / saved_model → `.tflite` | TensorFlow, `tflite_support` (not in `requirements.txt`) | `aibox/labels.py` `coco_labels`; `aibox/egohands_labels.txt`; `aibox/app_export.py` | Data / offline tool |
| C20 | **flobox blindfolded experiment** | • Older manual study, no CV<br>• Plays fixed direction patterns on the bracelet<br>• Logs to CSV | keyboard → belt, CSV | pybelt, pygame, pynput | `flobox/Experiment/tactile_exp_original.py`, `connect.py`, `keys.py` | I/O script; out of scope for shared components |

### Navigation state machine (C13) in detail

```mermaid
flowchart TD
    START(["Frame: choose_detection<br/>→ hand bb, target bb"]) --> HM{"Hand found?"}
    HM -- no --> RESET["Reset frozen,<br/>is_inside, is_touched"]
    HM -- yes --> HT
    RESET --> HT{"Hand and target<br/>both found?"}

    HT -- yes --> OB{"Depth map, obstacle<br/>between hand and target,<br/>and roi_min_y ≤ 5?"}
    OB -- yes --> BACK["<b>Move back</b><br/>stop_vibration + pulse mask 0b101000,<br/>intensity 30<br/>→ (False, None)"]
    OB -- no --> GR{"check_overlap:<br/>hand center inside target?"}
    GR -- yes --> GRASP["<b>Grasp</b><br/>stop_vibration + pulse mask 0b111100,<br/>intensity always 50; vibrate = False<br/>→ (True, None)"]
    GR -- no --> GUIDE["<b>Guide</b><br/>4 continuous commands:<br/>right→120, left→45, top→90, bottom→60<br/>→ (False, target)"]

    HT -- no --> TO{"Target only?"}
    TO -- yes --> SEARCH["<b>Search</b><br/>pulse at angle 60, intensity ≥ 20,<br/>once per searching cycle,<br/>re-armed every 50 frames<br/>→ (False, target)"]
    TO -- no --> STOP["<b>Stop</b><br/>stop_vibration<br/>→ (False, None)"]
```

## Data flow

Each box is one component (C-number from the table) with its single responsibility. Boxes are grouped by layer; solid arrows carry data, dotted arrows mean "drives / calls".

```mermaid
flowchart TD
    subgraph OFF["Offline (before the session)"]
      C18["<b>C18 Calibration</b><br/>participant tunes each motor"]
      C19["<b>C19 Model export</b><br/>YOLO → TFLite for Android<br/>(not in the loop)"]
    end

    subgraph ORCH["Orchestration: owns the loop and the session"]
      C1["<b>C1 CLI launcher</b><br/>master.py: flags, calibration, belt"]
      C2["<b>C2 TaskController</b><br/>old flow: one condition, per-frame loop"]
      C14["<b>C14 ExperimentController</b><br/>new flow: blocks, trials, logging"]
    end

    subgraph IN["Input"]
      CAM[("Camera")]
      C3["<b>C3 Frame source</b><br/>reads frames on a thread"]
    end

    subgraph PER["Perception: what is in the frame and where"]
      C4["<b>C4 Detection</b><br/>objects + hands (YOLOv5 ×2)"]
      C5["<b>C5 Tracker</b><br/>stable IDs across frames<br/>(multiple_objects only)"]
      C6["<b>C6 Normalizer</b><br/>everything → bb[8]"]
      C7["<b>C7 Depth estimator</b><br/>depth map (UniDepth / MiDaS)"]
      C8["<b>C8 BB depth</b><br/>mean depth per box"]
    end

    subgraph GUI["Guidance: BraceletController, decides what the hand should feel"]
      C13["<b>C13 Navigation state machine</b><br/>move back / grasp / guide / search / stop"]
      C9["<b>C9 Selection</b><br/>pick one hand + one target"]
      C12["<b>C12 Obstacle avoidance</b><br/>detour point (depth task only)"]
      C10["<b>C10 Guidance geometry</b><br/>direction → 4 motor intensities"]
      C11["<b>C11 Overlap check</b><br/>grasp? freeze target box"]
    end

    subgraph OUT["Output and record"]
      C15["<b>C15 Belt I/O</b><br/>pybelt over BLE / USB"]
      BR(("Vibration<br/>bracelet"))
      C17["<b>C17 Visualization</b><br/>annotated window, keys"]
      C16["<b>C16 Trial logic + logs</b><br/>CSV / JSON / video"]
    end

    C18 -- "calibration JSON<br/>(intensity per motor)" --> C1
    C18 -- "calibration JSON" --> C14
    C1 -. "builds + runs" .-> C2
    C2 -. "per frame" .-> PER
    C14 -. "per frame (reuses C4–C8)" .-> PER
    C2 -. "per frame" .-> C13
    C14 -. "new instance per trial" .-> C13

    CAM --> C3
    C3 -- "frame im0" --> C4
    C4 -- "boxes, conf, class" --> C5
    C4 -- "boxes (no tracker)" --> C6
    C5 -- "boxes + track ID" --> C6
    C3 -- "frame im0" --> C7
    C6 -- "list of bb" --> C8
    C7 -- "depth map" --> C8
    C8 -- "list of bb with depth<br/>+ depth map" --> C13

    C13 --> C9
    C9 -- "hand, target" --> C12
    C9 -- "hand, target" --> C11
    C12 -- "detour point" --> C10
    C9 -- "hand, target" --> C10
    C10 -- "4 intensities" --> C13
    C11 -- "grasp, frozen box" --> C13

    C13 -- "vibration / pulse / stop" --> C15
    C15 --> BR
    C13 -- "grasped, target" --> C17
    C17 -- "keys s / y / n / f / t / c" --> C16
    C16 -. "next trial / quit" .-> ORCH
```

## Entry points and config

| Entry | Start | Main loop | Flags / config |
|---|---|---|---|
| `aibox/experiment.py` (**current**, latest commit) | `cd aibox && python experiment.py -p <id> [...]` | `ExperimentController.run_session` → `run_block` → `_run_block` (`while i < len(trials)`) | `-p/--participant` (required), `--trials`, `--block_size`, `--orders` (e.g. `ATA`), `-m/--metric` (UniDepth vs MiDaS, default true), `--mock_navigate` (skip belt), `--source` (default `"1"`), `--time_limit`, `--shuffle_targets`, `--seed`, `--save_video {none,raw,annotated,both}`, `--video_fps`, `--no_frame_log`. Interactive prompts fill in missing trials/blocks/orders. The task order is fixed: grasping → multiple_objects → depth_navigation |
| `aibox/master.py` (older) | `cd aibox && python master.py -p <id> -c {grasping,multiple_objects,depth_navigation} [-m] [--mock_navigate]` | `TaskController.experiment_loop` (`for frame, ... in enumerate(self.dataset)`) | The condition switches the tracker (multiple_objects) and the depth estimator (depth_navigation). Hard-coded: source `'1'`, `conf_thres=0.7`, `iou_thres=0.45`, `classes_obj=[1,39,40,41,42,45,46,47,58,74]`, `classes_hand=[0,1]`, targets (5 objects ×2 for grasping, else `bottle`×5), tracker `max_age=60`, `n_init=5` |
| `aibox/paradigm/1. bracelet_calibration.py` | `python "paradigm/1. bracelet_calibration.py"` | `calibrate_intensity` loop (keyboard up/down/y) | participant hard-coded to `0` → JSON in `results/calibration/` |
| `aibox/paradigm/2.–5.` | run directly; they `os.chdir` to `aibox/` | as `master.py` | all parameters hard-coded (participant `'1'` / `'0'`) |
| `aibox/auto_connect.py` | `python auto_connect.py` | — | belt connection smoke test |
| `aibox/app_export.py` | `python app_export.py --hands hand_saved_model --output hands.tflite` | — | TFLite export |
| `flobox/Experiment/tactile_exp_original.py` | `python tactile_exp_original.py` | `main()` | — |
