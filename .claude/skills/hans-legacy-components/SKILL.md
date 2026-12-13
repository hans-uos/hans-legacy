---
name: hans-legacy-components
description: Map of hans-legacy's aibox/ components C1–C20, with their files, line ranges, inputs/outputs and whether each is pure or does I/O. Use when picking up a test or refactor ticket, when a ticket names a C-number, or to find where a piece of the pipeline (detection, tracking, depth, guidance, bracelet, experiment flow) lives.
---

# hans-legacy components

Pipeline: camera → YOLOv5 → optional StrongSORT / depth → guidance → bracelet.

| # | Component | Where | Pure? |
|---|---|---|---|
| C1 | CLI launcher | `master.py` | I/O |
| C2 | TaskController, old per-frame loop | `controller.py` | I/O |
| C3 | Frame source | `yolov5/.../dataloaders.py`, `experiment.py` `Camera` | I/O |
| C4 | Object + hand detection | `controller.py`, `experiment.py` `perceive` | I/O |
| C5 | Tracker (StrongSORT) | `controller.py`, `experiment.py` | I/O |
| C6 | Detection normalizer | inline in `controller.py` + `experiment.py` | pure, not extracted |
| C7 | Depth estimator | `unidepth_estimator.py`, `midas_estimator.py` | I/O |
| C8 | BB depth assignment | `controller.py` `bbs_to_depth`, `get_depth` | pure |
| C9 | Target / hand selection | `bracelet.py` `choose_detection` | pure |
| C10 | Guidance geometry | `bracelet.py` `get_intensity` | pure |
| C11 | Overlap / grasp check | `bracelet.py` `check_overlap` | pure |
| C12 | Obstacle avoidance | `resources/depth_navigation_functions.py` | pure + `cv2.imshow` |
| C13 | Navigation state machine | `bracelet.py` `navigate_hand` | mixed, fake the belt |
| C14 | ExperimentController, new flow | `experiment.py` | mixed |
| C15 | Belt I/O | `bracelet.py` `connect_belt`, `auto_connect.py` | I/O |
| C16 | Trial logic + CSV, old flow | `controller.py` | file I/O |
| C17 | Visualization | `controller.py`, `experiment.py` `render` | I/O |
| C18 | Calibration + paradigm scripts | `paradigm/` | I/O |
| C19 | Labels + TFLite export | `labels.py`, `app_export.py` | offline |
| C20 | flobox study | `flobox/` | out of scope |

For the line ranges, inputs and outputs, the C13 state diagram, the data flow and the entry points, read [references/components.md](references/components.md).

Keep this skill up to date: when a refactor moves code, fix the table and the line numbers in the same PR.
