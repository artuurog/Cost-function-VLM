# Interaction-Aware Keyframes for Vision-Language Robot Task Learning

Code for the paper "Interaction-Aware Keyframes for Vision-Language Robot Task Learning". From a single RGB human demonstration, a hand-object interaction cost selects keyframes; a VLM turns them into a PDDL task representation that is executed by an ABB CRB 15000 robot.

<p align="center">
  <img src="media/Graphical abstract.png" alt="Method overview" width="750"/>
</p>

## Pipeline

1. `src/tracking/track_combined.py`: VLM object listing, GroundingDINO detection, MediaPipe hand tracking and SAM 2 segmentation → `results/tracking_results.txt`
2. `src/keyframes/cost_function.py`: cost terms and total cost `J_i(t)` (Eqs. 1–11) → `results/cost_function.txt`
3. `src/keyframes/interaction_prob.py`: interaction scores `S_i(t)` (Eqs. 12–14), smoothing and keyframe selection → `results/interaction_probability.txt`
4. `src/keyframes/keyframes.py`: keyframe images → `results/keyframes/`
5. `src/vlm/vlm_learning.py`: keyframes → PDDL domain, problem and plan
6. `src/vlm/pddl_validator.py`: PDDL validation and repair
7. `src/vlm/vlm_plan_adapter.py`: plan adaptation to the current workspace
8. `src/bridge/pddl2rapid.py`: plan → ABB RAPID commands over TCP/IP

Plan actions are the robot atomic skills `grasp`, `move`, `drop`, `orient`, `gripper_open` and `gripper_close`.

## Repository structure

```
src/
  tracking/     track_combined.py, track_hands.py, track_objects.py
  keyframes/    cost_function.py, interaction_prob.py, keyframes.py
  vlm/          vlm_learning.py, pddl_validator.py, vlm_plan_adapter.py
  bridge/       pddl2rapid.py, pose_config.yaml
  occlusion/    occlusion.py
  utils/        utils.py
  robot_code/   ABB RAPID modules, one per task
pddl/           reference PDDL: bowl, insertion, sorting, stacking, tool
media/          figures
environment.yml
```

## Installation

```bash
conda env create -f environment.yml
conda activate cost-function-vlm
```

If packages are installed with `pip install --user` for Python 3.11, set `PYTHONNOUSERSITE=1` before creating the environment.

VLM calls use `allenai/Molmo2-8B` through the HuggingFace router (`https://router.huggingface.co/v1`) and need a HuggingFace token.

## Usage

Each script is run directly (`python src/<folder>/<script>.py`) and is configured by the constants at its top:

| Script | Main settings |
|---|---|
| `track_combined.py` | `VIDEO_PATH`, `HF_TOKEN`, `VLM_MODEL`, `DINO_THRESHOLD`, `REDETECT_EVERY`, `SAM2_MODEL`, `MAX_HANDS`, `DUPLICATE_FRAME_THRESHOLD`, `DISPLAY`, `SKIP_FRAMES` |
| `cost_function.py` | `TRACKING_RESULTS_PATH`, `COST_OUTPUT_PATH` |
| `interaction_prob.py` | `COST_FILE_PATH`, `OUTPUT_PATH`, `SG_WINDOW_LENGTH`, `SG_POLYORDER` |
| `keyframes.py` | `VIDEO_PATH`, `PROBABILITY_FILE`, `OUTPUT_DIR`, `EXTRACTION_MODE` |
| `vlm_learning.py` | `INFERENCE_MODE`, `HF_API_KEY`, `MODEL_NAME`, `KEYFRAMES_DIR`, `OUTPUT_DIR`, `TASK_NAME` |
| `pddl_validator.py` | `DOMAIN_FILE`, `PROBLEM_FILE`, `PLAN_FILE`, `API_KEY`, `MAX_REPAIR_ROUNDS` |
| `vlm_plan_adapter.py` | `WORKSPACE_IMAGE`, `DOMAIN_FILE`, `PROBLEM_FILE`, `OUTPUT_PLAN`, `HF_TOKEN` |
| `occlusion.py` | `IMAGE_PATH`, `SAVE_PATH`, `OCCLUSION_PERCENTAGE`, `NUM_PATCHES` |

`track_hands.py` and `pddl2rapid.py` take command-line arguments (`--help`):

```bash
python src/bridge/pddl2rapid.py --planner pddl/tool/tool_usage_planner.pddl \
    --config src/bridge/pose_config.yaml --host 192.168.125.1 --port 5000 [--dry-run]
```

`pose_config.yaml` maps PDDL location and orientation names to robot poses.

## File formats

`tracking_results.txt`, one block per frame:

```
# FPS: 30.00
# num_hands: 1
FRAME 0 t=33.333
HAND Right <x> <y> <kp0x> <kp0y> ... <kp20x> <kp20y> <bx1> <by1> <bx2> <by2> <label>=<overlap_px> ...
OBJECT <label> <cx> <cy> <bx1> <by1> <bx2> <by2> <mask_area_px>
```

`cost_function.txt`: one block per object, columns `frame_idx timestamp_ms` and, per hand `m`, `h<m>_detected h<m>_phi_d h<m>_phi_v h<m>_phi_dir h<m>_phi_obj h<m>_phi_comp h<m>_phi_enc h<m>_phi_couple h<m>_J`.

`interaction_probability.txt`: one block per object with the raw and smoothed score, followed by the keyframe table `rank frame_idx timestamp_ms object probability`.

Keyframe images: `keyframe_<rank>_frame<frame_idx>_<object>.jpg`.

## Dataset

The human video demonstrations are available [here](https://huggingface.co/datasets/artuurog/Cost-function-VLM-dataset).
