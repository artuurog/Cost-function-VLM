"""
execution.py
============
Closed-loop execution of a learned task (Sec. III-E).

1. The eye-in-hand camera observes the workspace; the VLM locates the objects
   and target locations of the learned task and their positions are expressed
   in the robot frame (perception output).
2. Task adaptation: the VLM adapts the learned PDDL problem and plan to the
   observed scene (vlm/vlm_plan_adapter.py); the PDDL validator checks the
   adapted problem and plan and has the VLM repair them (vlm/pddl_validator.py).
3. Each plan action is mapped to a robot atomic skill. For grasp and drop the
   VLM identifies the grasp / placement point in the camera image; the point
   is deprojected with the depth measurement, transformed into the robot frame
   and reached by a position-based visual-servo loop, with a vertical
   end-effector whose yaw comes from the PCA of the object mask.
4. After each action the observed scene is compared with the expected one; on
   a discrepancy, execution stops and the plan is regenerated from the
   updated observation.

The robot controller must answer the GET_POSE query of the bridge socket
protocol (see bridge/pddl2rapid.py).
"""

from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

_SRC = Path(__file__).resolve().parents[1]
for _folder in ("utils", "vlm", "bridge"):
    sys.path.insert(0, str(_SRC / _folder))

import pddl_validator as validator                                     # noqa: E402
import vlm_plan_adapter as adapter                                     # noqa: E402
from pddl2rapid import (                                               # noqa: E402
    PDDLAction, PDDLPlanParser, PoseRegistry, Position, Quaternion,
    RAPIDCommandBuilder, RobotSocketClient, RobotTarget,
)
from perception import (                                               # noqa: E402
    Observation, RealSenseCamera, camera_to_base, deproject, grasp_yaw,
    pose_to_matrix, vertical_quaternion, vlm_point, vlm_scene_matches,
)
from utils import Sam2Segmenter                                        # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# User settings
# ─────────────────────────────────────────────────────────────────────────────

DOMAIN_FILE  = "results/pddl/sorting_task_domain.pddl"   # learned task (vlm_learning.py)
PROBLEM_FILE = "results/pddl/sorting_task_problem.pddl"
PLAN_FILE    = "results/pddl/sorting_task_planner.pddl"
TEMPLATES_DIR = "pddl/templates"
POSE_CONFIG  = "src/bridge/pose_config.yaml"      # orientation descriptors for orient

ROBOT_HOST = "192.168.125.1"
ROBOT_PORT = 5000

HF_TOKEN  = ""                       # HuggingFace access token ("hf_...")
VLM_MODEL = "allenai/Molmo2-8B"
SAM2_MODEL = "facebook/sam2.1-hiera-small"

# 4x4 hand-eye calibration of the eye-in-hand camera: T_tcp_cam, translation in mm
HAND_EYE_FILE = "calibration/T_tcp_cam.npy"

OBSERVATION_HEIGHT_MM = 300.0  # TCP height from which the camera observes the workspace
APPROACH_CLEARANCE_MM = 50.0   # height above grasp / placement points while servoing
SERVO_TOLERANCE_MM    = 2.0    # visual-servo convergence threshold (xy error)
SERVO_MAX_ITERATIONS  = 10
MAX_REPLANS           = 3      # plan regenerations allowed during one execution
SPEED, ZONE = "v100", "fine"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def problem_objects(problem_text: str) -> list[str]:
    """Object names declared in the (:objects ...) section of a PDDL problem."""
    match = re.search(r"\(:objects(.*?)\)", problem_text, re.DOTALL | re.IGNORECASE)
    if match is None:
        return []
    body = re.sub(r";[^\n]*", "", match.group(1))
    names = re.sub(r"-\s*\S+", " ", body).split()            # drop "- type"
    return [n for n in names if n.lower() != "gofa_robot"]


def parse_actions(lines: list[str]) -> list[PDDLAction]:
    """Grounded action strings '(name arg ...)' -> PDDLAction list."""
    actions = []
    for line in lines:
        match = PDDLPlanParser._ACTION_RE.match(line.strip())
        if match is None:
            raise ValueError(f"Not a grounded PDDL action: {line!r}")
        actions.append(PDDLAction(match.group(1).lower(), match.group(2).split()))
    return actions


def readable(symbol: str) -> str:
    """PDDL symbol -> words for the VLM ('red_block' -> 'red block')."""
    return symbol.replace("_", " ")


# ─────────────────────────────────────────────────────────────────────────────
# Executor
# ─────────────────────────────────────────────────────────────────────────────

class ClosedLoopExecutor:
    """Owns the camera, the robot connection and the segmentation model."""

    def __init__(self, camera: RealSenseCamera, robot: RobotSocketClient,
                 segmenter: Sam2Segmenter, poses: PoseRegistry, T_tcp_cam: np.ndarray):
        self.camera    = camera
        self.robot     = robot
        self.segmenter = segmenter
        self.poses     = poses
        self.T_tcp_cam = T_tcp_cam
        self.rapid     = RAPIDCommandBuilder()

    # ── robot ────────────────────────────────────────────────────────────────

    def _tcp(self) -> tuple[np.ndarray, np.ndarray]:
        position, q = self.robot.get_pose()
        return (np.array([position.x, position.y, position.z]),
                np.array([q.w, q.x, q.y, q.z]))

    def _move_l(self, position_mm: np.ndarray, q_wxyz: np.ndarray) -> None:
        target = RobotTarget(Position(*map(float, position_mm)), Quaternion(*map(float, q_wxyz)))
        self.robot.send_command(self.rapid.move_l(target, SPEED, ZONE))

    def observe(self) -> Observation:
        """
        Raise the TCP to the observation height, so that the workspace is in
        the camera's field of view, and capture an RGB-D frame.
        """
        tcp_position, tcp_q = self._tcp()
        if tcp_position[2] < OBSERVATION_HEIGHT_MM:
            self._move_l(np.array([*tcp_position[:2], OBSERVATION_HEIGHT_MM]), tcp_q)
        return self.camera.capture()

    # ── perception ───────────────────────────────────────────────────────────

    def _locate(self, obs: Observation, description: str,
                T_base_tcp: np.ndarray) -> tuple[np.ndarray, tuple]:
        """Robot-frame point [mm] and pixel of what the VLM points to."""
        u, v = vlm_point(obs.color, description, HF_TOKEN, VLM_MODEL)
        p_cam = deproject(u, v, obs.depth_m, obs.intrinsics)
        return camera_to_base(p_cam, T_base_tcp, self.T_tcp_cam), (u, v)

    def servo_to(self, description: str, use_mask_yaw: bool) -> tuple[np.ndarray, np.ndarray]:
        """
        Position-based visual servoing: observe, locate the target, move the
        vertical end-effector above it, and repeat until the xy error is below
        SERVO_TOLERANCE_MM. Returns the target point in the robot frame [mm]
        and the end-effector orientation to reach it with.
        """
        obs = self.observe()
        for _ in range(SERVO_MAX_ITERATIONS):
            tcp_position, tcp_q = self._tcp()
            T_base_tcp = pose_to_matrix(tcp_position, tcp_q)
            target, pixel = self._locate(obs, description, T_base_tcp)

            q = tcp_q
            if use_mask_yaw:
                mask = self.segmenter.segment_point(obs.color, pixel)
                R_base_cam = (T_base_tcp @ self.T_tcp_cam)[:3, :3]
                q = vertical_quaternion(grasp_yaw(mask, R_base_cam))

            if np.linalg.norm(target[:2] - tcp_position[:2]) <= SERVO_TOLERANCE_MM:
                return target, q
            self._move_l(target + [0.0, 0.0, APPROACH_CLEARANCE_MM], q)
            obs = self.camera.capture()
        raise RuntimeError(f"Visual servoing to {description!r} did not converge.")

    # ── atomic skills ────────────────────────────────────────────────────────

    def execute(self, action: PDDLAction) -> None:
        match action.name:
            case "grasp":
                self._pick_or_place(f"the grasp point of the {readable(action.params[1])}",
                                    use_mask_yaw=True, gripper=self.rapid.egp_close())
            case "drop":
                self._pick_or_place(f"the placement point at the {readable(action.params[-1])}",
                                    use_mask_yaw=False, gripper=self.rapid.egp_open())
            case "move":
                self.servo_to(f"the {readable(action.params[-1])}", use_mask_yaw=False)
            case "orient":
                orientation = next(p for p in action.params if self.poses.has_orientation(p))
                q = self.poses.get_orientation(orientation)
                tcp_position, _ = self._tcp()
                self._move_l(tcp_position, np.array([q.w, q.x, q.y, q.z]))
            case "gripper_open":
                self.robot.send_command(self.rapid.egp_open())
            case "gripper_close":
                self.robot.send_command(self.rapid.egp_close())
            case _:
                raise ValueError(f"'{action.name}' is not a robot atomic skill.")

    def _pick_or_place(self, description: str, use_mask_yaw: bool, gripper: str) -> None:
        """Servo above the point, descend to its height, actuate the gripper, retract."""
        target, q = self.servo_to(description, use_mask_yaw)
        self._move_l(target, q)
        self.robot.send_command(gripper)
        self._move_l(target + [0.0, 0.0, APPROACH_CLEARANCE_MM], q)

    # ── task loop ────────────────────────────────────────────────────────────

    def adapt(self, obs: Observation, domain: str, problem: str, plan: str,
              templates: dict) -> tuple[str, list[PDDLAction]]:
        """
        Task adaptation of the learned problem and plan to the observed scene,
        followed by PDDL validation and repair of the adapted problem and plan.
        """
        T_base_tcp = pose_to_matrix(*self._tcp())
        positions = {}                         # robot-frame positions [mm]
        for name in problem_objects(problem):
            try:
                point, _ = self._locate(obs, f"the {readable(name)}", T_base_tcp)
            except ValueError as exc:          # not visible, e.g. held in the gripper
                print(f"[Perception] {name} not located: {exc}")
                continue
            positions[name] = tuple(round(float(c), 1) for c in point)
        with tempfile.TemporaryDirectory() as tmp:
            image_path = str(Path(tmp) / "workspace.jpg")
            cv2.imwrite(image_path, obs.color)
            problem, actions = adapter.adapt_task(image_path, positions, domain,
                                                  problem, plan, templates)
            _, problem, plan, report = validator.repair(
                domain, problem, "\n".join(actions),
                scene_image=image_path, freeze_domain=True,
            )
        if not report.is_clean:
            raise RuntimeError(f"The adapted plan is not valid:\n{report.to_text()}")
        return problem, parse_actions(adapter.extract_plan_actions(plan))

    def run(self, domain: str, problem: str, plan: str, templates: dict) -> None:
        problem, actions = self.adapt(self.observe(), domain, problem, plan, templates)
        replans = 0
        while actions:
            action = actions.pop(0)
            print(f"[Exec] {action}")
            self.execute(action)

            obs = self.observe()
            expected = f"the robot has just completed the action {action}"
            if vlm_scene_matches(obs.color, expected, HF_TOKEN, VLM_MODEL):
                continue
            if replans == MAX_REPLANS:
                raise RuntimeError(f"Scene discrepancy after {action}; replanning limit reached.")
            replans += 1
            print(f"[Exec] Scene discrepancy after {action}: regenerating the plan.")
            remaining = "\n".join(repr(a) for a in actions)
            problem, actions = self.adapt(obs, domain, problem, remaining, templates)
        print("[Exec] Plan completed.")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    # the adapter and the validator read their VLM settings from module constants
    adapter.HF_TOKEN, adapter.VLM_MODEL = HF_TOKEN, VLM_MODEL
    validator.API_KEY, validator.MODEL_NAME = HF_TOKEN, VLM_MODEL
    domain, problem, plan = (Path(f).read_text(encoding="utf-8")
                             for f in (DOMAIN_FILE, PROBLEM_FILE, PLAN_FILE))

    with RealSenseCamera() as camera, RobotSocketClient(ROBOT_HOST, ROBOT_PORT) as robot:
        executor = ClosedLoopExecutor(
            camera, robot, Sam2Segmenter(SAM2_MODEL),
            PoseRegistry(Path(POSE_CONFIG)), np.load(HAND_EYE_FILE),
        )
        executor.run(domain, problem, plan, adapter.load_templates(TEMPLATES_DIR))


if __name__ == "__main__":
    main()
