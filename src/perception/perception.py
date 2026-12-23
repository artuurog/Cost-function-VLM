"""
perception.py
=============
Perception during execution (Sec. III-E). The eye-in-hand RealSense D435
observes the workspace; for each pick or place operation the VLM identifies
the grasp or placement point in the camera image, its 3D position is recovered
from the depth measurement and transformed into the robot base frame. The
end-effector stays vertical; its yaw comes from a PCA of the object's
segmentation mask, with the gripper closing along the mask's minor axis.

Units: camera-frame points in metres, robot-frame points in millimetres,
quaternions in ABB order [qw, qx, qy, qz].
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass

import cv2
import numpy as np

HF_ROUTER_BASE_URL = "https://router.huggingface.co/v1"


# ─────────────────────────────────────────────────────────────────────────────
# Camera
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics of the color stream, in pixels."""
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class Observation:
    """One RGB-D frame of the eye-in-hand camera, depth aligned to color."""
    color:      np.ndarray          # (H, W, 3) BGR
    depth_m:    np.ndarray          # (H, W) depth in metres, 0 where invalid
    intrinsics: CameraIntrinsics


class RealSenseCamera:
    """Eye-in-hand RealSense D435: aligned color + depth frames."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30):
        import pyrealsense2 as rs

        self._rs = rs
        self._pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        profile = self._pipeline.start(config)
        self._depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self._align = rs.align(rs.stream.color)
        color = profile.get_stream(rs.stream.color).as_video_stream_profile()
        i = color.get_intrinsics()
        self.intrinsics = CameraIntrinsics(fx=i.fx, fy=i.fy, cx=i.ppx, cy=i.ppy)

    def capture(self) -> Observation:
        frames = self._align.process(self._pipeline.wait_for_frames())
        color = np.asanyarray(frames.get_color_frame().get_data()).copy()
        depth = np.asanyarray(frames.get_depth_frame().get_data()) * self._depth_scale
        return Observation(color=color, depth_m=depth.astype(np.float64),
                           intrinsics=self.intrinsics)

    def close(self) -> None:
        self._pipeline.stop()

    def __enter__(self) -> "RealSenseCamera":
        return self

    def __exit__(self, *_) -> None:
        self.close()


# ─────────────────────────────────────────────────────────────────────────────
# Geometry
# ─────────────────────────────────────────────────────────────────────────────

def deproject(u: float, v: float, depth_m: np.ndarray,
              intrinsics: CameraIntrinsics) -> np.ndarray:
    """3D point [m] in the camera frame of pixel (u, v), from its depth measurement."""
    row, col = int(round(v)), int(round(u))
    if not (0 <= row < depth_m.shape[0] and 0 <= col < depth_m.shape[1]):
        raise ValueError(f"Pixel ({u:.0f}, {v:.0f}) is outside the depth image.")
    z = float(depth_m[row, col])
    if z <= 0.0:
        raise ValueError(f"No valid depth measurement at pixel ({u:.0f}, {v:.0f}).")
    return np.array([(u - intrinsics.cx) * z / intrinsics.fx,
                     (v - intrinsics.cy) * z / intrinsics.fy,
                     z])


def quaternion_to_matrix(q_wxyz: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix of a unit quaternion [qw, qx, qy, qz]."""
    w, x, y, z = np.asarray(q_wxyz, dtype=np.float64) / np.linalg.norm(q_wxyz)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ])


def pose_to_matrix(position_mm: np.ndarray, q_wxyz: np.ndarray) -> np.ndarray:
    """4x4 homogeneous transform (translation in mm) of a position + quaternion."""
    T = np.eye(4)
    T[:3, :3] = quaternion_to_matrix(q_wxyz)
    T[:3, 3] = position_mm
    return T


def camera_to_base(p_cam_m: np.ndarray, T_base_tcp: np.ndarray,
                   T_tcp_cam: np.ndarray) -> np.ndarray:
    """
    Camera-frame point [m] -> robot base frame [mm].

    T_base_tcp : current TCP pose reported by the robot (mm)
    T_tcp_cam  : hand-eye calibration of the eye-in-hand camera (mm)
    """
    p_cam_mm = np.append(np.asarray(p_cam_m) * 1000.0, 1.0)
    return (T_base_tcp @ T_tcp_cam @ p_cam_mm)[:3]


def grasp_yaw(mask: np.ndarray, R_base_cam: np.ndarray) -> float:
    """
    Yaw [rad] about the base z axis of the gripper closing direction.

    PCA of the pixel coordinates of the segmentation mask: the eigenvector of
    the largest eigenvalue of their covariance is the object's major axis; the
    gripper closes along the minor axis, which is mapped into the robot frame.
    """
    rows, cols = np.nonzero(mask)
    if len(rows) < 2:
        raise ValueError("Segmentation mask is empty: cannot estimate the yaw.")
    coords = np.stack([cols, rows], axis=1).astype(np.float64)   # (x, y) image axes
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(coords, rowvar=False))
    minor_axis = eigenvectors[:, np.argmin(eigenvalues)]          # closing direction
    direction = R_base_cam @ np.array([minor_axis[0], minor_axis[1], 0.0])
    return float(np.arctan2(direction[1], direction[0]))


def vertical_quaternion(yaw: float) -> np.ndarray:
    """
    ABB quaternion [qw, qx, qy, qz] of a vertical end-effector (tool z axis
    pointing down) rotated by *yaw* about the base z axis.
    """
    half = yaw / 2.0
    q_yaw  = np.array([np.cos(half), 0.0, 0.0, np.sin(half)])
    q_down = np.array([0.0, 1.0, 0.0, 0.0])                       # 180 deg about x
    w1, x1, y1, z1 = q_yaw
    w2, x2, y2, z2 = q_down
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


# ─────────────────────────────────────────────────────────────────────────────
# VLM: pointing and scene verification
# ─────────────────────────────────────────────────────────────────────────────

_POINT_RE = re.compile(r"\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)")


def _ask_vlm(image_bgr: np.ndarray, prompt: str, hf_token: str, model: str,
             max_tokens: int) -> str:
    """One image + text question to the VLM through the HuggingFace router."""
    from openai import OpenAI

    ok, jpeg = cv2.imencode(".jpg", image_bgr)
    if not ok:
        raise ValueError("Could not encode the camera image.")
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode("utf-8")
    client = OpenAI(base_url=HF_ROUTER_BASE_URL, api_key=hf_token)
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": url}},
        ]}],
        max_tokens=max_tokens,
        temperature=0,
    )
    return completion.choices[0].message.content or ""


def vlm_point(image_bgr: np.ndarray, target: str, hf_token: str, model: str) -> tuple:
    """
    Pixel (u, v) that the VLM identifies for *target*, e.g. "the grasp point
    of the red block" or "the placement point inside the blue container".
    """
    h, w = image_bgr.shape[:2]
    answer = _ask_vlm(
        image_bgr,
        f"Point to {target}. The image is {w}x{h} pixels. Answer only with the "
        "pixel coordinates of that point, in the form (u, v).",
        hf_token, model, max_tokens=50,
    )
    match = _POINT_RE.search(answer)
    if match is None:
        raise ValueError(f"The VLM returned no point for {target!r}: {answer!r}")
    u, v = float(match.group(1)), float(match.group(2))
    if not (0 <= u < w and 0 <= v < h):
        raise ValueError(f"The VLM point ({u}, {v}) for {target!r} is outside the image.")
    return u, v


def vlm_scene_matches(image_bgr: np.ndarray, expected: str, hf_token: str,
                      model: str) -> bool:
    """True when the VLM confirms that the image shows the *expected* scene state."""
    answer = _ask_vlm(
        image_bgr,
        f"Expected state of the workspace: {expected}. Does the image show this "
        "state? Answer only 'yes' or 'no'.",
        hf_token, model, max_tokens=5,
    )
    return answer.strip().lower().startswith("yes")
