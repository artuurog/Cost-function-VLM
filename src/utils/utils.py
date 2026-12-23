import base64
import io
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from openai import OpenAI
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# MediaPipe setup
# ─────────────────────────────────────────────────────────────────────────────

MP_HANDS = mp.solutions.hands

# Indices of the 5 fingertip keypoints (thumb, index, middle, ring, pinky)
FINGERTIP_INDICES = [4, 8, 12, 16, 20]


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class HandData:
    """
    All tracking data for a single hand in a single frame.

    Attributes
    ----------
    handedness : "Left" or "Right"
    keypoints  : (21, 2) float32 array of pixel coordinates
    bbox       : (x1, y1, x2, y2) bounding box in pixels
    overlap    : object label -> |M_h ∩ M_oi|, the pixel overlap between the
                 SAM2 masks of this hand and of each object; filled in after
                 segmentation (empty until then)
    """

    handedness: str
    keypoints:  np.ndarray   # shape (21, 2)
    bbox:       tuple        # (x1, y1, x2, y2)
    overlap:    dict[str, int] = field(default_factory=dict)

    @property
    def wrist(self) -> np.ndarray:
        """Wrist keypoint (index 0), shape (2,)."""
        return self.keypoints[0]

    @property
    def centroid(self) -> np.ndarray:
        """
        Hand position p_h(t): arithmetic mean of the 21 landmarks and the
        bounding-box center (Sec. III-A), shape (2,). Averaging over all
        located points keeps the estimate stable under partial occlusion.
        """
        x1, y1, x2, y2 = self.bbox
        bbox_center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)
        return np.vstack([self.keypoints, bbox_center]).mean(axis=0)

    @property
    def fingertips(self) -> np.ndarray:
        """Coordinates of the 5 fingertips, shape (5, 2)."""
        return self.keypoints[FINGERTIP_INDICES]

    def hand_spread(self) -> float:
        """
        R(t): mean distance of each keypoint from the wrist (Eq. 5 of the paper).
        Measures how open the hand is.
        """
        dists = np.linalg.norm(self.keypoints[1:] - self.wrist, axis=1)
        return float(np.mean(dists))


@dataclass
class ObjectData:
    """
    Tracking data for a single object in a single frame.

    Attributes
    ----------
    label    : text label assigned by the VLM
    centroid : (cx, cy) pixel position, shape (2,): the detection center
    bbox     : (x1, y1, x2, y2) bounding box in pixels
    area     : |M_oi|, pixel area of the object's SAM2 segmentation mask
    """

    label:    str
    centroid: np.ndarray     # shape (2,)
    bbox:     tuple          # (x1, y1, x2, y2)
    area:     int


@dataclass
class FrameResult:
    """
    Aggregated tracking output for a single video frame.

    Attributes
    ----------
    frame_idx    : 0-based frame index
    timestamp_ms : timestamp in milliseconds
    hands        : list of HandData (one entry per detected hand)
    objects      : list of ObjectData (one entry per tracked object)
    """

    frame_idx:    int
    timestamp_ms: float
    hands:        list   # list[HandData]
    objects:      list   # list[ObjectData]

    def hand_object_distances(self) -> dict:
        """
        Compute pixel-space Euclidean distances between every hand centroid
        and every object centroid (Eq. 1 of the paper).

        Returns
        -------
        dict  { (hand_idx, object_label) -> float distance in pixels }
        """
        dists = {}
        for h_idx, hand in enumerate(self.hands):
            for obj in self.objects:
                d = float(np.linalg.norm(hand.centroid - obj.centroid))
                dists[(h_idx, obj.label)] = d
        return dists


# ─────────────────────────────────────────────────────────────────────────────
# Video utilities
# ─────────────────────────────────────────────────────────────────────────────

def extract_first_frame(
    video_path: str,
) -> tuple[np.ndarray, float, int, int, int]:
    """
    Open a video file and return its first frame together with metadata.

    Parameters
    ----------
    video_path : path to the .mp4 file

    Returns
    -------
    frame   : np.ndarray  BGR frame (H, W, 3)
    fps     : float       frames per second
    total   : int         total number of frames
    frame_w : int         frame width  in pixels
    frame_h : int         frame height in pixels
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: '{video_path}'")

    fps     = cap.get(cv2.CAP_PROP_FPS)
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        raise RuntimeError("Could not read the first frame from the video.")

    print(f"[Video]  {frame_w} x {frame_h} px  |  {fps:.2f} fps  |  {total} frames")
    return frame, fps, total, frame_w, frame_h


# ─────────────────────────────────────────────────────────────────────────────
# VLM — object listing  (HuggingFace router, OpenAI-compatible API)
# ─────────────────────────────────────────────────────────────────────────────

HF_ROUTER_BASE_URL = "https://router.huggingface.co/v1"

_VLM_SYSTEM_PROMPT = (
    "You are an expert object detector specializing in table-top manipulation scenes."
)

_VLM_USER_PROMPT = (
    "Look at this image carefully. "
    "List all distinct objects that are placed on the table surface. "
    "Return ONLY a comma-separated list of short, unique object names. "
    "Do not include any explanation, preamble, or numbering. "
    "Example format:  red block, blue cup, yellow bottle, green bowl"
)


def _encode_frame_base64(frame: np.ndarray) -> str:
    """Convert a BGR OpenCV frame to a base64-encoded JPEG string."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def list_objects_vlm(
    frame:   np.ndarray,
    api_key: str,
    model:   str,
) -> list[str]:
    """
    Parameters
    ----------
    frame   : BGR first frame of the video
    api_key : HuggingFace access token ("hf_...")
    model   : model id served by the router, e.g. "allenai/Molmo2-8B"

    Returns
    -------
    labels : list of object label strings
    """
    client = OpenAI(base_url=HF_ROUTER_BASE_URL, api_key=api_key)
    b64    = _encode_frame_base64(frame)

    print(f"[VLM]  Querying {model} for object labels ...")
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _VLM_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _VLM_USER_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    },
                ],
            },
        ],
        max_tokens=200,
        temperature=0,
    )

    raw    = response.choices[0].message.content.strip()
    labels = [lbl.strip() for lbl in raw.split(",") if lbl.strip()]
    print(f"[VLM]  Detected {len(labels)} object(s): {labels}")
    return labels


# ─────────────────────────────────────────────────────────────────────────────
# GroundingDINO — open-vocabulary object detection
# ─────────────────────────────────────────────────────────────────────────────

# Module-level cache so the model is loaded only once per process
_DINO_PROCESSOR = None
_DINO_MODEL      = None
_DINO_DEVICE     = None


def detect_objects_dino(
    frame:     np.ndarray,
    labels:    list[str],
    threshold: float = 0.30,
) -> dict[str, tuple]:
    """
    Run GroundingDINO on a single frame given a list of text labels.

    Parameters
    ----------
    frame     : BGR frame (numpy array)
    labels    : list of object label strings (from list_objects_vlm)
    threshold : confidence threshold for both box and text scores

    Returns
    -------
    detections : dict  { label -> (cx, cy, x1, y1, x2, y2, score) }
                 One entry per label; the highest-confidence box is kept.
    """
    import torch
    from transformers import (
        AutoProcessor,
        AutoModelForZeroShotObjectDetection,
    )

    global _DINO_PROCESSOR, _DINO_MODEL, _DINO_DEVICE

    # ── Lazy-load model ───────────────────────────────────────────────────────
    if _DINO_PROCESSOR is None:
        _DINO_DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
        model_id       = "IDEA-Research/grounding-dino-base"
        print(f"[DINO]  Loading '{model_id}' on {_DINO_DEVICE} ...")
        _DINO_PROCESSOR = AutoProcessor.from_pretrained(model_id)
        _DINO_MODEL     = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id
        ).to(_DINO_DEVICE)
        print("[DINO]  Model ready.")

    # ── Build text query ──────────────────────────────────────────────────────
    # GroundingDINO expects labels joined with " . " and ending with " ."
    text_query = " . ".join(labels) + " ."

    h, w = frame.shape[:2]
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    inputs = _DINO_PROCESSOR(
        images=pil_img,
        text=text_query,
        return_tensors="pt",
    ).to(_DINO_DEVICE)

    with torch.no_grad():
        outputs = _DINO_MODEL(**inputs)

    results = _DINO_PROCESSOR.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=threshold,
        text_threshold=threshold,
        target_sizes=[(h, w)],
    )[0]

    # ── Build output dict ─────────────────────────────────────────────────────
    detections: dict[str, tuple] = {}
    boxes            = results["boxes"].cpu().numpy()   # (N, 4) xyxy
    scores           = results["scores"].cpu().numpy()  # (N,)
    detected_labels  = results["labels"]                # list[str]

    for box, score, det_label in zip(boxes, scores, detected_labels):
        x1, y1, x2, y2 = box.astype(int)
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        matched = _match_label(det_label, labels)
        if matched is None:
            continue  # skip detections that do not match any VLM label

        # Keep the highest-score detection for each label
        if matched not in detections or score > detections[matched][-1]:
            detections[matched] = (cx, cy, x1, y1, x2, y2, float(score))

    summary = {k: f"score={v[-1]:.2f}" for k, v in detections.items()}
    print(f"[DINO]  Detections: {summary}")
    return detections


def _match_label(detected: str, candidates: list[str]) -> str | None:
    """
    Match a GroundingDINO output phrase to the closest user-provided label.

    Tries exact match first, then substring match in both directions.
    Returns None if no candidate matches.
    """
    d = detected.lower().strip()
    for c in candidates:
        if c.lower().strip() == d:
            return c
    for c in candidates:
        cl = c.lower().strip()
        if cl in d or d in cl:
            return c
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Segmentation  (SAM 2)
# ─────────────────────────────────────────────────────────────────────────────

# Wrist and finger-base landmarks used as positive SAM2 points for the hand.
# Fingertips are left out: during a grasp they lie on the object and would
# pull the object into the hand mask.
HAND_PROMPT_LANDMARKS = [0, 5, 9, 13, 17]


class Sam2Segmenter:
    """
    SAM 2 image segmentation of the tracked objects and hands in one frame.

    The image is encoded once per frame. Each object is prompted with its box
    and its detection center (the detection centers guide the segmentation);
    each hand with its box and the HAND_PROMPT_LANDMARKS points.

    Parameters
    ----------
    model_id : HuggingFace id of a SAM 2 checkpoint, e.g. "facebook/sam2.1-hiera-small"
    """

    def __init__(self, model_id: str):
        import torch
        from transformers import Sam2Model, Sam2Processor

        self._torch     = torch
        self._device    = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[SAM2]  Loading '{model_id}' on {self._device} ...")
        self._processor = Sam2Processor.from_pretrained(model_id)
        self._model     = Sam2Model.from_pretrained(model_id).to(self._device).eval()

    def segment(
        self,
        frame_bgr: np.ndarray,
        boxes:     dict[str, tuple],
        hands:     list[HandData],
    ) -> tuple[dict[str, np.ndarray], list[np.ndarray]]:
        """
        Parameters
        ----------
        frame_bgr : BGR frame
        boxes     : object label -> (x1, y1, x2, y2)
        hands     : hands detected in the frame

        Returns
        -------
        object_masks : object label -> boolean mask (H, W)
        hand_masks   : one boolean mask (H, W) per hand, in the order of *hands*
        """
        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        pixel_values = self._processor(images=image, return_tensors="pt")["pixel_values"]
        with self._torch.no_grad():
            embeddings = self._model.get_image_embeddings(pixel_values.to(self._device))

        labels = list(boxes)
        object_masks = self._decode(
            image, embeddings,
            boxes=[list(boxes[lb]) for lb in labels],
            points=[[_box_center(boxes[lb])] for lb in labels],
        )
        hand_masks = self._decode(
            image, embeddings,
            boxes=[list(hand.bbox) for hand in hands],
            points=[hand.keypoints[HAND_PROMPT_LANDMARKS].tolist() for hand in hands],
        ) if hands else []
        return dict(zip(labels, object_masks)), hand_masks

    def _decode(
        self,
        image:      Image.Image,
        embeddings: list,
        boxes:      list[list[float]],
        points:     list[list[list[float]]],
    ) -> list[np.ndarray]:
        """One mask per prompt (box plus positive points), from shared image embeddings."""
        inputs = self._processor(
            images=image,
            input_boxes=[boxes],
            input_points=[points],
            input_labels=[[[1] * len(p) for p in points]],
            return_tensors="pt",
        ).to(self._device)
        with self._torch.no_grad():
            outputs = self._model(
                image_embeddings=embeddings,
                input_boxes=inputs["input_boxes"],
                input_points=inputs["input_points"],
                input_labels=inputs["input_labels"],
                multimask_output=False,
            )
        masks = self._processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"]
        )[0]                                         # (prompts, 1, H, W) bool
        return [m[0].numpy() for m in masks]


def _box_center(box: tuple) -> list[float]:
    x1, y1, x2, y2 = box
    return [(x1 + x2) / 2, (y1 + y2) / 2]


def apply_masks(
    boxes:        dict[str, tuple],
    hands:        list[HandData],
    object_masks: dict[str, np.ndarray],
    hand_masks:   list[np.ndarray],
) -> tuple[list[ObjectData], list[HandData]]:
    """
    Turn the masks of one frame into the quantities the cost function needs:
    each object's mask area |M_oi| and each hand's overlap |M_h ∩ M_oi| with
    every object (Eq. 8). The masks themselves are not kept.

    Returns the frame's objects and its hands with their overlaps filled in.
    """
    objects = [
        ObjectData(
            label=label,
            centroid=np.array(_box_center(box), dtype=np.float32),
            bbox=box,
            area=int(np.count_nonzero(object_masks[label])),
        )
        for label, box in boxes.items()
    ]
    measured_hands = [
        replace(hand, overlap={
            label: int(np.count_nonzero(hand_mask & object_mask))
            for label, object_mask in object_masks.items()
        })
        for hand, hand_mask in zip(hands, hand_masks)
    ]
    return objects, measured_hands


# ─────────────────────────────────────────────────────────────────────────────
# Multi-object tracker
# ─────────────────────────────────────────────────────────────────────────────

class MultiObjectTracker:
    """
    Tracks multiple labeled objects across video frames.
    Parameters
    ----------
    frame          : BGR first frame of the video
    detections     : output of detect_objects_dino() on the first frame
    redetect_every : re-run DINO every N frames  (0 = never re-detect)
    dino_threshold : confidence threshold used during re-detection
    """

    def __init__(
        self,
        frame:          np.ndarray,
        detections:     dict[str, tuple],
        redetect_every: int   = 30,
        dino_threshold: float = 0.30,
    ):
        self.labels         = list(detections.keys())
        self.redetect_every = redetect_every
        self.dino_threshold = dino_threshold
        self._frame_count   = 0

        # Internal state: one tracker + last known bbox per object
        self._trackers: dict[str, cv2.TrackerCSRT] = {}
        self._bboxes:   dict[str, tuple]           = {}   # (x, y, w, h) OpenCV format

        for label, det in detections.items():
            _cx, _cy, x1, y1, x2, y2, _score = det
            self._init_tracker(frame, label, x1, y1, x2, y2)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _init_tracker(
        self,
        frame: np.ndarray,
        label: str,
        x1: int, y1: int, x2: int, y2: int,
    ) -> None:
        """Create and initialize a CSRT tracker for *label* from a xyxy box."""
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        tracker = cv2.TrackerCSRT_create()
        tracker.init(frame, (x1, y1, bw, bh))
        self._trackers[label] = tracker
        self._bboxes[label]   = (x1, y1, bw, bh)

    def _redetect(self, frame: np.ndarray) -> None:
        """Re-run GroundingDINO and reinitialize trackers for re-detected objects."""
        try:
            new_dets = detect_objects_dino(frame, self.labels, self.dino_threshold)
            for label, det in new_dets.items():
                _cx, _cy, x1, y1, x2, y2, _score = det
                self._init_tracker(frame, label, x1, y1, x2, y2)
        except Exception as exc:
            print(f"[DINO]  Re-detection failed (frame {self._frame_count}): {exc}")

    # ── Public interface ──────────────────────────────────────────────────────

    def update(self, frame: np.ndarray) -> dict[str, tuple]:
        """
        Advance all trackers by one frame.

        Parameters
        ----------
        frame : BGR frame

        Returns
        -------
        dict  { label -> (x1, y1, x2, y2) bounding box }
        """
        self._frame_count += 1
        fh, fw = frame.shape[:2]

        # Periodic re-detection to prevent tracker drift
        if self.redetect_every > 0 and self._frame_count % self.redetect_every == 0:
            self._redetect(frame)

        boxes: dict[str, tuple] = {}

        for label, tracker in self._trackers.items():
            ok, bbox_xywh = tracker.update(frame)

            if ok:
                x, y, bw, bh = [int(v) for v in bbox_xywh]
                # Clamp to frame boundaries to avoid out-of-bounds accesses
                x  = max(0, min(x,  fw - 1))
                y  = max(0, min(y,  fh - 1))
                bw = max(1, min(bw, fw - x))
                bh = max(1, min(bh, fh - y))
                self._bboxes[label] = (x, y, bw, bh)
            else:
                # Tracker lost; fall back to last known bounding box
                x, y, bw, bh = self._bboxes.get(label, (0, 0, 1, 1))

            boxes[label] = (x, y, x + bw, y + bh)

        return boxes


# ─────────────────────────────────────────────────────────────────────────────
# Hand tracker  (MediaPipe Hands)
# ─────────────────────────────────────────────────────────────────────────────

class HandTracker:
    """
    Wraps MediaPipe Hands for per-frame hand keypoint detection.

    Parameters
    ----------
    max_num_hands            : maximum number of hands to detect
    min_detection_confidence : MediaPipe detection confidence threshold
    min_tracking_confidence  : MediaPipe tracking confidence threshold
    """

    def __init__(
        self,
        max_num_hands:            int   = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence:  float = 0.5,
    ):
        self._hands = MP_HANDS.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, frame_bgr: np.ndarray) -> list[HandData]:
        """
        Detect hands in a single BGR frame.

        Returns
        -------
        list[HandData]  — one entry per detected hand, ordered as returned
                          by MediaPipe.
        """
        h, w      = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results   = self._hands.process(frame_rgb)
        hands     = []

        if not results.multi_hand_landmarks:
            return hands

        for lm_list, handedness_info in zip(
            results.multi_hand_landmarks,
            results.multi_handedness,
        ):
            handedness = handedness_info.classification[0].label  # "Left" / "Right"

            # Convert normalized landmarks to pixel coordinates
            keypoints = np.array(
                [[lm.x * w, lm.y * h] for lm in lm_list.landmark],
                dtype=np.float32,
            )  # shape (21, 2)

            # Build bounding box from the keypoint cloud + padding
            xs, ys = keypoints[:, 0], keypoints[:, 1]
            pad    = 15
            x1 = max(0, int(xs.min()) - pad)
            y1 = max(0, int(ys.min()) - pad)
            x2 = min(w, int(xs.max()) + pad)
            y2 = min(h, int(ys.max()) + pad)

            hands.append(HandData(
                handedness=handedness,
                keypoints=keypoints,
                bbox=(x1, y1, x2, y2),
            ))

        return hands

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()


# ─────────────────────────────────────────────────────────────────────────────
# Kinematics
# ─────────────────────────────────────────────────────────────────────────────

def compute_relative_distance(
    hand_traj: list,   # list[np.ndarray | None]
    obj_traj:  list,   # list[np.ndarray | None]
) -> list:
    """
    Compute the hand-object distance d_i(t) for every frame

        d_i(t) = || p_h(t) - p_oi(t) ||

    Parameters
    ----------
    hand_traj : list of (2,) hand centroid arrays, or None when not detected
    obj_traj  : list of (2,) object centroid arrays, or None when not detected

    Returns
    -------
    distances : list of float  (None where either position is missing)
    """
    distances = []
    for ph, po in zip(hand_traj, obj_traj):
        if ph is None or po is None:
            distances.append(None)
        else:
            distances.append(float(np.linalg.norm(ph - po)))
    return distances


def compute_relative_velocity(
    distances:     list,   # list[float | None]
    timestamps_ms: list,   # list[float]
) -> list:
    """
    Compute relative hand-object velocity v_oi(t) = d(d_i)/dt by finite differences.

    A positive value means the hand is moving away from the object;
    a negative value means the hand is approaching.

    Parameters
    ----------
    distances     : output of compute_relative_distance()
    timestamps_ms : frame timestamps in milliseconds

    Returns
    -------
    rel_velocities : list of float  (None where undefined)
                     First element is always None.
    """
    rel_velocities: list = [None]
    for t in range(1, len(distances)):
        if distances[t] is None or distances[t - 1] is None:
            rel_velocities.append(None)
        else:
            dt = (timestamps_ms[t] - timestamps_ms[t - 1]) / 1000.0
            if dt <= 0:
                dt = 1.0 / 30.0  # fallback: assume 30 fps
            rel_velocities.append((distances[t] - distances[t - 1]) / dt)
    return rel_velocities


# ─────────────────────────────────────────────────────────────────────────────
# Results I/O
# ─────────────────────────────────────────────────────────────────────────────

def label_token(label: str) -> str:
    """
    Turn a VLM object label into a single whitespace-free token
    ("small bowl" -> "small_bowl").

    Every downstream file is whitespace-separated, so a label containing
    spaces would otherwise be split into several columns.
    """
    return "_".join(label.split())


def save_results_txt(
    frame_results: list,   # list[FrameResult]
    output_path:   str,
    fps:           float,
) -> None:
    """
    Write all per-frame tracking results to the whitespace-separated file
    read by keyframes/cost_function.py.

    File format
    -----------
      # FPS: <fps>
      # num_hands: <max number of hands detected in one frame>
      FRAME <idx> t=<ms>
      HAND <side> <cx> <cy> <kp0x> <kp0y> ... <kp20x> <kp20y> <bx1> <by1> <bx2> <by2> [<label>=<px> ...]
      OBJECT <label> <cx> <cy> <bx1> <by1> <bx2> <by2> <area>

    A FRAME line is followed by one HAND line per detected hand (none when no
    hand is detected) and one OBJECT line per tracked object. Each HAND line
    carries the hand position (Sec. III-A), the 21 MediaPipe landmarks needed
    by the gesture-based costs, and its SAM2 mask overlap |M_h ∩ M_oi| in
    pixels with each object. <area> is the object's SAM2 mask area |M_oi|.
    Object labels are written with label_token().

    Parameters
    ----------
    frame_results : list[FrameResult]
    output_path   : destination .txt file path (parent dirs created if needed)
    fps           : video frame rate
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    num_hands = max((len(fr.hands) for fr in frame_results), default=0)
    all_labels = sorted({
        label_token(obj.label)
        for fr in frame_results
        for obj in fr.objects
    })

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# HAND-OBJECT TRACKING RESULTS\n")
        f.write(f"# FPS: {fps:.2f}\n")
        f.write(f"# num_hands: {num_hands}\n")
        f.write(f"# frames: {len(frame_results)}\n")
        f.write(f"# objects: {', '.join(all_labels) if all_labels else 'none'}\n")

        for fr in frame_results:
            f.write(f"FRAME {fr.frame_idx} t={fr.timestamp_ms:.3f}\n")

            for hand in fr.hands:
                cx, cy = hand.centroid
                keypoints = " ".join(f"{v:.2f}" for v in hand.keypoints.ravel())
                x1, y1, x2, y2 = hand.bbox
                overlaps = "".join(
                    f" {label_token(label)}={pixels}"
                    for label, pixels in hand.overlap.items()
                )
                f.write(
                    f"HAND {hand.handedness} {cx:.2f} {cy:.2f} {keypoints} "
                    f"{x1} {y1} {x2} {y2}{overlaps}\n"
                )

            for obj in fr.objects:
                cx, cy = obj.centroid
                x1, y1, x2, y2 = obj.bbox
                f.write(
                    f"OBJECT {label_token(obj.label)} {cx:.2f} {cy:.2f} "
                    f"{x1} {y1} {x2} {y2} {obj.area}\n"
                )

    print(f"[Output]  Results saved  →  {output_path}  (num_hands={num_hands})")