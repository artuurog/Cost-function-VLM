
from __future__ import annotations

import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


TRACKING_RESULTS_PATH = "results/tracking_results.txt"
COST_OUTPUT_PATH      = "results/cost_function.txt"

# Fingertip keypoint indices
FINGERTIP_INDICES: List[int] = [4, 8, 12, 16, 20]

# Numerical stabilizer added to every denominator of the cost terms (Sec. III-B).
EPS: float = 1e-3


# ─────────────────────────────────────────────────────────────────────────────
# Lightweight data containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class HandSnapshot:
    """Per-frame hand state extracted from the tracking file."""
    handedness: str                          # "Left" | "Right"
    centroid:   np.ndarray                   # shape (2,)  hand position p_h(t)
    keypoints:  np.ndarray                   # shape (21, 2)
    bbox:       Tuple[int, int, int, int]    # (x1, y1, x2, y2)
    overlap:    Dict[str, int]               # object label -> |M_h(t) ∩ M_oi(t)| in pixels

    @property
    def wrist(self) -> np.ndarray:
        return self.keypoints[0]

    @property
    def fingertips(self) -> np.ndarray:
        """Shape (5, 2)."""
        return self.keypoints[FINGERTIP_INDICES]

    def hand_spread(self) -> float:
        """R(t): mean distance of each keypoint from the wrist."""
        dists = np.linalg.norm(self.keypoints[1:] - self.wrist, axis=1)
        return float(np.mean(dists))


@dataclass
class ObjectSnapshot:
    """Per-frame object state extracted from the tracking file."""
    label:    str
    centroid: np.ndarray                   # shape (2,)  [cx, cy]
    bbox:     Tuple[int, int, int, int]    # (x1, y1, x2, y2)
    area:     int                          # |M_oi(t)|, segmentation mask area in pixels


@dataclass
class FrameRecord:
    """
    All tracking data for a single video frame.

    """
    frame_idx:    int
    timestamp_ms: float
    hand:         Optional[HandSnapshot]           # primary hand
    hand2:        Optional[HandSnapshot] = None    # secondary hand (two-hand mode)
    objects:      Dict[str, ObjectSnapshot] = field(default_factory=dict)


@dataclass(frozen=True)
class HandCosts:
    """Cost time-histories J_{i,m}(t) of one hand track m for every object i."""
    detected: np.ndarray                     # (T,) bool: hand m detected in frame t
    terms:    Dict[str, Dict[str, np.ndarray]]  # object label -> term name -> (T,)


# ─────────────────────────────────────────────────────────────────────────────
# Tracking results parser
# ─────────────────────────────────────────────────────────────────────────────

_HAND_VALUES   = 2 + 21 * 2 + 4   # centroid, 21 landmarks, bbox
_OBJECT_VALUES = 2 + 4 + 1        # centroid, bbox, mask area


def parse_tracking_file(path: str) -> Tuple[List[FrameRecord], float, int]:
    """
    Read the tracking-results file written by utils.save_results_txt and return:
      - list of FrameRecord (one per frame)
      - video FPS (from the "# FPS:" header)
      - num_hands, 1 or 2 (from the "# num_hands:" header)

    Raises ValueError on a malformed line, a missing header, or a file in
    which no hand is ever detected.
    """
    fps:       Optional[float] = None
    num_hands: Optional[int]   = None
    frames:    List[Tuple[FrameRecord, List[HandSnapshot]]] = []

    with open(path, "r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("#"):
                if m := re.match(r"#\s*FPS:\s*([0-9.]+)", line):
                    fps = float(m.group(1))
                elif m := re.match(r"#\s*num_hands:\s*([0-9]+)", line):
                    num_hands = int(m.group(1))
                continue

            tokens = line.split()
            match tokens[0]:
                case "FRAME":
                    m = re.fullmatch(r"FRAME (\d+) t=([0-9.]+)", line)
                    if m is None:
                        raise ValueError(f"{path}:{lineno}: malformed FRAME line: {line!r}")
                    record = FrameRecord(
                        frame_idx=int(m.group(1)),
                        timestamp_ms=float(m.group(2)),
                        hand=None,
                    )
                    frames.append((record, []))
                case "HAND" if frames:
                    frames[-1][1].append(_parse_hand_line(tokens, f"{path}:{lineno}"))
                case "OBJECT" if frames:
                    obj = _parse_object_line(tokens, f"{path}:{lineno}")
                    frames[-1][0].objects[obj.label] = obj
                case _:
                    raise ValueError(f"{path}:{lineno}: unexpected line: {line!r}")

    if fps is None or num_hands is None:
        raise ValueError(
            f"{path}: missing '# FPS:' or '# num_hands:' header; regenerate the "
            "file with tracking/track_combined.py."
        )
    if num_hands not in (1, 2):
        raise ValueError(
            f"{path}: num_hands={num_hands}; at least one hand must be detected "
            "and at most two are supported."
        )

    records = []
    for record, hands in frames:
        record.hand, record.hand2 = _assign_hand_slots(hands, num_hands)
        records.append(record)

    print(
        f"[Parser] Loaded {len(records)} frames from '{path}'  "
        f"(fps={fps:.2f}, num_hands={num_hands})"
    )
    return records, fps, num_hands


def _assign_hand_slots(
    hands:     List[HandSnapshot],
    num_hands: int,
) -> Tuple[Optional[HandSnapshot], Optional[HandSnapshot]]:
    """
    Place the hands detected in one frame into the two hand tracks.

    With a single demonstrating hand the track follows whichever hand is
    detected. With two hands the track is chosen by handedness (Right -> 1,
    Left -> 2) so that each track follows the same hand across frames; the
    order of MediaPipe's output is not stable. If MediaPipe reports both hands
    with the same handedness, the second one takes the free track.
    """
    if num_hands == 1:
        return (hands[0] if hands else None), None

    tracks: Dict[str, Optional[HandSnapshot]] = {"Right": None, "Left": None}
    unplaced = []
    for hand in hands:
        if hand.handedness in tracks and tracks[hand.handedness] is None:
            tracks[hand.handedness] = hand
        else:
            unplaced.append(hand)
    for hand in unplaced:
        free_side = next((side for side, h in tracks.items() if h is None), None)
        if free_side is not None:
            tracks[free_side] = hand
    return tracks["Right"], tracks["Left"]


def _parse_hand_line(tokens: List[str], where: str) -> HandSnapshot:
    """
    HAND <side> <cx> <cy> <kp0x> <kp0y> ... <kp20x> <kp20y> <bx1> <by1> <bx2> <by2>
         [<label>=<overlap_px> ...]
    """
    values, overlaps = tokens[2:2 + _HAND_VALUES], tokens[2 + _HAND_VALUES:]
    if len(values) != _HAND_VALUES or any("=" in v for v in values):
        raise ValueError(
            f"{where}: HAND line needs a side and {_HAND_VALUES} values "
            f"(centroid, 21 landmarks, bbox) before the <label>=<pixels> overlaps"
        )
    vals = np.array(values, dtype=np.float64)
    overlap = {}
    for token in overlaps:
        label, sep, pixels = token.partition("=")
        if not sep:
            raise ValueError(f"{where}: expected <label>=<pixels>, got {token!r}")
        overlap[label] = int(pixels)
    return HandSnapshot(
        handedness=tokens[1],
        centroid=vals[0:2],
        keypoints=vals[2:44].reshape(21, 2),
        bbox=tuple(int(v) for v in vals[44:48]),
        overlap=overlap,
    )


def _parse_object_line(tokens: List[str], where: str) -> ObjectSnapshot:
    """OBJECT <label> <cx> <cy> <bx1> <by1> <bx2> <by2> <mask_area_px>"""
    if len(tokens) != 2 + _OBJECT_VALUES:
        raise ValueError(
            f"{where}: OBJECT line needs a single-token label and "
            f"{_OBJECT_VALUES} values (centroid, bbox, mask area), "
            f"got {len(tokens) - 1} tokens after OBJECT"
        )
    vals = np.array(tokens[2:], dtype=np.float64)
    return ObjectSnapshot(
        label=tokens[1],
        centroid=vals[0:2],
        bbox=tuple(int(v) for v in vals[2:6]),
        area=int(vals[6]),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Kinematic pre-computation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _dt(records: List[FrameRecord], t: int, fps: float) -> float:
    """Time step in seconds between frame t-1 and frame t."""
    if t == 0:
        return 1.0 / fps
    dt = (records[t].timestamp_ms - records[t - 1].timestamp_ms) / 1000.0
    return dt if dt > 0 else 1.0 / fps


def _fill_positions(raw: np.ndarray) -> np.ndarray:
    """Forward/backward fill NaN positions in a (T, 2) array."""
    arr = raw.copy()
    last = None
    for t in range(len(arr)):
        if not np.isnan(arr[t, 0]):
            last = arr[t].copy()
        elif last is not None:
            arr[t] = last
    last = None
    for t in range(len(arr) - 1, -1, -1):
        if not np.isnan(arr[t, 0]):
            last = arr[t].copy()
        elif last is not None:
            arr[t] = last
    return arr


def compute_hand_positions(
    records:  List[FrameRecord],
    use_hand2: bool = False,
) -> np.ndarray:
    """
    Build the array p_h(t) of shape (T, 2).
    """
    T  = len(records)
    ph = np.full((T, 2), np.nan, dtype=np.float64)
    for t, rec in enumerate(records):
        src = rec.hand2 if use_hand2 else rec.hand
        if src is not None:
            ph[t] = src.centroid
    return _fill_positions(ph)


def compute_hand_velocities(
    ph:      np.ndarray,
    records: List[FrameRecord],
    fps:     float,
) -> np.ndarray:
    """
    v_h(t) = (p_h(t) - p_h(t-1)) / dt,  shape (T, 2).
    Frame 0 has zero velocity.
    """
    T  = len(records)
    vh = np.zeros((T, 2), dtype=np.float64)
    for t in range(1, T):
        dt = _dt(records, t, fps)
        vh[t] = (ph[t] - ph[t - 1]) / dt
    return vh


def compute_object_positions(
    records:    List[FrameRecord],
    obj_labels: List[str],
) -> Dict[str, np.ndarray]:
    """
    Build p_oi(t) arrays, shape (T, 2), one per object label.
    Missing detections are forward/backward filled.
    """
    T = len(records)
    pos: Dict[str, np.ndarray] = {}
    for label in obj_labels:
        arr = np.full((T, 2), np.nan, dtype=np.float64)
        for t, rec in enumerate(records):
            if label in rec.objects:
                arr[t] = rec.objects[label].centroid
        pos[label] = _fill_positions(arr)
    return pos


def collect_object_labels(records: List[FrameRecord]) -> List[str]:
    """Return sorted list of all unique object labels across all frames."""
    labels: set = set()
    for rec in records:
        labels.update(rec.objects.keys())
    return sorted(labels)


# ─────────────────────────────────────────────────────────────────────────────
# Percentiles
# ─────────────────────────────────────────────────────────────────────────────

def _p90(values: np.ndarray) -> float:
    """90th percentile of the finite values."""
    v = np.asarray(values, dtype=np.float64).ravel()
    return float(np.percentile(v[np.isfinite(v)], 90))


def _p10(values: np.ndarray) -> float:
    """10th percentile; falls back to a small positive value."""
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.percentile(v, 10)) if len(v) > 0 else 1e-6


# ─────────────────────────────────────────────────────────────────────────────
# Cost term functions
# Each function returns a 1-D numpy array of length T (one value per frame).
# ─────────────────────────────────────────────────────────────────────────────

def distance_cost(
    ph:    np.ndarray,
    poi:   np.ndarray,
    d_max: float,
) -> np.ndarray:
    """
    phi_d_i(t) = ||p_h(t) - p_oi(t)|| / d_max  (Eq. 1)
    """
    dist = np.linalg.norm(ph - poi, axis=1)
    return dist / (d_max + EPS)


def hand_velocity_cost(
    vh:     np.ndarray,
    vh_max: float,
) -> np.ndarray:
    """
    phi_v(t) = ||v_h(t)|| / vh_max  (Eq. 2)
    """
    speed = np.linalg.norm(vh, axis=1)
    return speed / (vh_max + EPS)


def hand_direction_cost(
    vh:  np.ndarray,
    ph:  np.ndarray,
    poi: np.ndarray,
) -> np.ndarray:
    """
    phi_dir_i(t) = 1 - max(0, cos(theta_i(t)))  (Eq. 3), with

        cos(theta_i(t)) = v_h(t) . (p_oi(t) - p_h(t)) / (||v_h(t)|| ||p_oi(t) - p_h(t)|| + eps)

    so motion toward object i gives a low cost. A still hand gives
    cos(theta) = 0, hence the maximum cost 1: no directional evidence.
    """
    to_object = poi - ph
    speed = np.linalg.norm(vh,        axis=1)
    dist  = np.linalg.norm(to_object, axis=1)
    cos_theta = np.sum(vh * to_object, axis=1) / (speed * dist + EPS)
    return 1.0 - np.maximum(0.0, cos_theta)


def relative_speed(
    ph:      np.ndarray,
    poi:     np.ndarray,
    records: List[FrameRecord],
    fps:     float,
) -> np.ndarray:
    """
    ||v_oi(t)||, with v_oi(t) = (r_i(t) - r_i(t-1)) / dt and r_i = p_h - p_oi.
    Frame 0 has zero relative speed.
    """
    r_i = ph - poi
    dt  = np.array([_dt(records, t, fps) for t in range(1, len(records))])
    speed = np.zeros(len(records), dtype=np.float64)
    speed[1:] = np.linalg.norm(np.diff(r_i, axis=0), axis=1) / dt
    return speed


def object_velocity_cost(
    v_oi: np.ndarray,
    v_th: float,
) -> np.ndarray:
    """
    phi_obj_i(t) = 0                            if ||v_oi(t)|| <  v_th
                   ((||v_oi(t)|| - v_th) / v_th)^2  if ||v_oi(t)|| >= v_th   (Eq. 4)

    v_oi : relative speed ||v_oi(t)||, shape (T,)
    """
    excess = np.maximum(v_oi - v_th, 0.0)
    return np.square(excess / (v_th + EPS))


def hand_compactness_cost(
    records:  List[FrameRecord],
    poi:      np.ndarray,
    R_ref:    float,
    sigma_d:  float,
    use_hand2: bool = False,
) -> np.ndarray:
    """
    phi_comp(t) = 1 / (1 + w_d(t) * alpha(t))  (Eqs. 5-7)

    alpha(t) = max(0, 1 - R(t) / R_ref) is clamped to [0, 1], so hands more
    extended than the reference scale give no compactness evidence.  With
    w_d(t) in (0, 1] this bounds phi_comp(t) to [1/2, 1]; phi_comp(t) = 1
    when R(t) >= R_ref (and on frames where the hand is not detected).

    Parameters
    ----------
    use_hand2 : select secondary hand keypoints when True
    """
    T        = len(records)
    phi_comp = np.ones(T, dtype=np.float64)

    for t, rec in enumerate(records):
        src = rec.hand2 if use_hand2 else rec.hand
        if src is None:
            continue

        R_t   = src.hand_spread()
        alpha = max(0.0, 1.0 - R_t / (R_ref + EPS))

        fingertips = src.fingertips
        obj_pos    = poi[t]
        diffs      = fingertips - obj_pos[np.newaxis, :]
        d_min      = float(np.min(np.linalg.norm(diffs, axis=1)))
        w_d        = np.exp(-(d_min ** 2) / (2.0 * sigma_d ** 2 + EPS))

        phi_comp[t] = 1.0 / (1.0 + w_d * alpha)

    return phi_comp


def enclosure_cost(
    records:   List[FrameRecord],
    label:     str,
    use_hand2: bool = False,
) -> np.ndarray:
    """
    phi_enc_i(t) = exp(-(rho_i(t) - 1)) - 1  (Eq. 9), with the coverage ratio

        rho_i(t) = |M_h(t) ∩ M_oi(t)| / (|M_oi(t)| + eps)   (Eq. 8)

    computed from the SAM2 hand and object masks (pixel counts stored in the
    tracking file). phi_enc_i is 0 when the object is fully covered and e - 1
    when there is no overlap, when the hand is not detected, or when object i
    is not detected in the frame.

    Parameters
    ----------
    label     : label of object i
    use_hand2 : select the secondary hand when True
    """
    T       = len(records)
    phi_enc = np.full(T, np.exp(1.0) - 1.0, dtype=np.float64)

    for t, rec in enumerate(records):
        src = rec.hand2 if use_hand2 else rec.hand
        obj = rec.objects.get(label)
        if src is None or obj is None:
            continue

        rho        = src.overlap.get(label, 0) / (obj.area + EPS)
        phi_enc[t] = np.exp(-(rho - 1.0)) - 1.0

    return phi_enc


def coupling_term(
    phi_d: np.ndarray,
    phi_v: np.ndarray,
) -> np.ndarray:
    """
    phi_couple_i(t) = max(0, exp(phi_d_i(t) * phi_v(t)) - 1)  (Eq. 10)
    """
    return np.maximum(0.0, np.exp(phi_d * phi_v) - 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Global normalisation constants  (computed once across all objects and frames)
# ─────────────────────────────────────────────────────────────────────────────

def compute_global_normalisation(
    ph:       np.ndarray,
    vh:       np.ndarray,
    obj_pos:  Dict[str, np.ndarray],
    records:  List[FrameRecord],
    fps:      float,
    # Optional second-hand arrays; ignored when None
    ph2:      Optional[np.ndarray] = None,
    vh2:      Optional[np.ndarray] = None,
) -> dict:
    """
    Compute all P90 / P10 constants needed for normalisation.

    When a second hand is present (ph2, vh2 are not None) the statistics are
    pooled over both hands so that a single consistent normalisation is used
    for both cost evaluations.

    Returns a dict with keys:
      d_max    – P90 of all hand-object distances across all objects/frames
      vh_max   – P90 of hand speed
      v_th     – P10 of all relative hand-object velocities
      R_ref    – P90 of hand spread R(t)
      sigma_d  – P90 of all fingertip-to-object minimum distances
    """
    # Helper to collect per-hand relative speeds for a given ph array
    def _vrel_for_hand(ph_arr: np.ndarray) -> List[np.ndarray]:
        return [relative_speed(ph_arr, poi, records, fps)[1:]
                for poi in obj_pos.values()]

    # Helper to collect fingertip-to-object min distances for a given hand slot
    def _dmin_for_hand(use_hand2: bool) -> List[float]:
        dmin_vals = []
        for label, poi in obj_pos.items():
            for t, rec in enumerate(records):
                src = rec.hand2 if use_hand2 else rec.hand
                if src is None:
                    continue
                diffs = src.fingertips - poi[t][np.newaxis, :]
                dmin_vals.append(float(np.min(np.linalg.norm(diffs, axis=1))))
        return dmin_vals

    # ── d_max ────────────────────────────────────────────────────────────────
    all_dists = []
    for poi in obj_pos.values():
        all_dists.append(np.linalg.norm(ph - poi, axis=1))
        if ph2 is not None:
            all_dists.append(np.linalg.norm(ph2 - poi, axis=1))
    d_max = _p90(np.concatenate(all_dists)) if all_dists else 1.0

    # ── vh_max ───────────────────────────────────────────────────────────────
    speeds = [np.linalg.norm(vh, axis=1)]
    if vh2 is not None:
        speeds.append(np.linalg.norm(vh2, axis=1))
    vh_max = _p90(np.concatenate(speeds))

    # ── v_th ─────────────────────────────────────────────────────────────────
    all_vrel = _vrel_for_hand(ph)
    if ph2 is not None:
        all_vrel += _vrel_for_hand(ph2)
    v_th = _p10(np.concatenate(all_vrel)) if all_vrel else 1e-6

    # ── R_ref ─────────────────────────────────────────────────────────────────
    R_vals = []
    for rec in records:
        if rec.hand is not None:
            R_vals.append(rec.hand.hand_spread())
        if rec.hand2 is not None:
            R_vals.append(rec.hand2.hand_spread())
    R_ref = _p90(np.array(R_vals)) if R_vals else 1.0

    # ── sigma_d ───────────────────────────────────────────────────────────────
    dmin_vals = _dmin_for_hand(use_hand2=False)
    if ph2 is not None:
        dmin_vals += _dmin_for_hand(use_hand2=True)
    sigma_d = _p90(np.array(dmin_vals)) if dmin_vals else 1.0

    return dict(d_max=d_max, vh_max=vh_max, v_th=v_th,
                R_ref=R_ref, sigma_d=sigma_d)


# ─────────────────────────────────────────────────────────────────────────────
# Per-object cost evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_costs_for_object(
    label:     str,
    ph:        np.ndarray,
    vh:        np.ndarray,
    poi:       np.ndarray,
    records:   List[FrameRecord],
    fps:       float,
    norms:     dict,
    use_hand2: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Compute all seven cost terms and J_i(t) for a single object i and a
    single hand.

    Parameters
    ----------
    use_hand2 : route gesture-based terms (compactness, enclosure) to the
                secondary hand when True.

    Returns a dict mapping term names to 1-D arrays of length T.
    """
    d_max   = norms["d_max"]
    vh_max  = norms["vh_max"]
    v_th    = norms["v_th"]
    R_ref   = norms["R_ref"]
    sigma_d = norms["sigma_d"]

    phi_d      = distance_cost(ph, poi, d_max)
    phi_v      = hand_velocity_cost(vh, vh_max)
    phi_dir    = hand_direction_cost(vh, ph, poi)
    phi_obj    = object_velocity_cost(relative_speed(ph, poi, records, fps), v_th)
    phi_comp   = hand_compactness_cost(records, poi, R_ref, sigma_d, use_hand2=use_hand2)
    phi_enc    = enclosure_cost(records, label, use_hand2=use_hand2)
    phi_couple = coupling_term(phi_d, phi_v)

    J = phi_d + phi_v + phi_dir + phi_obj + phi_comp + phi_enc + phi_couple

    return {
        "phi_d":       phi_d,
        "phi_v":       phi_v,
        "phi_dir":     phi_dir,
        "phi_obj":     phi_obj,
        "phi_comp":    phi_comp,
        "phi_enc":     phi_enc,
        "phi_couple":  phi_couple,
        "J":           J,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Output writer
# ─────────────────────────────────────────────────────────────────────────────

TERM_NAMES: List[str] = ["phi_d", "phi_v", "phi_dir", "phi_obj",
                         "phi_comp", "phi_enc", "phi_couple", "J"]


def save_cost_results(
    output_path: str,
    records:     List[FrameRecord],
    obj_labels:  List[str],
    hand_costs:  List[HandCosts],
) -> None:
    """
    Write cost time-histories for every object to a formatted .txt file.

    File structure
    --------------
    A header section followed by one data block per object. Each block holds,
    for every hand track m (1, or 1 and 2), a detection flag and the seven
    cost terms plus their sum J_{i,m}(t):

      frame_idx  timestamp_ms
        h1_detected  h1_phi_d  h1_phi_v  ...  h1_phi_couple  h1_J
        [h2_detected  h2_phi_d  ...  h2_J]                     (two hands)

    The per-hand costs are kept separate: they are combined only after the
    softmax, by interaction_prob.py (Eq. 14).
    Column widths are fixed for easy parsing with numpy.loadtxt or pandas.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    COL_W = 14   # fixed column width

    col_names = ["frame_idx", "timestamp_ms"]
    for m in range(1, len(hand_costs) + 1):
        col_names += [f"h{m}_detected"] + [f"h{m}_{term}" for term in TERM_NAMES]

    with open(output_path, "w", encoding="utf-8") as fh:

        # ── File header ───────────────────────────────────────────────────────
        fh.write("# ============================================================\n")
        fh.write("# Hand-Object Interaction Cost Function  —  time history\n")
        fh.write("#\n")
        fh.write(f"# Tracking source : {TRACKING_RESULTS_PATH}\n")
        fh.write(f"# Total frames    : {len(records)}\n")
        fh.write(f"# Hand tracks     : {len(hand_costs)}\n")
        fh.write(f"# Tracked objects : {', '.join(obj_labels)}\n")
        fh.write("#\n")
        fh.write("# Cost terms (paper equations), prefixed h<m>_ per hand track:\n")
        fh.write("#   detected   – 1 if hand m is detected in the frame\n")
        fh.write("#   phi_d      – distance cost              (Eq. 1)\n")
        fh.write("#   phi_v      – hand velocity cost         (Eq. 2)\n")
        fh.write("#   phi_dir    – hand direction cost        (Eq. 3)\n")
        fh.write("#   phi_obj    – relative velocity cost     (Eq. 4)\n")
        fh.write("#   phi_comp   – hand compactness cost      (Eqs. 5-7)\n")
        fh.write("#   phi_enc    – enclosure cost             (Eqs. 8-9)\n")
        fh.write("#   phi_couple – coupling cost              (Eq. 10)\n")
        fh.write("#   J          – total cost                 (Eq. 11)\n")
        fh.write("# ============================================================\n\n")

        for label in obj_labels:
            fh.write(f"# {'=' * 58}\n")
            fh.write(f"# OBJECT: {label}\n")
            fh.write(f"# {'=' * 58}\n")
            fh.write("#" + "".join(f"{n:>{COL_W}}" for n in col_names) + "\n")

            for t, record in enumerate(records):
                row = [
                    f"{record.frame_idx:{COL_W}d}",
                    f"{record.timestamp_ms:{COL_W}.3f}",
                ]
                for hand in hand_costs:
                    row.append(f"{int(hand.detected[t]):{COL_W}d}")
                    row += [f"{hand.terms[label][term][t]:{COL_W}.6f}"
                            for term in TERM_NAMES]
                fh.write(" ".join(row) + "\n")

            fh.write("\n")   # blank line between object blocks

    print(f"[Writer] Cost results saved to '{output_path}'")


# ─────────────────────────────────────────────────────────────────────────────
# Top-level pipeline
# ─────────────────────────────────────────────────────────────────────────────

def compute_all_costs(
    tracking_path: str,
    output_path:   str,
) -> Tuple[List[str], List[HandCosts]]:
    """
    Full cost-function evaluation pipeline.

    Returns
    -------
    obj_labels : tracked object labels
    hand_costs : one HandCosts per hand track (1 or 2), see save_cost_results
    """
    # ── Load tracking data ─────────────────────────────────────────────────
    records, fps, num_hands = parse_tracking_file(tracking_path)
    if not records:
        raise RuntimeError("No frame records found in the tracking file.")

    obj_labels = collect_object_labels(records)
    if not obj_labels:
        raise RuntimeError("No objects found in the tracking file.")

    print(f"[Cost]   Objects detected : {obj_labels}")
    print(f"[Cost]   num_hands        : {num_hands}")

    # ── Kinematic arrays, one (use_hand2, p_h, v_h) per hand track ─────────
    tracks = []
    for use_hand2 in [False, True][:num_hands]:
        ph = compute_hand_positions(records, use_hand2=use_hand2)
        tracks.append((use_hand2, ph, compute_hand_velocities(ph, records, fps)))

    obj_pos = compute_object_positions(records, obj_labels)

    # ── Global normalisation constants (pooled over both hands if present) ─
    _, ph1, vh1 = tracks[0]
    _, ph2, vh2 = tracks[1] if num_hands == 2 else (None, None, None)
    norms = compute_global_normalisation(ph1, vh1, obj_pos, records, fps,
                                         ph2=ph2, vh2=vh2)
    print("[Cost]   Normalisation constants:")
    for k, v in norms.items():
        print(f"           {k:10s} = {v:.4f}")

    # ── Cost evaluation: J_{i,m}(t) for every object i and hand m ──────────
    hand_costs: List[HandCosts] = []
    for m, (use_hand2, ph, vh) in enumerate(tracks, start=1):
        detected = np.array([
            (rec.hand2 if use_hand2 else rec.hand) is not None for rec in records
        ])
        terms = {}
        for label in obj_labels:
            print(f"[Cost]   Computing costs for '{label}' (hand {m}) ...")
            terms[label] = evaluate_costs_for_object(
                label=label, ph=ph, vh=vh, poi=obj_pos[label],
                records=records, fps=fps, norms=norms, use_hand2=use_hand2,
            )
        hand_costs.append(HandCosts(detected=detected, terms=terms))

    save_cost_results(output_path, records, obj_labels, hand_costs)

    return obj_labels, hand_costs


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    obj_labels, hand_costs = compute_all_costs(TRACKING_RESULTS_PATH, COST_OUTPUT_PATH)

    print("\n[Summary]  Cost J per hand track across all frames:")
    print(f"  {'Hand':<5s}  {'Object':<25s}  {'mean J':>10s}  {'min J':>10s}  {'max J':>10s}")
    print("  " + "-" * 67)
    for m, hand in enumerate(hand_costs, start=1):
        for label in obj_labels:
            J = hand.terms[label]["J"]
            print(f"  {m:<5d}  {label:<25s}  {np.mean(J):10.4f}  "
                  f"{np.min(J):10.4f}  {np.max(J):10.4f}")

    print("\n[DONE]")