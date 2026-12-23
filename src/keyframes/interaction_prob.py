"""
interaction_probability.py

Input
-----
  Cost results .txt file

Output
------
  interaction_probability.txt 
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np
from scipy.signal import savgol_filter, find_peaks

# ─────────────────────────────────────────────────────────────────────────────
# User settings
# ─────────────────────────────────────────────────────────────────────────────

COST_FILE_PATH   = "results/cost_function.txt"
OUTPUT_PATH      = "results/interaction_probability.txt"

# Savitzky-Golay filter parameters (paper, Sec. III-C)
SG_WINDOW_LENGTH: int = 20
SG_POLYORDER:     int = 2

# ─────────────────────────────────────────────────────────────────────────────
# Data containers
# ─────────────────────────────────────────────────────────────────────────────

class Keyframe(NamedTuple):
    """A selected keyframe and the object whose score peak selected it."""
    frame_idx:    int     # original video frame index
    timestamp_ms: float   # timestamp in milliseconds
    object_label: str     # object i* whose smoothed score generated the peak
    probability:  float   # smoothed score S~_i*(t*); 1.0 when N = 1


# ─────────────────────────────────────────────────────────────────────────────
# Cost file parser
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class HandCostHistory:
    """Total costs J_{i,m}(t) of one hand track m, read from the cost file."""
    J:        Dict[str, np.ndarray]   # object label -> (T,)
    detected: np.ndarray              # (T,) bool: hand m detected in frame t


def parse_cost_file(
    path: str,
) -> Tuple[List[str], np.ndarray, np.ndarray, List[HandCostHistory]]:
    """
    Read the cost_function.txt file produced by cost_function.py.

    Columns are located by the names in each block's column header, so the
    file may hold one or two hand tracks (h1_*, h2_*).

    Returns
    -------
    obj_labels   : list of object label strings, length N
    frame_indices: integer array, shape (T,)
    timestamps   : float array of timestamps in ms, shape (T,)
    hands        : one HandCostHistory per hand track
    """
    columns: Optional[List[str]] = None
    rows_by_obj: Dict[str, List[List[float]]] = {}
    current_label: Optional[str] = None

    with open(path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue

            # Object block header, e.g. "# OBJECT: red_block"
            if m := re.match(r"^#\s*OBJECT:\s*(.+)$", line):
                current_label = m.group(1).strip()
                rows_by_obj[current_label] = []
                continue

            if line.startswith("#"):
                header = line.lstrip("#").split()
                if header[:1] == ["frame_idx"]:
                    columns = header
                continue

            if current_label is None or columns is None:
                raise ValueError(f"{path}:{lineno}: data row outside an object block")
            values = [float(v) for v in line.split()]
            if len(values) != len(columns):
                raise ValueError(
                    f"{path}:{lineno}: {len(values)} values for {len(columns)} columns"
                )
            rows_by_obj[current_label].append(values)

    if not rows_by_obj or columns is None:
        raise RuntimeError(f"No object blocks found in '{path}'.")

    tables = {lb: np.array(rows, dtype=np.float64) for lb, rows in rows_by_obj.items()}
    T = len(next(iter(tables.values())))
    for lb, table in tables.items():
        if len(table) != T:
            raise RuntimeError(
                f"Object '{lb}' has {len(table)} frames but expected {T}. "
                "Cost file may be corrupted."
            )

    col = {name: k for k, name in enumerate(columns)}
    num_tracks = sum(1 for name in columns if re.fullmatch(r"h\d+_J", name))
    if num_tracks == 0:
        raise ValueError(
            f"'{path}' has no h<m>_J column; regenerate it with cost_function.py."
        )

    first = next(iter(tables.values()))
    frame_indices = first[:, col["frame_idx"]].astype(np.int64)
    timestamps    = first[:, col["timestamp_ms"]]
    hands = [
        HandCostHistory(
            J={lb: table[:, col[f"h{m}_J"]] for lb, table in tables.items()},
            detected=first[:, col[f"h{m}_detected"]] > 0.5,
        )
        for m in range(1, num_tracks + 1)
    ]
    obj_labels = list(tables)

    print(f"[Parser] Loaded costs for {len(obj_labels)} object(s), "
          f"{T} frames each, {num_tracks} hand track(s).")
    print(f"[Parser] Objects: {obj_labels}")

    return obj_labels, frame_indices, timestamps, hands


# ─────────────────────────────────────────────────────────────────────────────
# Temperature-scaled softmax
# ─────────────────────────────────────────────────────────────────────────────

def compute_temperature(J_i: np.ndarray, N: int) -> float:
    """
    tau_i = sigma_Ji * sqrt(N) / 2  (Eq. 13), with sigma_Ji the temporal
    standard deviation of J_i(t).

    Parameters
    ----------
    J_i : cost time-series for object i, shape (T,)
    N   : total number of tracked objects in the scene

    Returns
    -------
    tau_i : temperature scalar (> 0)
    """
    sigma = float(np.std(J_i, ddof=0))
    tau   = sigma * np.sqrt(N) / 2.0
    # Guard against degenerate (constant) cost signals
    return max(tau, 1e-9)


def softmax_probability(
    J:          Dict[str, np.ndarray],
    obj_labels: List[str],
) -> Dict[str, np.ndarray]:
    """
    Parameters
    ----------
    J          : dict[label -> cost array shape (T,)]
    obj_labels : ordered list of object labels

    Returns
    -------
    P : dict[label -> probability array shape (T,)]  each in [0, 1],
        and sum over objects at every t equals 1.
    """
    N = len(obj_labels)
    # Pre-compute per-object temperatures
    tau = {lb: compute_temperature(J[lb], N) for lb in obj_labels}

    # Shape (N, T)
    log_unnorm = np.stack(
        [-J[lb] / tau[lb] for lb in obj_labels], axis=0
    )  # (N, T)

    # Numerically stable softmax: subtract row-wise max
    log_unnorm -= log_unnorm.max(axis=0, keepdims=True)
    exp_vals    = np.exp(log_unnorm)                   # (N, T)
    denom       = exp_vals.sum(axis=0, keepdims=True)  # (1, T)
    P_matrix    = exp_vals / denom                     # (N, T)

    P = {lb: P_matrix[i] for i, lb in enumerate(obj_labels)}

    print("[Softmax] Computed P_i(t) for all objects.")
    for lb in obj_labels:
        print(f"          {lb:<30s}  tau={tau[lb]:.4f}  "
              f"mean P={np.mean(P[lb]):.4f}  max P={np.max(P[lb]):.4f}")

    return P


def interaction_scores(
    hands:      List[HandCostHistory],
    obj_labels: List[str],
) -> Dict[str, np.ndarray]:
    """
    Object-wise interaction score S_i(t).

    One hand track: S_i(t) is the softmax score of Eq. 12.
    Two hand tracks: S_i(t) = max_m S_{i,m}(t)  (Eq. 14), where S_{i,m} is the
    softmax score of hand m alone and S_{i,m}(t) = 0 when hand m is not
    detected at frame t.
    """
    per_hand = []
    for m, hand in enumerate(hands, start=1):
        print(f"  Hand track {m}:")
        per_hand.append(softmax_probability(hand.J, obj_labels))

    if len(hands) == 1:
        return per_hand[0]

    return {
        lb: np.max(
            [np.where(hand.detected, S[lb], 0.0) for hand, S in zip(hands, per_hand)],
            axis=0,
        )
        for lb in obj_labels
    }


def single_object_cost(hands: List[HandCostHistory], label: str) -> np.ndarray:
    """
    J_1(t) for the N = 1 case, where the softmax gives S_1(t) = 1 and cannot
    discriminate frames.

    With two hand tracks, J_1(t) is the lowest cost among the hands detected at
    frame t (the counterpart of the max in Eq. 14); on frames where no hand is
    detected, the lowest cost over all tracks is used.
    """
    costs    = np.stack([hand.J[label] for hand in hands])
    detected = np.stack([hand.detected for hand in hands])
    lowest_detected = np.where(detected, costs, np.inf).min(axis=0)
    return np.where(detected.any(axis=0), lowest_detected, costs.min(axis=0))


# ─────────────────────────────────────────────────────────────────────────────
# Savitzky-Golay smoothing and peak selection
# ─────────────────────────────────────────────────────────────────────────────

def smooth(signal: np.ndarray) -> np.ndarray:
    """Savitzky-Golay filter, window 20 frames and polynomial order 2 [29]."""
    window = min(SG_WINDOW_LENGTH, len(signal))
    return savgol_filter(signal, window_length=window, polyorder=SG_POLYORDER)


def retained_peaks(signal: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Local maxima of *signal* strictly above its 90th percentile. No minimum
    distance between peaks is imposed.

    Returns the retained peak indices and the threshold.
    """
    threshold = float(np.percentile(signal, 90))
    peaks, _ = find_peaks(signal)
    return peaks[signal[peaks] > threshold].astype(np.int64), threshold


def select_keyframes(
    peaks:         Dict[str, np.ndarray],
    scores:        Dict[str, np.ndarray],
    frame_indices: np.ndarray,
    timestamps:    np.ndarray,
) -> List[Keyframe]:
    """
    One keyframe per retained peak, labelled with the object whose signal
    produced the peak. Peaks of different objects at the same frame are kept
    as separate candidate events (no duplicate suppression or merging).

    peaks  : object label -> retained peak indices into the T frames
    scores : object label -> smoothed score S~_i(t), shape (T,)

    Returns the keyframes in chronological order.
    """
    keyframes = [
        Keyframe(
            frame_idx    = int(frame_indices[t]),
            timestamp_ms = float(timestamps[t]),
            object_label = label,
            probability  = float(scores[label][t]),
        )
        for label, label_peaks in peaks.items()
        for t in label_peaks
    ]
    keyframes.sort(key=lambda kf: (kf.frame_idx, kf.object_label))
    return keyframes


# ─────────────────────────────────────────────────────────────────────────────
# Output writer
# ─────────────────────────────────────────────────────────────────────────────

def save_probability_results(
    output_path:   str,
    obj_labels:    List[str],
    frame_indices: np.ndarray,
    timestamps:    np.ndarray,
    signal_name:   str,
    raw:           Dict[str, np.ndarray],
    smoothed:      Dict[str, np.ndarray],
    thresholds:    Dict[str, str],
    keyframes:     List[Keyframe],
) -> None:
    """
    File structure
    --------------
    [Header]
    [Per-object block]   — one block per tracked object
        Columns: frame_idx  timestamp_ms  <signal>_raw  <signal>_smooth
        where <signal> is P (score S_i, N >= 2) or J (cost J_1, N = 1)
    [Keyframe table]
        Columns: rank  frame_idx  timestamp_ms  object  probability

    thresholds : object label -> description of the peak threshold used
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    T   = len(frame_indices)
    COL = 16   # fixed column width

    def _f(x: float) -> str:
        return f"{x:{COL}.6f}"

    if signal_name == "P":
        method = ["Temperature-scaled softmax       S_i(t)   (Eqs. 12-14)",
                  "Savitzky-Golay smoothing         S~_i(t)",
                  "Local maxima above P90 of S~_i(t), per object"]
    else:
        method = ["Single object (N = 1): softmax bypassed, cost J_1(t)",
                  "Savitzky-Golay smoothing         J~_1(t)",
                  "Local minima below P10 of J~_1(t)"]

    with open(output_path, "w", encoding="utf-8") as fh:

        # ── File header ───────────────────────────────────────────────────────
        fh.write("# ============================================================\n")
        fh.write("# Hand-Object Interaction Probability  —  time history\n")
        fh.write("#\n")
        fh.write(f"# Cost source     : {COST_FILE_PATH}\n")
        fh.write(f"# Total frames    : {T}\n")
        fh.write(f"# Tracked objects : {', '.join(obj_labels)}\n")
        fh.write(f"# Keyframes found : {len(keyframes)}\n")
        fh.write("#\n")
        fh.write("# Method:\n")
        for step, text in enumerate(method, start=1):
            fh.write(f"#   {step}. {text}\n")
        fh.write("# ============================================================\n\n")

        # ── Per-object blocks ─────────────────────────────────────────────────
        for lb in obj_labels:
            fh.write(f"# {'=' * 58}\n")
            fh.write(f"# OBJECT: {lb}\n")
            fh.write(f"#   Peak threshold: {thresholds[lb]}\n")
            fh.write(f"# {'=' * 58}\n")

            cols = ["frame_idx", "timestamp_ms", f"{signal_name}_raw", f"{signal_name}_smooth"]
            fh.write("#" + "".join(f"{c:>{COL}}" for c in cols) + "\n")

            for t in range(T):
                row = [
                    f"{frame_indices[t]:{COL}d}",
                    f"{timestamps[t]:{COL}.3f}",
                    _f(raw[lb][t]),
                    _f(smoothed[lb][t]),
                ]
                fh.write(" ".join(row) + "\n")

            fh.write("\n")

        # ── Keyframe table ────────────────────────────────────────────────────
        fh.write("# ============================================================\n")
        fh.write("# KEYFRAME TABLE\n")
        fh.write("#   Each row = one retained peak; object = object i* whose\n")
        fh.write("#   smoothed signal generated the peak\n")
        fh.write("# ============================================================\n")

        kf_cols = ["rank", "frame_idx", "timestamp_ms", "object", "probability"]
        fh.write("#" + "".join(f"{c:>{COL}}" for c in kf_cols) + "\n")

        for rank, kf in enumerate(keyframes, start=1):
            row = [
                f"{rank:{COL}d}",
                f"{kf.frame_idx:{COL}d}",
                f"{kf.timestamp_ms:{COL}.3f}",
                f"{kf.object_label:>{COL}s}",
                _f(kf.probability),
            ]
            fh.write(" ".join(row) + "\n")

    print(f"[Writer] Probability results saved to '{output_path}'")


def compute_interaction_probability(
    cost_path:   str = COST_FILE_PATH,
    output_path: str = OUTPUT_PATH,
) -> Tuple[Dict[str, np.ndarray], List[Keyframe]]:
    """
    Keyframe extraction (Sec. III-C).

    N >= 2 objects: smooth each object's interaction score S_i(t) and keep its
    local maxima above the 90th percentile of the smoothed score.
    N = 1 object:   S_1(t) = 1 carries no information, so smooth the cost
    J_1(t) instead and keep its local minima below the 10th percentile.

    Parameters
    ----------
    cost_path   : path to the cost_function.txt file
    output_path : path for the output interaction_probability.txt file

    Returns
    -------
    smoothed  : dict[label -> smoothed signal, shape (T,)]: S~_i, or J~_1 when N = 1
    keyframes : chronologically ordered list of Keyframe namedtuples
    """
    print("\n" + "=" * 60)
    print("  Parse cost file")
    print("=" * 60)
    obj_labels, frame_indices, timestamps, hands = parse_cost_file(cost_path)

    peaks:      Dict[str, np.ndarray] = {}
    thresholds: Dict[str, str]        = {}

    if len(obj_labels) >= 2:
        print("\n" + "=" * 60)
        print("  Temperature-scaled softmax  [Eqs. 12-14]")
        print("=" * 60)
        signal_name = "P"
        raw      = interaction_scores(hands, obj_labels)
        smoothed = {lb: np.clip(smooth(raw[lb]), 0.0, 1.0) for lb in obj_labels}
        scores   = smoothed
        for lb in obj_labels:
            peaks[lb], threshold = retained_peaks(smoothed[lb])
            thresholds[lb] = f"P90 of smoothed score = {threshold:.6f}"
    else:
        (label,) = obj_labels
        print(f"\n[N=1]  Only '{label}' is tracked: softmax bypassed, "
              "keyframes at local minima of the smoothed cost J_1(t).")
        signal_name = "J"
        raw      = {label: single_object_cost(hands, label)}
        smoothed = {label: smooth(raw[label])}
        scores   = {label: np.ones(len(frame_indices))}    # S_1(t) = 1
        # Local minima of J~ below its P10 = local maxima of -J~ above its P90.
        peaks[label], negated_threshold = retained_peaks(-smoothed[label])
        thresholds[label] = f"P10 of smoothed cost = {-negated_threshold:.6f}"

    print("\n" + "=" * 60)
    print(f"  Savitzky-Golay smoothing (window={SG_WINDOW_LENGTH}, order={SG_POLYORDER})"
          " and peak selection")
    print("=" * 60)
    for lb in obj_labels:
        print(f"  {lb:<30s}  {thresholds[lb]}  peaks={len(peaks[lb])}"
              + (f"  @ frames {frame_indices[peaks[lb]].tolist()}" if len(peaks[lb]) else ""))

    keyframes = select_keyframes(peaks, scores, frame_indices, timestamps)

    save_probability_results(
        output_path   = output_path,
        obj_labels    = obj_labels,
        frame_indices = frame_indices,
        timestamps    = timestamps,
        signal_name   = signal_name,
        raw           = raw,
        smoothed      = smoothed,
        thresholds    = thresholds,
        keyframes     = keyframes,
    )

    # ── Console summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  KEYFRAME SUMMARY")
    print("=" * 60)
    print(f"  {'Rank':>5}  {'Frame':>7}  {'Time (ms)':>12}  "
          f"{'Object':<30}  {'S̃':>8}")
    print("  " + "-" * 68)
    for rank, kf in enumerate(keyframes, start=1):
        print(f"  {rank:>5}  {kf.frame_idx:>7}  {kf.timestamp_ms:>12.1f}  "
              f"{kf.object_label:<30}  {kf.probability:>8.4f}")

    print(f"\n  Total keyframes extracted: {len(keyframes)}")
    if not keyframes:
        print("  No peak retained: acquire a new demonstration video and restart.")
    print("=" * 60)

    return smoothed, keyframes



def get_keyframe_indices(keyframes: List[Keyframe]) -> List[int]:
    """

    Parameters
    ----------
    keyframes : output of compute_interaction_probability()

    Returns
    -------
    list of integer frame indices
    """
    return [kf.frame_idx for kf in keyframes]


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    P_smooth, keyframes = compute_interaction_probability(
        cost_path   = COST_FILE_PATH,
        output_path = OUTPUT_PATH,
    )

    # Expose the final keyframe indices as a plain list
    kf_indices = get_keyframe_indices(keyframes)
    print(f"\n[DONE]  Keyframe indices: {kf_indices}")