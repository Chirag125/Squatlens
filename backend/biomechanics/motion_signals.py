
import numpy as np

from biomechanics.smoothing import smooth_signal
from config import MIN_VISIBILITY, MIN_PRESENCE


MAX_INTERPOLATION_SECONDS = 0.15


def get_landmark(record, side, name):

    landmarks = record.get("landmarks") or {}
    point = landmarks.get(f"{side}_{name}")

    if not point:
        return None

    if not point.get("in_frame", False):
        return None

    if point.get("visibility", 0) < MIN_VISIBILITY:
        return None

    if point.get("presence", 0) < MIN_PRESENCE:
        return None

    x = point.get("x")
    y = point.get("y")

    if x is None or y is None:
        return None

    if not np.isfinite([x, y]).all():
        return None

    return np.array([x, y], dtype=float)


def interpolate_short_gaps(values, max_gap):

    values = np.asarray(values, dtype=float).copy()
    valid = np.isfinite(values)

    boundaries = np.diff(
        np.concatenate(([True], valid, [True]))
        .astype(int)
    )

    starts = np.where(boundaries == -1)[0]
    ends = np.where(boundaries == 1)[0]

    for start, end in zip(starts, ends):

        gap = end - start

        if (
            gap > max_gap
            or start == 0
            or end == len(values)
        ):
            continue

        values[start:end] = np.linspace(
            values[start - 1],
            values[end],
            gap + 2,
        )[1:-1]

    return values


def infer_fps(records):

    timestamps = np.asarray(
        [r["timestamp_ms"] for r in records],
        dtype=float,
    )

    differences = np.diff(timestamps)
    differences = differences[differences > 0]

    if not len(differences):
        raise ValueError("Cannot infer video FPS")

    return 1000.0 / np.median(differences)


def select_motion_side(records):

    scores = {}

    for side in ("left", "right"):

        valid = sum(
            get_landmark(r, side, "hip") is not None
            and get_landmark(r, side, "shoulder") is not None
            for r in records
        )

        scores[side] = valid

    return max(scores, key=scores.get)


def build_motion_signals(records, side=None):

    if len(records) < 3:
        raise ValueError("Insufficient frame records")

    fps = infer_fps(records)
    side = side or select_motion_side(records)

    hips = []
    shoulders = []
    torso_lengths = []

    for record in records:

        hip = get_landmark(record, side, "hip")

        shoulder = get_landmark(
            record, side, "shoulder"
        )

        hips.append(
            hip[1] if hip is not None else np.nan
        )

        shoulders.append(
            shoulder[1]
            if shoulder is not None
            else np.nan
        )

        if hip is not None and shoulder is not None:

            length = np.linalg.norm(hip - shoulder)

            if length > 1:
                torso_lengths.append(length)

    if not torso_lengths:
        raise ValueError("No usable torso landmarks")

    torso_scale = float(np.median(torso_lengths))

    hips = np.asarray(hips, dtype=float)
    shoulders = np.asarray(shoulders, dtype=float)

    observed = (
        np.isfinite(hips)
        & np.isfinite(shoulders)
    )

    max_gap = max(
        0,
        int(MAX_INTERPOLATION_SECONDS * fps),
    )

    hip_filled = interpolate_short_gaps(
        hips, max_gap
    )

    shoulder_filled = interpolate_short_gaps(
        shoulders, max_gap
    )

    hip_smooth = np.asarray(
        smooth_signal(hip_filled, fps),
        dtype=float,
    )

    shoulder_smooth = np.asarray(
        smooth_signal(shoulder_filled, fps),
        dtype=float,
    )

    displacement = (
        hip_smooth + shoulder_smooth
    ) / (2 * torso_scale)

    return {
        "fps": fps,
        "side": side,
        "torso_scale_px": torso_scale,
        "hip_y": hip_smooth,
        "shoulder_y": shoulder_smooth,
        "displacement": displacement,
        "observed": observed,
        "coverage": float(np.mean(observed)),
    }
