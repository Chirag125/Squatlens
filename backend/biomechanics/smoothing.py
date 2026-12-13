import numpy as np

from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from config import (
    MEDIAN_WINDOW_SECONDS,
    SAVGOL_WINDOW_SECONDS,
    SAVGOL_POLYORDER
)


def get_window_size(seconds, fps, length):

    window = max(1, round(seconds * fps))

    if window % 2 == 0:
        window += 1

    max_window = (
        length if length % 2 == 1
        else length - 1
    )

    return max(1, min(window, max_window))


def smooth_signal(values, fps):

    if fps <= 0:
        raise ValueError("FPS must be positive")

    raw = np.asarray(values, dtype=float)

    smoothed = raw.copy()

    valid = np.isfinite(raw)

    # Find contiguous valid segments.
    # Do not smooth across missing measurements.

    boundaries = np.diff(
        np.concatenate(([False], valid, [False]))
        .astype(int)
    )

    starts = np.where(boundaries == 1)[0]
    ends = np.where(boundaries == -1)[0]

    for start, end in zip(starts, ends):

        segment = raw[start:end]

        median_window = get_window_size(
            MEDIAN_WINDOW_SECONDS,
            fps,
            len(segment)
        )

        savgol_window = get_window_size(
            SAVGOL_WINDOW_SECONDS,
            fps,
            len(segment)
        )

        filtered = median_filter(
            segment,
            size=median_window,
            mode="nearest"
        )

        if savgol_window > SAVGOL_POLYORDER:

            filtered = savgol_filter(
                filtered,
                window_length=savgol_window,
                polyorder=SAVGOL_POLYORDER,
                mode="interp"
            )

        smoothed[start:end] = filtered

    return [
        float(value) if np.isfinite(value)
        else None
        for value in smoothed
    ]


def smooth_frame_metrics(records, fps):

    metric_names = [
        "knee_angle",
        "hip_angle",
        "back_angle",
        "depth_proxy_px",
        "midfoot_x"
    ]

    for record in records:
        record["smoothed_metrics"] = {}

    for metric in metric_names:

        values = [
            record["metrics"].get(metric)
            for record in records
        ]

        smoothed = smooth_signal(values, fps)

        for record, value in zip(records, smoothed):

            if value is not None and metric.endswith("_angle"):
                value = float(np.clip(value, 0, 180))

            record["smoothed_metrics"][metric] = value

    return records