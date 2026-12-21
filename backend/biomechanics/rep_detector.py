
import numpy as np

from scipy.signal import find_peaks

from biomechanics.motion_signals import (
    build_motion_signals,
)

from biomechanics.rep_detector_v1 import (
    summarize_rep,
)

from config import (
    MIN_REP_DURATION,
    MAX_REP_DURATION,
)


# Engineering parameters, not squat standards.

MIN_PROMINENCE = 0.25

MIN_PEAK_DISTANCE_SECONDS = 0.6

MIN_PHASE_SECONDS = 0.2

BOUNDARY_FRACTION = 0.12

MIN_MOTION_COVERAGE = 0.85

MIN_RETURN_FRACTION = 0.75

MIN_SUPPORTING_KNEE_EXCURSION = 15.0


def valid_segments(signal):

    valid = np.isfinite(signal)

    boundaries = np.diff(
        np.concatenate(([False], valid, [False]))
        .astype(int)
    )

    starts = np.where(boundaries == 1)[0]
    ends = np.where(boundaries == -1)[0]

    return zip(starts, ends)


def get_knee_evidence(records, start, end):

    values = [
        record.get("smoothed_metrics", {}).get(
            "knee_angle"
        )
        for record in records[start:end + 1]
    ]

    valid = [
        value for value in values
        if value is not None
        and np.isfinite(value)
    ]

    if not valid:
        return {
            "coverage": 0.0,
            "excursion_deg": None,
        }

    return {
        "coverage": len(valid) / len(values),
        "excursion_deg": float(
            max(valid) - min(valid)
        ),
    }


def find_boundaries(
    signal,
    peak,
    left_limit,
    right_limit,
):

    left = signal[left_limit:peak + 1]

    right = signal[peak:right_limit + 1]

    left_min = left_limit + int(np.argmin(left))

    right_min = peak + int(np.argmin(right))

    descent = signal[peak] - signal[left_min]

    ascent = signal[peak] - signal[right_min]

    start_threshold = (
        signal[left_min]
        + BOUNDARY_FRACTION * descent
    )

    end_threshold = (
        signal[left_min]
        + BOUNDARY_FRACTION * descent
    )

    start = left_min

    for index in range(peak - 1, left_min - 1, -1):

        if signal[index] <= start_threshold:
            start = index
            break

    end = right_min

    for index in range(peak + 1, right_min + 1):

        if signal[index] <= end_threshold:
            end = index
            break

    return start, end, descent, ascent


def evaluate_candidate(
    records,
    motion,
    start,
    bottom,
    end,
    descent,
    ascent,
):

    duration = (
        records[end]["timestamp_ms"]
        - records[start]["timestamp_ms"]
    ) / 1000

    descent_duration = (
        records[bottom]["timestamp_ms"]
        - records[start]["timestamp_ms"]
    ) / 1000

    ascent_duration = (
        records[end]["timestamp_ms"]
        - records[bottom]["timestamp_ms"]
    ) / 1000

    if not MIN_REP_DURATION <= duration <= MAX_REP_DURATION:
        return None

    if min(
        descent_duration,
        ascent_duration,
    ) < MIN_PHASE_SECONDS:
        return None

    if descent < MIN_PROMINENCE:
        return None

    if ascent < MIN_PROMINENCE:
        return None

    coverage = float(
        np.mean(motion["observed"][start:end + 1])
    )

    if coverage < MIN_MOTION_COVERAGE:
        return None

    hip = motion["hip_y"]
    shoulder = motion["shoulder_y"]
    scale = motion["torso_scale_px"]

    hip_descent = (
        hip[bottom] - hip[start]
    ) / scale

    shoulder_descent = (
        shoulder[bottom] - shoulder[start]
    ) / scale

    hip_ascent = (
        hip[bottom] - hip[end]
    ) / scale

    shoulder_ascent = (
        shoulder[bottom] - shoulder[end]
    ) / scale

    # Both landmarks must support the overall
    # direction of the movement.

    if min(
        hip_descent,
        shoulder_descent,
        hip_ascent,
        shoulder_ascent,
    ) <= 0:
        return None

    knee = get_knee_evidence(
        records, start, end
    )

    warnings = []

    return_fraction = ascent / descent

    if return_fraction < MIN_RETURN_FRACTION:

        warnings.append(
            "Return toward the initial standing "
            "baseline could not be verified."
        )

    if knee["coverage"] < 0.8:

        warnings.append(
            "Knee-angle evidence is incomplete."
        )

    if (
        knee["excursion_deg"] is None
        or knee["excursion_deg"]
        < MIN_SUPPORTING_KNEE_EXCURSION
    ):

        warnings.append(
            "Knee flexion does not sufficiently "
            "corroborate the movement cycle."
        )

    return {
        "method": "multi_signal_peak_v2",

        "quality": (
            "uncertain" if warnings else "supported"
        ),

        "completion": (
            "unverified"
            if return_fraction < MIN_RETURN_FRACTION
            else "supported"
        ),

        "motion_side": motion["side"],

        "motion_coverage": coverage,

        "torso_scale_px": scale,

        "normalized_descent": float(descent),

        "normalized_ascent": float(ascent),

        "return_fraction": float(return_fraction),

        "hip_descent": float(hip_descent),

        "shoulder_descent": float(shoulder_descent),

        "hip_ascent": float(hip_ascent),

        "shoulder_ascent": float(shoulder_ascent),

        "knee_evidence": knee,

        "warnings": warnings,
    }


def detect_repetitions(records, side=None):

    if len(records) < 3:
        return []

    try:

        motion = build_motion_signals(
            records, side=side
        )

    except ValueError:

        return []

    signal = motion["displacement"]

    fps = motion["fps"]

    repetitions = []

    min_distance = max(
        1,
        round(
            MIN_PEAK_DISTANCE_SECONDS * fps
        ),
    )

    for segment_start, segment_end in valid_segments(
        signal
    ):

        segment = signal[segment_start:segment_end]

        if len(segment) < 3:
            continue

        peaks, _ = find_peaks(
            segment,
            prominence=MIN_PROMINENCE,
            distance=min_distance,
        )

        peaks = peaks + segment_start

        for position, bottom in enumerate(peaks):

            bottom = int(bottom)

            left_limit = (
                segment_start
                if position == 0
                else int(peaks[position - 1])
            )

            right_limit = (
                segment_end - 1
                if position == len(peaks) - 1
                else int(peaks[position + 1])
            )

            start, end, descent, ascent = (
                find_boundaries(
                    signal,
                    bottom,
                    left_limit,
                    right_limit,
                )
            )

            if not start < bottom < end:
                continue

            quality = evaluate_candidate(
                records,
                motion,
                start,
                bottom,
                end,
                descent,
                ascent,
            )

            if quality is None:
                continue

            repetition = summarize_rep(
                records,
                start,
                bottom,
                end,
                len(repetitions) + 1,
            )

            repetition["segmentation"] = quality

            repetitions.append(repetition)

    return repetitions
