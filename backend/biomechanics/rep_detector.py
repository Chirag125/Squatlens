from enum import Enum

from config import (
    STANDING_ANGLE,
    DESCENT_ANGLE,
    MIN_REP_EXCURSION,
    BOTTOM_REVERSAL,
    MIN_REP_DURATION,
    MAX_REP_DURATION
)


class RepState(Enum):

    SEEK_STANDING = "seeking_standing"
    STANDING = "standing"
    DESCENDING = "descending"
    ASCENDING = "ascending"


def get_angle(record):

    return record["smoothed_metrics"].get(
        "knee_angle"
    )


def summarize_rep(records, start, bottom, end, rep_id):

    segment = records[start:end + 1]

    start_record = records[start]
    bottom_record = records[bottom]
    end_record = records[end]

    def minimum(metric, source):

        values = [
            record[source].get(metric)
            for record in segment
        ]

        valid = [
            value for value in values
            if value is not None
        ]

        return min(valid) if valid else None

    start_time = start_record["timestamp_ms"] / 1000
    bottom_time = bottom_record["timestamp_ms"] / 1000
    end_time = end_record["timestamp_ms"] / 1000

    return {
        "rep_id": rep_id,

        "start_frame": start_record["frame_id"],
        "bottom_frame": bottom_record["frame_id"],
        "end_frame": end_record["frame_id"],

        "start_time": start_time,
        "bottom_time": bottom_time,
        "end_time": end_time,

        "duration": end_time - start_time,

        "descent_duration": bottom_time - start_time,
        "ascent_duration": end_time - bottom_time,

        "min_knee_angle": minimum(
            "knee_angle", "smoothed_metrics"
        ),

        "min_hip_angle": minimum(
            "hip_angle", "smoothed_metrics"
        ),

        "min_back_angle": minimum(
            "back_angle", "smoothed_metrics"
        ),

        "raw_min_knee_angle": minimum(
            "knee_angle", "metrics"
        ),

        "raw_min_hip_angle": minimum(
            "hip_angle", "metrics"
        ),

        "raw_min_back_angle": minimum(
            "back_angle", "metrics"
        ),

        "bottom_metrics": bottom_record[
            "smoothed_metrics"
        ].copy(),

        "raw_bottom_metrics": bottom_record[
            "metrics"
        ].copy()
    }


def detect_repetitions(records):

    state = RepState.SEEK_STANDING

    repetitions = []

    start_index = None
    bottom_index = None
    last_standing_index = None

    for index, record in enumerate(records):

        angle = get_angle(record)

        # Missing evidence invalidates an active cycle.
        # Never assume movement across an occlusion.

        if angle is None:

            state = RepState.SEEK_STANDING

            start_index = None
            bottom_index = None
            last_standing_index = None

            continue

        if state == RepState.SEEK_STANDING:

            if angle >= STANDING_ANGLE:

                state = RepState.STANDING
                last_standing_index = index

            continue

        if state == RepState.STANDING:

            if angle >= STANDING_ANGLE:

                last_standing_index = index

            elif angle <= DESCENT_ANGLE:

                start_index = last_standing_index
                bottom_index = index

                state = RepState.DESCENDING

            continue

        # Timeout for an active repetition.

        elapsed = (
            record["timestamp_ms"]
            - records[start_index]["timestamp_ms"]
        ) / 1000

        if elapsed > MAX_REP_DURATION:

            state = RepState.SEEK_STANDING

            start_index = None
            bottom_index = None
            last_standing_index = None

            if angle >= STANDING_ANGLE:

                state = RepState.STANDING
                last_standing_index = index

            continue

        # Track the lowest observed angle.
        # This also handles a second dip near the bottom.

        if angle < get_angle(records[bottom_index]):

            bottom_index = index
            state = RepState.DESCENDING

        bottom_angle = get_angle(
            records[bottom_index]
        )

        if state == RepState.DESCENDING:

            if angle - bottom_angle >= BOTTOM_REVERSAL:

                state = RepState.ASCENDING

        if angle >= STANDING_ANGLE:

            start_angle = get_angle(
                records[start_index]
            )

            excursion = start_angle - bottom_angle

            valid_rep = (
                state == RepState.ASCENDING
                and excursion >= MIN_REP_EXCURSION
                and MIN_REP_DURATION <= elapsed
                <= MAX_REP_DURATION
            )

            if valid_rep:

                repetitions.append(
                    summarize_rep(
                        records,
                        start_index,
                        bottom_index,
                        index,
                        len(repetitions) + 1
                    )
                )

            state = RepState.STANDING

            last_standing_index = index
            start_index = None
            bottom_index = None

    return repetitions