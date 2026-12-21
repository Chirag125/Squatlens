import math

from analysis.quality_checks import (
    finite,
    plate_usable,
)

from analysis.tracking_quality import (
    TrackingQualityEvaluator,
)


def summarize_reps(
    frames,
    repetitions,
    fps=None,
    initialization=None,
):

    results = []

    evaluator = TrackingQualityEvaluator()

    frames = sorted(
        frames,
        key=lambda frame: frame["frame_id"],
    )

    # Recover FPS from timestamps when an older caller
    # does not explicitly provide it.

    if fps is None:

        if len(frames) >= 2:

            elapsed_ms = (
                frames[-1]["timestamp_ms"]
                - frames[0]["timestamp_ms"]
            )

            frame_distance = (
                frames[-1]["frame_id"]
                - frames[0]["frame_id"]
            )

            if elapsed_ms > 0:

                fps = (
                    frame_distance * 1000
                    / elapsed_ms
                )

    if not finite(fps) or fps <= 0:

        raise ValueError(
            "Cannot establish tracking FPS"
        )

    # Initialization can occur before the first
    # repetition begins.

    if initialization is None:

        initialization = next(
            (
                frame["initialization"]
                for frame in frames
                if frame.get("initialization")
            ),
            None,
        )

    for rep in repetitions:

        start_id = rep["start_frame"]
        bottom_id = rep["bottom_frame"]
        end_id = rep["end_frame"]

        rows = [
            frame for frame in frames
            if start_id
            <= frame["frame_id"]
            <= end_id
        ]

        expected_frames = end_id - start_id + 1

        if len(rows) != expected_frames:

            raise ValueError(
                f"Missing tracking records for "
                f"repetition {rep['rep_id']}"
            )

        valid = [
            frame for frame in rows
            if plate_usable(frame)
        ]

        offsets = [
            frame["x"] - frame["midfoot_x"]
            for frame in valid
            if finite(frame.get("midfoot_x"))
        ]

        by_id = {
            frame["frame_id"]: frame
            for frame in valid
        }

        start = by_id.get(start_id)
        bottom = by_id.get(bottom_id)

        # Require the actual start and bottom frames.
        # Do not silently substitute neighbouring frames.

        descent_available = (
            start is not None
            and bottom is not None
        )

        metrics = {
            "rep_id": rep["rep_id"],

            "frames": len(rows),

            "valid_frames": len(valid),

            "coverage": (
                len(valid) / len(rows)
                if rows else 0.0
            ),

            "horizontal_range_px": (
                max(frame["x"] for frame in valid)
                - min(frame["x"] for frame in valid)
                if len(valid) >= 2
                else None
            ),

            "descent_vertical_px": (
                bottom["y"] - start["y"]
                if descent_available
                else None
            ),

            "descent_horizontal_px": (
                bottom["x"] - start["x"]
                if descent_available
                else None
            ),

            "midfoot_coverage": (
                len(offsets) / len(rows)
                if rows else 0.0
            ),

            "midfoot_rmse_px": (
                math.sqrt(
                    sum(x * x for x in offsets)
                    / len(offsets)
                )
                if offsets else None
            ),

            "max_abs_midfoot_offset_px": (
                max(map(abs, offsets))
                if offsets else None
            ),

            "endpoint_availability": {
                "start": start is not None,
                "bottom": bottom is not None,
                "end": end_id in by_id,
            },
        }

        rep_initialization = initialization

        if (
            initialization
            and initialization.get(
                "frame_id", 0
            ) > end_id
        ):

            rep_initialization = None

        quality = evaluator.evaluate(
            rows=rows,
            fps=fps,
            initialization=rep_initialization,
            identity_verified=False,
        )

        quality["measurement_quality"] = (
            evaluator.measurement_quality(
                metrics,
                quality,
            )
        )

        if not descent_available:

            quality["limitations"].append(
                "Descent displacement is unavailable "
                "because a required endpoint is missing."
            )

        metrics["quality"] = quality

        results.append(metrics)

    return results