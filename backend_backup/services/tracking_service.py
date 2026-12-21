import time
import math
import cv2

from pathlib import Path
from collections import Counter, deque

from tracking.barbell_detector_v3 import BarbellDetector
from tracking.barbell_tracker_v3 import BarbellTracker

from analysis.barbell_metrics import summarize_reps

from services.storage import JobStorage

from services.pose_service import (
    draw_landmarks,
    draw_metrics,
)


def process_tracking(
    video_path,
    rep_data,
    output_dir,
    mode="hybrid",
    interval=10,
    include_pose_overlay=True,
):

    video_path = Path(video_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if mode == "detection":

        mode = "detect"

    if mode not in {"hybrid", "detect"}:

        raise ValueError(
            f"Unsupported tracking mode: {mode}"
        )

    if interval < 1:

        raise ValueError(
            "Tracking interval must be positive"
        )

    records = {
        record["frame_id"]: record
        for record in rep_data["frames"]
    }

    repetitions = rep_data["repetitions"]

    selected_side = rep_data["selected_side"]

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            f"Cannot open video: {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if (
        not math.isfinite(fps)
        or fps <= 0
        or min(width, height) <= 0
    ):

        cap.release()

        raise RuntimeError(
            "Invalid video metadata"
        )

    output_path = (
        output_dir / "barbell_annotated.mp4"
    )

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():

        cap.release()
        writer.release()

        raise RuntimeError(
            "Cannot create tracking video writer"
        )

    rows = []

    trail = deque(
        maxlen=max(2, round(fps * 2))
    )

    elapsed = 0.0

    try:

        tracker = BarbellTracker(
            BarbellDetector(),
            interval,
            mode == "detect",
        )

        while True:

            ok, frame = cap.read()

            if not ok:

                break

            frame_id = len(rows)

            if frame_id not in records:

                raise RuntimeError(
                    f"Missing pose record for "
                    f"frame {frame_id}"
                )

            record = records[frame_id]

            # Track using the original frame,
            # before drawing any annotations.

            start = time.perf_counter()

            plate = tracker.update(
                frame,
                record.get("landmarks") or {},
                selected_side,
                frame_id,
            )

            elapsed += (
                time.perf_counter() - start
            )

            metrics = (
                record.get("metrics") or {}
            )

            midfoot = metrics.get("midfoot_x")

            if (
                midfoot is not None
                and not math.isfinite(midfoot)
            ):

                midfoot = None

            row = {
                "frame_id": frame_id,

                "timestamp_ms": record.get(
                    "timestamp_ms",
                    round(frame_id * 1000 / fps),
                ),

                "midfoot_x": midfoot,

                **plate,
            }

            rows.append(row)

            # Pose overlay

            if include_pose_overlay:

                frame = draw_landmarks(
                    frame,
                    record.get("landmarks"),
                    selected_side,
                )

                frame = draw_metrics(
                    frame,
                    metrics,
                )

            # Barbell overlay

            if plate["x"] is not None:

                center = (
                    round(plate["x"]),
                    round(plate["y"]),
                )

                color = (
                    (0, 255, 0)
                    if plate["status"] == "detected"
                    else (0, 200, 255)
                )

                cv2.circle(
                    frame,
                    center,
                    round(plate["radius"]),
                    color,
                    2,
                )

                cv2.circle(
                    frame,
                    center,
                    4,
                    color,
                    -1,
                )

                trail.append(center)

                for a, b in zip(
                    trail,
                    list(trail)[1:],
                ):

                    cv2.line(
                        frame,
                        a,
                        b,
                        (255, 255, 0),
                        2,
                    )

            else:

                trail.clear()

            # Midfoot reference line

            if midfoot is not None:

                x = round(midfoot)

                cv2.line(
                    frame,
                    (x, 0),
                    (x, height - 1),
                    (255, 0, 255),
                    1,
                )

            cv2.putText(
                frame,
                f"Plate estimate: {plate['status']} (unverified)",
                (15, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            for rep in repetitions:
                if rep["start_frame"] <= frame_id <= rep["end_frame"]:
                    phase = ("BOTTOM" if frame_id == rep["bottom_frame"] else
                             "Descent" if frame_id < rep["bottom_frame"] else "Ascent")
                    label = f"Rep {rep['rep_id']} | {phase}"
                    if rep.get("segmentation_validation", {}).get("status") == "uncertain":
                        label += " (uncertain)"
                    cv2.putText(frame, label, (12, height - 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                    break
            writer.write(frame)

    finally:

        cap.release()
        writer.release()

    if not rows:

        raise RuntimeError(
            "No tracking frames decoded"
        )

    if len(rows) != len(records):

        raise RuntimeError(
            "Pose and tracking frame counts differ"
        )

    counts = dict(
        Counter(
            row["status"]
            for row in rows
        )
    )

    result = {
        "mode": mode,
        "tracker_version": "v3",
        "initialization": tracker.initialization,
        "identity_verified": False,
        "fps": fps,
        "width": width,
        "height": height,

        "tracking_seconds": elapsed,

        "tracking_fps": (
            len(rows) / elapsed
            if elapsed
            else None
        ),

        "counts": counts,

        "repetitions": repetitions,

        "rep_metrics": summarize_reps(
            rows,
            repetitions,
            fps=fps,
            initialization=tracker.initialization,
        ),

        "frames": rows,
    }

    JobStorage.write_json(
        output_dir / "barbell_tracking.json",
        result,
    )

    return result
