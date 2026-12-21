
import cv2

from pathlib import Path

from vision.video_processor import VideoProcessor
from vision.pose_estimator import PoseEstimator

from vision.quality_validator import (
    select_body_side,
    is_valid_landmark,
)

from biomechanics.angles import calculate_metrics

from services.storage import JobStorage


CONNECTIONS = [
    ("shoulder", "hip"),
    ("hip", "knee"),
    ("knee", "ankle"),
    ("ankle", "heel"),
    ("heel", "foot_index"),
    ("foot_index", "ankle"),
]


def draw_landmarks(frame, landmarks, side):

    if landmarks is None:

        return frame

    for first, second in CONNECTIONS:

        a = landmarks.get(f"{side}_{first}")
        b = landmarks.get(f"{side}_{second}")

        if a is None or b is None:

            continue

        if not (
            is_valid_landmark(a)
            and is_valid_landmark(b)
        ):

            continue

        point_a = (
            int(a["x"]),
            int(a["y"]),
        )

        point_b = (
            int(b["x"]),
            int(b["y"]),
        )

        cv2.line(
            frame,
            point_a,
            point_b,
            (0, 255, 0),
            2,
        )

    for name, point in landmarks.items():

        if not name.startswith(side):

            continue

        if not is_valid_landmark(point):

            continue

        cv2.circle(
            frame,
            (
                int(point["x"]),
                int(point["y"]),
            ),
            4,
            (0, 255, 0),
            -1,
        )

    return frame


def draw_metrics(frame, metrics):

    for index, (name, value) in enumerate(
        metrics.items()
    ):

        display = (
            f"{value:.2f}"
            if value is not None
            else "Unavailable"
        )

        cv2.putText(
            frame,
            f"{name}: {display}",
            (15, 30 + index * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )

    return frame


def process_pose(
    video_path,
    output_dir,
    render_video=True,
):

    video_path = Path(video_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []

    # Pass 1: Pose estimation

    with VideoProcessor(
        video_path
    ) as video, PoseEstimator() as estimator:

        metadata = video.get_metadata()

        for index, timestamp, frame in (
            video.read_frames()
        ):

            landmarks = estimator.detect(
                frame,
                timestamp,
            )

            records.append({
                "frame_id": index,
                "timestamp_ms": timestamp,
                "landmarks": landmarks,
            })

    if not records:

        raise RuntimeError(
            "No video frames could be decoded"
        )

    metadata["reported_frame_count"] = (
        metadata["frame_count"]
    )

    metadata["decoded_frame_count"] = len(
        records
    )

    metadata["decoded_duration"] = (
        len(records) / metadata["fps"]
    )

    if not any(
        record["landmarks"]
        for record in records
    ):

        raise RuntimeError(
            "No human pose detected in the video"
        )

    side, scores = select_body_side(records)

    # Calculate biomechanical metrics

    for record in records:

        record["metrics"] = calculate_metrics(
            record["landmarks"],
            side,
        )

    result = {
        "metadata": metadata,
        "selected_side": side,
        "side_quality_scores": scores,
        "frames": records,
    }

    # Persist structured evidence

    JobStorage.write_json(
        output_dir / "pose_data.json",
        result,
    )

    # Pass 2: Render pose annotations

    if render_video:

        render_pose_video(
            video_path=video_path,
            output_path=(
                output_dir / "annotated.mp4"
            ),
            pose_data=result,
        )

    return result


def render_pose_video(
    video_path,
    output_path,
    pose_data,
):

    metadata = pose_data["metadata"]
    records = pose_data["frames"]
    side = pose_data["selected_side"]

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        metadata["fps"],
        (
            metadata["width"],
            metadata["height"],
        ),
    )

    if not writer.isOpened():

        raise RuntimeError(
            "Unable to create annotated video"
        )

    rendered_frames = 0

    try:

        with VideoProcessor(video_path) as video:

            for index, timestamp, frame in (
                video.read_frames()
            ):

                if index >= len(records):

                    break

                record = records[index]

                frame = draw_landmarks(
                    frame,
                    record["landmarks"],
                    side,
                )

                frame = draw_metrics(
                    frame,
                    record["metrics"],
                )

                writer.write(frame)

                rendered_frames += 1

    finally:

        writer.release()

    if rendered_frames != len(records):

        raise RuntimeError(
            "Frame count mismatch during rendering"
        )

    return Path(output_path)
