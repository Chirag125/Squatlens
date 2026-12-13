import cv2
import json
import matplotlib.pyplot as plt

from config import (
    SAMPLE_VIDEO_PATH,
    OUTPUT_DIR
)

from vision.video_processor import VideoProcessor
from vision.pose_estimator import PoseEstimator

from vision.quality_validator import (
    select_body_side,
    is_valid_landmark
)

from biomechanics.angles import calculate_metrics


CONNECTIONS = [
    ("shoulder", "hip"),
    ("hip", "knee"),
    ("knee", "ankle"),
    ("ankle", "heel"),
    ("heel", "foot_index"),
    ("foot_index", "ankle")
]


def draw_landmarks(frame, landmarks, side):

    if landmarks is None:
        return frame

    for first, second in CONNECTIONS:

        a = landmarks[f"{side}_{first}"]
        b = landmarks[f"{side}_{second}"]

        if not (
            is_valid_landmark(a)
            and is_valid_landmark(b)
        ):
            continue

        point_a = (
            int(a["x"]),
            int(a["y"])
        )

        point_b = (
            int(b["x"]),
            int(b["y"])
        )

        cv2.line(
            frame,
            point_a,
            point_b,
            (0, 255, 0),
            2
        )

    for name, point in landmarks.items():

        if not name.startswith(side):
            continue

        if not is_valid_landmark(point):
            continue

        x = int(point["x"])
        y = int(point["y"])

        cv2.circle(
            frame,
            (x, y),
            4,
            (0, 255, 0),
            -1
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
            1
        )

    return frame


def plot_metrics(records):

    timestamps = [
        record["timestamp_ms"] / 1000
        for record in records
    ]

    for metric in [
        "knee_angle",
        "hip_angle",
        "back_angle"
    ]:

        values = [
            record["metrics"].get(metric)
            for record in records
        ]

        plt.figure(figsize=(12, 4))

        plt.plot(
            timestamps,
            values,
            label=metric
        )

        plt.xlabel("Time (seconds)")
        plt.ylabel("Angle (degrees)")
        plt.title(metric.replace("_", " ").title())
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{metric}.png",
            dpi=150
        )

        plt.close()


def main():

    records = []

    # PASS 1: Pose inference

    with VideoProcessor(
        SAMPLE_VIDEO_PATH
    ) as video, PoseEstimator() as estimator:

        metadata = video.get_metadata()

        print("Video metadata:", metadata)

        for index, timestamp, frame in video.read_frames():

            landmarks = estimator.detect(
                frame,
                timestamp
            )

            records.append({
                "frame_id": index,
                "timestamp_ms": timestamp,
                "landmarks": landmarks
            })

            if index % 30 == 0:

                print(
                    f"Processed {index}/"
                    f"{metadata['frame_count']}"
                )

    if not records:
        raise RuntimeError("No frames decoded")

    metadata["reported_frame_count"] = metadata[
    "frame_count"
]

    metadata["decoded_frame_count"] = len(records)

    metadata["decoded_duration"] = (
        len(records) / metadata["fps"]
    )

    if (
        metadata["reported_frame_count"]
        != metadata["decoded_frame_count"]
    ):

        print(
            "Warning: Reported frame count differs "
            "from actual decoded frame count"
        )

    if not any(r["landmarks"] for r in records):
        raise RuntimeError("No pose detected")

    side, scores = select_body_side(records)

    print("Selected side:", side)
    print("Quality scores:", scores)

    # Calculate metrics from stored landmarks

    for record in records:

        record["metrics"] = calculate_metrics(
            record["landmarks"],
            side
        )

    # PASS 2: Render annotated video

    output_path = OUTPUT_DIR / "annotated.mp4"

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        metadata["fps"],
        (
            metadata["width"],
            metadata["height"]
        )
    )

    if not writer.isOpened():
        raise RuntimeError(
            "Unable to create annotated video"
        )

    rendered_frames = 0

    try:

        with VideoProcessor(
            SAMPLE_VIDEO_PATH
        ) as video:

            for index, timestamp, frame in video.read_frames():

                if index >= len(records):
                    break

                record = records[index]

                frame = draw_landmarks(
                    frame,
                    record["landmarks"],
                    side
                )

                frame = draw_metrics(
                    frame,
                    record["metrics"]
                )

                writer.write(frame)

                rendered_frames += 1

    finally:
        writer.release()

    if rendered_frames != len(records):
        raise RuntimeError(
            "Frame count mismatch during rendering"
        )

    # Persist structured evidence

    result = {
        "metadata": metadata,
        "selected_side": side,
        "side_quality_scores": scores,
        "frames": records
    }

    with open(
        OUTPUT_DIR / "pose_data.json",
        "w"
    ) as file:

        json.dump(
            result,
            file,
            indent=2,
            allow_nan=False
        )

    plot_metrics(records)

    print("Analysis completed successfully")
    print("Outputs saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()