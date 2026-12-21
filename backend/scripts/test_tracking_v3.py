import argparse
import json
import math
import time

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from tracking.barbell_detector import (
    BarbellDetector,
)

from tracking.barbell_tracker import (
    BarbellTracker as TrackerV2,
)

from tracking.barbell_tracker_v1 import (
    BarbellTracker as TrackerV1,
)


from tracking.barbell_detector_v3 import BarbellDetector as DetectorV3
from tracking.barbell_tracker_v3 import BarbellTracker as TrackerV3


def run_tracker(
    tracker_class,
    video_path,
    pose_data,
    output_dir,
    name,
):

    records = {
        record["frame_id"]: record
        for record in pose_data["frames"]
    }

    side = pose_data["selected_side"]

    tracker = tracker_class(
        DetectorV3() if name == "v3" else BarbellDetector(),
        interval=10,
        detection_only=False,
    )

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Cannot open {video_path}"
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

    video_output = (
        output_dir
        / f"{name}_annotated.mp4"
    )

    writer = cv2.VideoWriter(
        str(video_output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():

        cap.release()
        writer.release()

        raise RuntimeError(
            "Cannot initialize video writer"
        )

    rows = []

    elapsed = 0.0

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame_id = len(rows)

            if frame_id not in records:

                raise RuntimeError(
                    f"Missing pose frame "
                    f"{frame_id}"
                )

            record = records[frame_id]

            start = time.perf_counter()

            plate = tracker.update(
                frame,
                record.get("landmarks") or {},
                side,
                frame_id,
            )

            elapsed += (
                time.perf_counter() - start
            )

            row = {
                "frame_id": frame_id,

                "timestamp_ms": (
                    record["timestamp_ms"]
                ),

                **plate,
            }

            rows.append(row)

            if plate["x"] is not None:

                center = (
                    round(plate["x"]),
                    round(plate["y"]),
                )

                radius = round(
                    plate["radius"]
                )

                color = (
                    (0, 255, 0)
                    if plate["status"]
                    == "detected"
                    else (0, 200, 255)
                )

                cv2.circle(
                    frame,
                    center,
                    radius,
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

            cv2.putText(
                frame,
                f"{name}: {plate['status']}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            if plate["radius"] is not None:

                cv2.putText(
                    frame,
                    (
                        f"Radius: "
                        f"{plate['radius']:.1f}px"
                    ),
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

            writer.write(frame)

    finally:

        cap.release()
        writer.release()

    if len(rows) != len(records):

        raise RuntimeError(
            "Video and pose frame counts differ"
        )

    if not rows:

        raise RuntimeError(
            "No frames processed"
        )

    return {
        "name": name,
        "tracking_seconds": elapsed,
        "frames": rows,
        "annotated_video": str(video_output),
    }


def summarize(result):

    rows = result["frames"]

    valid = [
        row for row in rows
        if row["x"] is not None
    ]

    counts = Counter(
        row["status"]
        for row in rows
    )

    reasons = Counter(
        row.get("quality_reason")
        for row in rows
        if row["status"] == "unavailable"
        and row.get("quality_reason")
    )

    radii = np.asarray(
        [
            row["radius"]
            for row in valid
        ],
        dtype=float,
    )

    detected = [
        row for row in valid
        if row["status"] == "detected"
    ]

    anchor = (
        detected[0]["radius"]
        if detected
        else None
    )

    actual_anchor = next((row["radius_anchor"] for row in rows if row.get("radius_anchor") is not None), None)
    first_radius = anchor
    anchor = actual_anchor if actual_anchor is not None else anchor

    adjacent_jumps = []

    reacquisition_jumps = []

    previous = None

    for row in valid:

        if previous is not None:

            gap = (
                row["frame_id"]
                - previous["frame_id"]
            )

            jump = math.hypot(
                row["x"] - previous["x"],
                row["y"] - previous["y"],
            )

            if gap == 1:

                adjacent_jumps.append(jump)

            else:

                reacquisition_jumps.append({
                    "frame_id": row["frame_id"],
                    "frame_gap": gap,
                    "distance_px": jump,
                })

        previous = row

    elapsed = result["tracking_seconds"]

    return {
        "frame_count": len(rows),

        "valid_frames": len(valid),

        "coverage": (
            len(valid) / len(rows)
        ),

        "counts": dict(counts),

        "tracking_seconds": elapsed,

        "tracking_fps": (
            len(rows) / elapsed
            if elapsed > 0
            else None
        ),

        "initial_detected_radius": first_radius,
        "radius_anchor": actual_anchor,
        "initialization": next((row["initialization"] for row in rows if "initialization" in row), None),

        "minimum_radius": (
            float(np.min(radii))
            if len(radii)
            else None
        ),

        "maximum_radius": (
            float(np.max(radii))
            if len(radii)
            else None
        ),

        "median_radius": (
            float(np.median(radii))
            if len(radii)
            else None
        ),

        "radius_std": (
            float(np.std(radii))
            if len(radii)
            else None
        ),

        "radius_cv": (
            float(
                np.std(radii)
                / np.mean(radii)
            )
            if len(radii)
            and np.mean(radii) > 0
            else None
        ),

        "minimum_anchor_ratio": (
            float(np.min(radii) / anchor)
            if len(radii) and anchor
            else None
        ),

        "maximum_anchor_ratio": (
            float(np.max(radii) / anchor)
            if len(radii) and anchor
            else None
        ),

        "largest_adjacent_jump_px": (
            max(adjacent_jumps)
            if adjacent_jumps
            else None
        ),

        "reacquisition_jumps": (
            reacquisition_jumps
        ),

        "unavailable_reasons": dict(reasons),
    }


def plot_comparison(
    v1,
    v2,
    v3,
    output_dir,
):

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(15, 12),
        sharex=True,
    )

    for result, color in (
        (v1, "tab:red"),
        (v2, "tab:green"),
        (v3, "tab:blue"),
    ):

        rows = result["frames"]

        frames = [
            row["frame_id"]
            for row in rows
        ]

        name = result["name"]

        for axis, field in zip(
            axes[:3],
            ("radius", "x", "y"),
        ):

            values = np.asarray(
                [
                    row.get(field)
                    for row in rows
                ],
                dtype=float,
            )

            axis.plot(
                frames,
                values,
                color=color,
                label=name,
                alpha=0.8,
            )

        availability = [
            int(row["x"] is not None)
            for row in rows
        ]

        axes[3].step(
            frames,
            availability,
            where="post",
            color=color,
            label=name,
            alpha=0.7,
        )

    anchor = next(
        (
            row["radius_anchor"]
            for row in v2["frames"]
            if row.get("radius_anchor")
            is not None
        ),
        None,
    )

    if anchor is not None:

        axes[0].axhline(
            anchor,
            color="black",
            linestyle="--",
            label="V2 radius anchor",
        )

        axes[0].axhspan(
            anchor
            * TrackerV2.MIN_ANCHOR_RADIUS_RATIO,

            anchor
            * TrackerV2.MAX_ANCHOR_RADIUS_RATIO,

            color="green",
            alpha=0.08,
            label="V2 permitted radius range",
        )

    anchor3 = next((row["radius_anchor"] for row in v3["frames"] if row.get("radius_anchor") is not None), None)
    if anchor3 is not None:
        axes[0].axhline(anchor3, color="tab:blue", linestyle="--", label="V3 radius anchor")

    axes[0].set_ylabel("Radius (px)")
    axes[1].set_ylabel("Plate X (px)")
    axes[2].set_ylabel("Plate Y (px)")

    axes[3].set_ylabel("Availability")
    axes[3].set_yticks([0, 1])

    axes[3].set_yticklabels(
        ["Unavailable", "Available"]
    )

    axes[3].set_xlabel("Frame ID")

    for axis in axes:

        axis.legend(loc="best")
        axis.grid(alpha=0.2)

    fig.suptitle(
        "Barbell Tracking V1 vs V2 vs V3"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "tracking_comparison.png",
        dpi=150,
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video",
        required=True,
    )

    parser.add_argument(
        "--pose",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    args = parser.parse_args()

    video_path = Path(args.video)

    pose_path = Path(args.pose)

    output_dir = Path(args.output)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with pose_path.open(
        encoding="utf-8"
    ) as file:

        pose_data = json.load(file)

    print("Running tracker V1...")

    v1 = run_tracker(
        TrackerV1,
        video_path,
        pose_data,
        output_dir,
        "v1",
    )

    print("Running tracker V2...")

    v2 = run_tracker(
        TrackerV2,
        video_path,
        pose_data,
        output_dir,
        "v2",
    )

    print("Running tracker V3...")
    v3 = run_tracker(TrackerV3, video_path, pose_data, output_dir, "v3")
    summary_v1 = summarize(v1)
    summary_v2 = summarize(v2)

    comparison = {
        "video": str(video_path),

        "pose": str(pose_path),

        "v1": summary_v1,

        "v2": summary_v2,
        "v3": summarize(v3),
    }

    # Verify that every accepted V2 observation
    # respects the persistent radius anchor.

    for row in v2["frames"] + v3["frames"]:

        if row["x"] is None:
            continue

        ratio = (
            row["radius"]
            / row["radius_anchor"]
        )

        assert (
            TrackerV2.MIN_ANCHOR_RADIUS_RATIO
            - 1e-9
            <= ratio
            <= TrackerV2.MAX_ANCHOR_RADIUS_RATIO
            + 1e-9
        ), (
            f"Radius anchor violation at "
            f"frame {row['frame_id']}"
        )

    for name, data in (
        ("tracking_comparison", comparison),
        ("tracking_v1", v1),
        ("tracking_v2", v2),
        ("tracking_v3", v3),
    ):

        with (
            output_dir / f"{name}.json"
        ).open("w", encoding="utf-8") as file:

            json.dump(
                data,
                file,
                indent=2,
                allow_nan=False,
            )

    plot_comparison(
        v1,
        v2,
        v3,
        output_dir,
    )

    print(
        json.dumps(
            comparison,
            indent=2,
        )
    )

    print(
        "\nRadius anchor invariant: PASSED"
    )

    print(
        f"Results saved to: {output_dir}"
    )


if __name__ == "__main__":
    main()
