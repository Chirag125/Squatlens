
import time
import argparse

from pathlib import Path

from config import SAMPLE_VIDEO_PATH

from services.storage import JobStorage

from services.pose_service import (
    process_pose,
)

from services.rep_service import (
    process_repetitions,
)

from services.tracking_service import (
    process_tracking,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video",
        type=Path,
        default=SAMPLE_VIDEO_PATH,
    )

    args = parser.parse_args()

    storage = JobStorage()
    paths = storage.create_job()

    total_start = time.perf_counter()

    print("\n=== JOB STORAGE ===")

    print("Job ID:", paths.job_id)
    print("Input video:", args.video)
    print("Job directory:", paths.root)

    # =====================================
    # Stage 1: Pose estimation
    # =====================================

    print("\n=== POSE SERVICE ===")

    start = time.perf_counter()

    pose = process_pose(
        video_path=args.video,
        output_dir=paths.root,
        render_video=False,
    )

    print("Frames:", len(pose["frames"]))
    print("Selected side:", pose["selected_side"])

    print(
        "Elapsed:",
        round(time.perf_counter() - start, 3),
    )

    assert paths.pose_data.is_file()

    # =====================================
    # Stage 2: Repetition segmentation
    # =====================================

    print("\n=== REPETITION SERVICE ===")

    start = time.perf_counter()

    rep_data = process_repetitions(
        pose_data=pose,
        output_dir=paths.root,
    )

    print(
        "Repetitions:",
        rep_data["rep_count"],
    )

    print(
        "Elapsed:",
        round(time.perf_counter() - start, 3),
    )

    assert paths.rep_analysis.is_file()

    for rep in rep_data["repetitions"]:

        print(
            f"Rep {rep['rep_id']}: "
            f"Start={rep['start_time']:.3f}s, "
            f"Bottom={rep['bottom_time']:.3f}s, "
            f"End={rep['end_time']:.3f}s"
        )

    # =====================================
    # Stage 3: Barbell tracking
    # =====================================

    print("\n=== TRACKING SERVICE ===")

    start = time.perf_counter()

    tracking = process_tracking(
        video_path=args.video,
        rep_data=rep_data,
        output_dir=paths.root,
        mode="hybrid",
        include_pose_overlay=True,
    )

    print(
        "Tracking frames:",
        len(tracking["frames"]),
    )

    print(
        "Tracking counts:",
        tracking["counts"],
    )

    print(
        "Elapsed:",
        round(time.perf_counter() - start, 3),
    )

    # =====================================
    # Validation
    # =====================================

    print("\n=== VALIDATION ===")

    assert paths.barbell_tracking.is_file()
    assert paths.barbell_video.is_file()

    assert (
        len(pose["frames"])
        == len(rep_data["frames"])
        == len(tracking["frames"])
    )

    assert (
        rep_data["rep_count"]
        == len(tracking["repetitions"])
    )

    for raw, smoothed, tracked in zip(
        pose["frames"],
        rep_data["frames"],
        tracking["frames"],
    ):

        assert (
            raw["frame_id"]
            == smoothed["frame_id"]
            == tracked["frame_id"]
        )

        assert (
            raw["timestamp_ms"]
            == smoothed["timestamp_ms"]
            == tracked["timestamp_ms"]
        )

        assert "smoothed_metrics" in smoothed

    print("Frame alignment: PASSED")
    print("Job storage: PASSED")
    print("Pose service: PASSED")
    print("Repetition service: PASSED")
    print("Tracking service: PASSED")

    print(
        "\nTotal elapsed:",
        round(
            time.perf_counter() - total_start,
            3,
        ),
        "seconds",
    )

    print(
        "\nArtifacts saved to:",
        paths.root,
    )


if __name__ == "__main__":

    main()
