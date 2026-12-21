
import argparse
import shutil

from pathlib import Path

from config import SAMPLE_VIDEO_PATH
from services.storage import JobStorage
from services.pipeline import AnalysisPipeline


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video",
        type=Path,
        default=SAMPLE_VIDEO_PATH,
    )

    parser.add_argument(
        "--tracking",
        choices=["hybrid", "detect"],
        default="hybrid",
    )

    parser.add_argument(
        "--retrieval",
        choices=[
            "none",
            "structured",
            "semantic",
            "hybrid",
        ],
        default="hybrid",
    )

    parser.add_argument(
        "--text-only",
        action="store_true",
    )

    args = parser.parse_args()

    storage = JobStorage()
    paths = storage.create_job()

    input_path = (
        paths.root
        / f"input{args.video.suffix.lower()}"
    )

    shutil.copy2(
        args.video,
        input_path,
    )

    print("\n" + "=" * 60)
    print("SQUATLENS END-TO-END PIPELINE")
    print("=" * 60)

    print("Job ID:", paths.job_id)
    print("Input:", input_path)
    print("Tracking:", args.tracking)
    print("Retrieval:", args.retrieval)
    print("Visual enabled:", not args.text_only)

    pipeline = AnalysisPipeline(
        tracking_mode=args.tracking,
        retrieval_mode=args.retrieval,
        include_visual=not args.text_only,
    )

    result = pipeline.run(
        video_path=input_path,
        paths=paths,
    )

    print("\n=== FINAL SUMMARY ===")

    for key, value in result["summary"].items():
        print(f"{key}: {value}")

    print("\n=== PERFORMANCE ===")

    for stage, elapsed in result[
        "statistics"
    ]["stage_timings"].items():

        print(
            f"{stage:25s}: "
            f"{elapsed:.3f}s"
        )

    print(
        "\nTotal processing time:",
        result["statistics"]["total_seconds"],
        "seconds",
    )

    print("\n=== WARNINGS ===")

    for warning in result["warnings"]:
        print("WARNING:", warning)

    print("\n=== ARTIFACT VALIDATION ===")

    for name, relative_path in result[
        "artifacts"
    ].items():

        artifact = paths.root / relative_path

        assert artifact.is_file(), (
            f"Missing artifact: {artifact}"
        )

        print(f"{name}: PASSED")

    assert paths.result.is_file()

    assert result["status"] == "completed"

    assert (
        result["summary"]["repetition_count"]
        == len(result["assessments"])
    )

    assert all(
        item["validation"]["valid"]
        for item in result["assessments"]
    )

    print("\nAll assessments validated.")
    print("Result:", paths.result)
    print("\nPIPELINE TEST PASSED")


if __name__ == "__main__":
    main()
