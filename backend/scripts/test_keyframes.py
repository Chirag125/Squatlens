import time
from pathlib import Path

from analysis.keyframe_extractor import KeyframeExtractor


PROJECT_ROOT = Path(__file__).resolve().parents[2]

VIDEO_PATH = (
    PROJECT_ROOT / "data" / "squat.mp4"
)

EVIDENCE_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "evidence_enriched.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "keyframes"
)


def main():

    extractor = KeyframeExtractor(
        video_path=VIDEO_PATH,
        evidence_path=EVIDENCE_PATH,
        output_dir=OUTPUT_DIR,
        jpeg_quality=95,
    )

    start = time.perf_counter()

    manifest = extractor.extract()

    elapsed = time.perf_counter() - start

    print("\n--- Video Metadata ---")

    print(
        "Resolution:",
        manifest["video"]["width"],
        "x",
        manifest["video"]["height"],
    )

    print(
        "FPS:",
        manifest["video"]["fps"],
    )

    print(
        "Reported frame count:",
        manifest["video"]["reported_frame_count"],
    )

    for warning in manifest["video"]["warnings"]:

        print("WARNING:", warning)

    print("\n--- Extraction Summary ---")

    print(
        "Requested references:",
        manifest["requested_references"],
    )

    print(
        "Unique requested frames:",
        manifest["unique_requested_frames"],
    )

    print(
        "Extracted frames:",
        manifest["extracted_frames"],
    )

    print(
        "Missing frames:",
        manifest["missing_frames"],
    )

    print(
        "Total image size:",
        round(
            manifest["total_image_bytes"] / 1024,
            2,
        ),
        "KB",
    )

    print(
        "Extraction time:",
        round(elapsed, 3),
        "seconds",
    )

    for rep_id, repetition in (
        manifest["repetitions"].items()
    ):

        print("\n" + "=" * 60)

        print(f"REPETITION {rep_id}")

        print("=" * 60)

        for phase, image in (
            repetition["phases"].items()
        ):

            print(
                f"{phase:25s}",
                f"Frame: {image['frame_id']:4d}",
                f"Time: {image['timestamp_ms'] / 1000:.3f}s",
                f"Available: {image['available']}",
            )

        print("\n--- Criterion Image Retrieval ---")

        for criterion, images in (
            repetition["criterion_images"].items()
        ):

            print(
                f"{criterion:25s}",
                f"{len(images)} image references",
            )

    print("\n--- Validation ---")

    assert (
        manifest["extracted_frames"]
        == manifest["unique_requested_frames"]
    ), "Some requested frames were not extracted"

    assert not manifest["missing_frames"]

    for image in manifest["images"]:

        image_path = (
            OUTPUT_DIR / image["image_path"]
        )

        assert image_path.is_file(), (
            f"Missing image: {image_path}"
        )

        assert image_path.stat().st_size > 0

    print("All requested images are available.")

    print(
        "Manifest:",
        OUTPUT_DIR / "manifest.json",
    )

    print("\nKeyframe extraction completed successfully.")


if __name__ == "__main__":

    main()