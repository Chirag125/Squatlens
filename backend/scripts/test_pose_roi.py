
import argparse
import json

import cv2

from analysis.pose_roi import PoseROI
from config import OUTPUT_DIR


DEFAULT_JOB_ID = (
    "16d583e62e7140f78877a0c2d709c5d4"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--job-id",
        default=DEFAULT_JOB_ID,
    )

    args = parser.parse_args()

    job_dir = (
        OUTPUT_DIR / "jobs" / args.job_id
    )

    keyframe_dir = job_dir / "keyframes"

    pose_path = job_dir / "pose_data.json"

    output_dir = job_dir / "roi_test"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = json.loads(
        (keyframe_dir / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    registry = {
        item["frame_id"]: item
        for item in manifest["images"]
    }

    extractor = PoseROI(pose_path)

    cases = [
        (57, ["foot_contact"]),
        (59, ["squat_depth"]),
        (180, ["squat_depth"]),
        (180, ["foot_contact"]),
        (180, ["squat_depth", "foot_contact"]),
    ]

    results = []

    for frame_id, criterion_ids in cases:

        image_info = registry[frame_id]

        image_path = (
            keyframe_dir / image_info["image_path"]
        )

        crop, metadata = extractor.extract(
            frame_id=frame_id,
            image_path=image_path,
            criterion_ids=criterion_ids,
        )

        suffix = "_".join(criterion_ids)

        filename = (
            f"frame_{frame_id:06d}_{suffix}.jpg"
        )

        output_path = output_dir / filename

        success = cv2.imwrite(
            str(output_path),
            crop,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )

        if not success:
            raise RuntimeError(
                f"Failed to save {output_path}"
            )

        metadata["crop_image"] = filename

        results.append(metadata)

        print("\n" + "=" * 50)
        print("Frame:", frame_id)
        print("Criteria:", criterion_ids)
        print("Landmarks:", metadata["landmark_names"])
        print("Bounding box:", metadata["bbox_xyxy"])
        print("Crop shape:", crop.shape)
        print("Clipped:", metadata["clipped"])
        print("Saved:", output_path)

    manifest_path = output_dir / "roi_manifest.json"

    manifest_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n=== ROI TEST SUMMARY ===")
    print("Generated crops:", len(results))
    print("Manifest:", manifest_path)
    print("POSE ROI TEST PASSED")


if __name__ == "__main__":
    main()
