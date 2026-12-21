
import json
import math

from pathlib import Path

import cv2

from analysis.roi_extractor import ROIExtractor
from vision.quality_validator import is_valid_landmark


class PoseROI:

    CRITERION_LANDMARKS = {
        "squat_depth": (
            "hip",
            "knee",
        ),
        "foot_contact": (
            "ankle",
            "heel",
            "foot_index",
        ),
    }

    def __init__(self, pose_path):

        self.pose_path = Path(pose_path)

        self.pose_data = json.loads(
            self.pose_path.read_text(
                encoding="utf-8"
            )
        )

        self.side = self.pose_data["selected_side"]

        if self.side not in {"left", "right"}:
            raise ValueError(
                f"Invalid body side: {self.side}"
            )

        self.frames = {
            record["frame_id"]: record
            for record in self.pose_data["frames"]
        }

        self.extractor = ROIExtractor()

    def get_points(
        self,
        frame_id,
        criterion_ids,
    ):

        if frame_id not in self.frames:
            raise ValueError(
                f"Missing pose frame: {frame_id}"
            )

        record = self.frames[frame_id]

        landmarks = record.get("landmarks") or {}

        required = []

        for criterion_id in criterion_ids:

            if criterion_id not in self.CRITERION_LANDMARKS:
                raise ValueError(
                    f"Unsupported criterion: {criterion_id}"
                )

            required.extend(
                self.CRITERION_LANDMARKS[criterion_id]
            )

        required = list(dict.fromkeys(required))

        points = []
        landmark_names = []

        for name in required:

            key = f"{self.side}_{name}"

            point = landmarks.get(key)

            if not point or not is_valid_landmark(point):

                raise ValueError(
                    f"Unusable landmark {key} "
                    f"at frame {frame_id}"
                )

            x = float(point["x"])
            y = float(point["y"])

            if not math.isfinite(x) or not math.isfinite(y):

                raise ValueError(
                    f"Non-finite landmark: {key}"
                )

            points.append((x, y))
            landmark_names.append(key)

        return points, landmark_names

    def extract(
        self,
        frame_id,
        image_path,
        criterion_ids,
        timestamp_ms=None,
    ):

        image_path = Path(image_path)

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Unable to read image: {image_path}"
            )

        if frame_id not in self.frames:
            raise ValueError(
                f"Missing frame: {frame_id}"
            )

        if not criterion_ids:
            raise ValueError(
                "At least one criterion is required."
            )

        record = self.frames[frame_id]

        if timestamp_ms is not None:

            if abs(
                record["timestamp_ms"] - timestamp_ms
            ) > 1:

                raise ValueError(
                    "Pose and keyframe timestamps differ."
                )

        metadata = self.pose_data["metadata"]

        height, width = image.shape[:2]

        if (
            width != metadata["width"]
            or height != metadata["height"]
        ):

            raise ValueError(
                "Pose and keyframe dimensions differ."
            )

        points, landmark_names = self.get_points(
            frame_id,
            criterion_ids,
        )

        # Preserve a single inference request when
        # depth and foot contact share a keyframe.

        crop_policy = (
            "foot_contact"
            if "foot_contact" in criterion_ids
            else "squat_depth"
        )

        crop, crop_metadata = self.extractor.extract(
            image=image,
            points=points,
            criterion_id=crop_policy,
        )

        crop_metadata.update({
            "frame_id": frame_id,
            "timestamp_ms": record["timestamp_ms"],
            "criterion_ids": list(criterion_ids),
            "selected_side": self.side,
            "landmark_names": landmark_names,
            "source_image": image_path.name,
            "coordinate_system": "pixel",
        })

        return crop, crop_metadata
