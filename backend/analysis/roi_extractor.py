
import math

import cv2
import numpy as np


class ROIExtractor:

    SUPPORTED_CRITERIA = {
        "squat_depth",
        "foot_contact",
    }

    @staticmethod
    def _validate_points(points):

        points = np.asarray(
            points,
            dtype=np.float64,
        )

        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 2
        ):
            raise ValueError(
                "Expected at least two (x, y) points."
            )

        if not np.isfinite(points).all():
            raise ValueError(
                "Landmark coordinates must be finite."
            )

        return points

    def extract(
        self,
        image,
        points,
        criterion_id,
    ):

        if criterion_id not in self.SUPPORTED_CRITERIA:
            raise ValueError(
                f"Unsupported criterion: {criterion_id}"
            )

        if image is None or image.size == 0:
            raise ValueError("Invalid source image.")

        points = self._validate_points(points)

        height, width = image.shape[:2]

        if (
            (points[:, 0] < 0).any()
            or (points[:, 0] >= width).any()
            or (points[:, 1] < 0).any()
            or (points[:, 1] >= height).any()
        ):
            raise ValueError(
                "Landmarks fall outside the image."
            )

        min_x, min_y = points.min(axis=0)
        max_x, max_y = points.max(axis=0)

        span_x = max_x - min_x
        span_y = max_y - min_y

        scale = max(
            span_x,
            span_y,
            0.04 * min(width, height),
        )

        if criterion_id == "squat_depth":

            pad_x = 0.45 * scale
            pad_top = 0.50 * scale
            pad_bottom = 0.35 * scale

        else:

            pad_x = 0.40 * scale
            pad_top = 0.30 * scale
            pad_bottom = 0.65 * scale

        requested_bbox = [
            math.floor(min_x - pad_x),
            math.floor(min_y - pad_top),
            math.ceil(max_x + pad_x),
            math.ceil(max_y + pad_bottom),
        ]

        x1 = max(0, requested_bbox[0])
        y1 = max(0, requested_bbox[1])
        x2 = min(width, requested_bbox[2])
        y2 = min(height, requested_bbox[3])

        if x2 <= x1 or y2 <= y1:
            raise ValueError("Empty crop.")

        crop = image[y1:y2, x1:x2].copy()

        crop_height, crop_width = crop.shape[:2]

        if min(crop_height, crop_width) < 24:
            raise ValueError(
                "ROI resolution is too small."
            )

        metadata = {
            "criterion_id": criterion_id,
            "bbox_xyxy": [x1, y1, x2, y2],
            "requested_bbox_xyxy": requested_bbox,
            "clipped": (
                requested_bbox != [x1, y1, x2, y2]
            ),
            "source_width": width,
            "source_height": height,
            "crop_width": crop_width,
            "crop_height": crop_height,
            "source_points": points.tolist(),
            "crop_points": (
                points - np.array([x1, y1])
            ).tolist(),
        }

        return crop, metadata

    @staticmethod
    def encode_jpeg(image, quality=95):

        success, buffer = cv2.imencode(
            ".jpg",
            image,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                quality,
            ],
        )

        if not success:
            raise RuntimeError(
                "Failed to encode ROI image."
            )

        return buffer.tobytes()
