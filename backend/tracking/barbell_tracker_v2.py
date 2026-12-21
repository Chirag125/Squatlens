
import math
from collections import deque

import cv2
import numpy as np


class BarbellTracker:
    """
    Hybrid Hough Circle + CSRT plate tracking.

    Maintains a persistent radius reference to reduce
    gradual scale drift and inconsistent reacquisition.

    Thresholds are engineering parameters, not
    biomechanical standards.
    """

    MIN_ANCHOR_RADIUS_RATIO = 0.75
    MAX_ANCHOR_RADIUS_RATIO = 1.25

    MIN_LOCAL_RADIUS_RATIO = 0.80
    MAX_LOCAL_RADIUS_RATIO = 1.20

    MAX_STEP_RADIUS_RATIO = 0.60

    MAX_REFRESH_RADIUS_RATIO = 0.50

    MAX_REACQUISITION_RADIUS_RATIO = 2.0

    RADIUS_HISTORY_SIZE = 10

    MAX_UNCONFIRMED_INTERVALS = 2

    def __init__(
        self,
        detector,
        interval=10,
        detection_only=False,
    ):

        self.detector = detector
        self.interval = max(1, interval)
        self.detection_only = detection_only

        self.tracker = None

        self.last = None
        self.last_frame = None

        self.last_detection = None
        self.confirmed_detection = None

        self.radius_anchor = None

        self.radius_history = deque(
            maxlen=self.RADIUS_HISTORY_SIZE
        )

        self.last_refresh_attempt = None

        self.lost_frames = 0

    # --------------------------------------------------
    # 1. Output helpers
    # --------------------------------------------------

    @staticmethod
    def unavailable(reason):

        return {
            "x": None,
            "y": None,
            "radius": None,
            "status": "unavailable",
            "method": None,
            "score": None,
            "quality_reason": reason,
        }

    @staticmethod
    def extract_position(candidate):

        return {
            key: float(candidate[key])
            for key in ("x", "y", "radius")
        }

    # --------------------------------------------------
    # 2. CSRT initialization
    # --------------------------------------------------

    def _initialize(self, frame, position):

        factory = getattr(
            cv2,
            "TrackerCSRT_create",
            None,
        )

        if factory is None:

            factory = getattr(
                getattr(cv2, "legacy", None),
                "TrackerCSRT_create",
                None,
            )

        if factory is None:

            raise RuntimeError(
                "CSRT requires "
                "opencv-contrib-python"
            )

        height, width = frame.shape[:2]

        x = position["x"]
        y = position["y"]
        r = position["radius"]

        x1 = max(0, round(x - r))
        y1 = max(0, round(y - r))

        x2 = min(width, round(x + r))
        y2 = min(height, round(y + r))

        if x2 - x1 < 2 or y2 - y1 < 2:
            return None

        tracker = factory()

        try:

            success = tracker.init(
                frame,
                (
                    x1,
                    y1,
                    x2 - x1,
                    y2 - y1,
                ),
            )

        except cv2.error:

            return None

        return (
            tracker
            if success is not False
            else None
        )

    # --------------------------------------------------
    # 3. Basic geometry validation
    # --------------------------------------------------

    @staticmethod
    def validate_geometry(position, frame):

        if position is None:
            return False, "missing_position"

        try:

            x, y, radius = (
                float(position[key])
                for key in ("x", "y", "radius")
            )

        except (KeyError, TypeError, ValueError):

            return False, "invalid_position"

        if not all(
            map(math.isfinite, (x, y, radius))
        ):

            return False, "non_finite_position"

        if radius <= 0:

            return False, "invalid_radius"

        height, width = frame.shape[:2]

        if not (
            radius <= x <= width - radius
            and radius <= y <= height - radius
        ):

            return False, "plate_outside_frame"

        return True, None

    # --------------------------------------------------
    # 4. Persistent radius validation
    # --------------------------------------------------

    def validate_anchor(self, position):

        if self.radius_anchor is None:

            return True, None

        ratio = (
            position["radius"]
            / self.radius_anchor
        )

        if not (
            self.MIN_ANCHOR_RADIUS_RATIO
            <= ratio
            <= self.MAX_ANCHOR_RADIUS_RATIO
        ):

            return False, "radius_anchor_mismatch"

        return True, None

    def validate_local_radius(
        self,
        position,
        reference,
    ):

        if reference is None:

            return True, None

        ratio = (
            position["radius"]
            / reference["radius"]
        )

        if not (
            self.MIN_LOCAL_RADIUS_RATIO
            <= ratio
            <= self.MAX_LOCAL_RADIUS_RATIO
        ):

            return False, "local_radius_change"

        return True, None

    # --------------------------------------------------
    # 5. Position validation
    # --------------------------------------------------

    @staticmethod
    def distance(first, second):

        return math.hypot(
            first["x"] - second["x"],
            first["y"] - second["y"],
        )

    def validate_motion(
        self,
        position,
        reference,
        frame_gap=1,
        reacquisition=False,
    ):

        if reference is None:

            return True, None

        scale = (
            self.radius_anchor
            or reference["radius"]
        )

        frame_gap = max(1, frame_gap)

        allowed_ratio = (
            self.MAX_STEP_RADIUS_RATIO
            * frame_gap
        )

        if reacquisition:

            allowed_ratio = min(
                allowed_ratio,
                self.MAX_REACQUISITION_RADIUS_RATIO,
            )

        maximum_distance = (
            allowed_ratio * scale
        )

        if (
            self.distance(position, reference)
            > maximum_distance
        ):

            return False, "implausible_displacement"

        return True, None

    # --------------------------------------------------
    # 6. Validate CSRT prediction
    # --------------------------------------------------

    def validate_prediction(
        self,
        position,
        frame,
        frame_id,
    ):

        valid, reason = self.validate_geometry(
            position,
            frame,
        )

        if not valid:
            return valid, reason

        valid, reason = self.validate_anchor(
            position
        )

        if not valid:
            return valid, reason

        valid, reason = self.validate_local_radius(
            position,
            self.last,
        )

        if not valid:
            return valid, reason

        frame_gap = (
            frame_id - self.last_frame
            if self.last_frame is not None
            else 1
        )

        return self.validate_motion(
            position,
            self.last,
            frame_gap=frame_gap,
        )

    def predict(self, frame, frame_id):

        if self.tracker is None:

            return None, "tracker_not_initialized"

        try:

            success, bbox = self.tracker.update(
                frame
            )

        except cv2.error:

            return None, "tracker_update_error"

        if not success:

            return None, "tracker_update_failed"

        x, y, width, height = bbox

        if min(width, height) <= 0:

            return None, "invalid_tracker_bbox"

        aspect_ratio = (
            min(width, height)
            / max(width, height)
        )

        if aspect_ratio < 0.75:

            return None, "tracker_bbox_distortion"

        position = {
            "x": float(x + width / 2),
            "y": float(y + height / 2),
            "radius": float(
                (width + height) / 4
            ),
        }

        valid, reason = self.validate_prediction(
            position,
            frame,
            frame_id,
        )

        if not valid:

            return None, reason

        return position, None

    # --------------------------------------------------
    # 7. Validate Hough detection
    # --------------------------------------------------

    def validate_detection(
        self,
        candidate,
        frame,
        frame_id,
        predicted=None,
    ):

        valid, reason = self.validate_geometry(
            candidate,
            frame,
        )

        if not valid:
            return valid, reason

        valid, reason = self.validate_anchor(
            candidate
        )

        if not valid:
            return valid, reason

        # During normal tracking, require agreement
        # between the detector and CSRT prediction.

        if predicted is not None:

            scale = (
                self.radius_anchor
                or predicted["radius"]
            )

            disagreement = self.distance(
                candidate,
                predicted,
            )

            if (
                disagreement
                > self.MAX_REFRESH_RADIUS_RATIO
                * scale
            ):

                return (
                    False,
                    "detector_tracker_disagreement",
                )

        # The last accepted position survives
        # temporary tracking loss.

        frame_gap = (
            frame_id - self.last_frame
            if self.last_frame is not None
            else 1
        )

        return self.validate_motion(
            candidate,
            self.last,
            frame_gap=frame_gap,
            reacquisition=True,
        )

    # --------------------------------------------------
    # 8. Accept confirmed detection
    # --------------------------------------------------

    def accept_detection(
        self,
        candidate,
        frame,
        frame_id,
    ):

        position = self.extract_position(
            candidate
        )

        radius = position["radius"]

        # Freeze the initial anchor for the recording.
        # Never update it using CSRT predictions.

        if self.radius_anchor is None:

            self.radius_anchor = radius

        self.radius_history.append(radius)

        self.confirmed_detection = (
            position.copy()
        )

        self.last_detection = frame_id

        self.last = position.copy()
        self.last_frame = frame_id

        self.lost_frames = 0

        self.tracker = (
            None
            if self.detection_only
            else self._initialize(
                frame,
                position,
            )
        )

        return {
            **position,

            "status": "detected",

            "method": "hough_circle",

            "score": float(
                candidate["score"]
            ),

            "quality_reason": (
                "confirmed_detection"
            ),

            "radius_anchor": float(
                self.radius_anchor
            ),

            "confirmed_radius_median": float(
                np.median(
                    self.radius_history
                )
            ),

            "frames_since_detection": 0,
        }

    # --------------------------------------------------
    # 9. Accept tracked observation
    # --------------------------------------------------

    def accept_prediction(
        self,
        position,
        frame_id,
        reason="validated_prediction",
    ):

        self.last = position.copy()
        self.last_frame = frame_id

        self.lost_frames = 0

        return {
            **position,

            "status": "tracked",

            "method": "csrt",

            "score": None,

            "quality_reason": reason,

            "radius_anchor": float(
                self.radius_anchor
            ),

            "confirmed_radius_median": float(
                np.median(
                    self.radius_history
                )
            ),

            "frames_since_detection": (
                frame_id - self.last_detection
            ),
        }

    # --------------------------------------------------
    # 10. Tracking loss
    # --------------------------------------------------

    def mark_unavailable(self, reason):

        self.tracker = None

        self.lost_frames += 1

        # Do NOT clear:
        # - radius_anchor
        # - last accepted position
        # - last confirmed detection

        result = self.unavailable(reason)

        result["radius_anchor"] = (
            self.radius_anchor
        )

        result["lost_frames"] = (
            self.lost_frames
        )

        return result

    # --------------------------------------------------
    # 11. Main tracking pipeline
    # --------------------------------------------------

    def update(
        self,
        frame,
        landmarks,
        side,
        frame_id,
    ):

        predicted = None

        prediction_reason = (
            "detection_only"
        )

        if not self.detection_only:

            predicted, prediction_reason = (
                self.predict(
                    frame,
                    frame_id,
                )
            )

        refresh_due = (
            self.last_refresh_attempt is None
            or frame_id
            - self.last_refresh_attempt
            >= self.interval
        )

        refresh = (
            self.detection_only
            or predicted is None
            or self.last_detection is None
            or refresh_due
        )

        if refresh:

            self.last_refresh_attempt = (
                frame_id
            )

            result = (
                self.detector.detect(
                    frame,
                    landmarks,
                    side,
                )
                if landmarks
                else None
            )

            candidate = (
                result.get("best_candidate")
                if result
                else None
            )

            if candidate is not None:

                valid, reason = (
                    self.validate_detection(
                        candidate,
                        frame,
                        frame_id,
                        predicted,
                    )
                )

                if valid:

                    return self.accept_detection(
                        candidate,
                        frame,
                        frame_id,
                    )

                # Conflicting detection:
                # neither observation is trusted.

                return self.mark_unavailable(
                    reason
                )

            # A missed detection does not necessarily
            # invalidate an otherwise valid tracker.
            # Allow a bounded confirmation gap.

            if (
                predicted is not None
                and self.last_detection is not None
                and not self.detection_only
            ):

                age = (
                    frame_id
                    - self.last_detection
                )

                maximum_age = (
                    self.interval
                    * self.MAX_UNCONFIRMED_INTERVALS
                )

                if age < maximum_age:

                    return self.accept_prediction(
                        predicted,
                        frame_id,
                        reason=(
                            "refresh_missed_"
                            "prediction_retained"
                        ),
                    )

            return self.mark_unavailable(
                prediction_reason
                or "detection_confirmation_expired"
            )

        if predicted is None:

            return self.mark_unavailable(
                prediction_reason
                or "prediction_unavailable"
            )

        age = (
            frame_id - self.last_detection
        )

        if age >= (
            self.interval
            * self.MAX_UNCONFIRMED_INTERVALS
        ):

            return self.mark_unavailable(
                "detection_confirmation_expired"
            )

        return self.accept_prediction(
            predicted,
            frame_id,
        )
