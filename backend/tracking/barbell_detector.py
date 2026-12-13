
import cv2
import numpy as np


class BarbellDetector:

    def __init__(
        self,
        min_visibility=0.5,
        min_score=0.55,
        min_margin=0.08
    ):
        self.min_visibility = min_visibility
        self.min_score = min_score
        self.min_margin = min_margin

    # --------------------------------------------------
    # 1. Landmark validation
    # --------------------------------------------------

    def valid_landmark(self, landmark):

        if landmark is None:
            return False

        return (
            landmark.get("visibility", 0) >= self.min_visibility
            and landmark.get("presence", 1) >= self.min_visibility
            and landmark.get("in_frame", True)
            and np.isfinite(landmark.get("x", np.nan))
            and np.isfinite(landmark.get("y", np.nan))
        )

    # --------------------------------------------------
    # 2. Region of interest
    # --------------------------------------------------

    def get_roi(self, frame, landmarks, side):

        shoulder = landmarks.get(f"{side}_shoulder")
        hip = landmarks.get(f"{side}_hip")

        if not self.valid_landmark(shoulder):
            return None

        if not self.valid_landmark(hip):
            return None

        sx = float(shoulder["x"])
        sy = float(shoulder["y"])

        hx = float(hip["x"])
        hy = float(hip["y"])

        torso_length = float(
            np.hypot(sx - hx, sy - hy)
        )

        if torso_length < 10:
            return None

        height, width = frame.shape[:2]

        # Search around the shoulder.
        # Scale the search region using torso length
        # rather than hardcoding pixel dimensions.

        roi_radius = torso_length * 0.9

        x1 = max(0, int(sx - roi_radius))
        y1 = max(0, int(sy - roi_radius))

        x2 = min(width, int(sx + roi_radius))
        y2 = min(height, int(sy + roi_radius))

        if x2 <= x1 or y2 <= y1:
            return None

        return {
            "roi": [x1, y1, x2, y2],
            "torso_length": torso_length
        }

    # --------------------------------------------------
    # 3. Generate Hough Circle candidates
    # --------------------------------------------------

    def generate_candidates(
        self,
        frame,
        roi,
        torso_length
    ):

        x1, y1, x2, y2 = roi

        cropped = frame[y1:y2, x1:x2]

        if cropped.size == 0:
            return []

        gray = cv2.cvtColor(
            cropped,
            cv2.COLOR_BGR2GRAY
        )

        blurred = cv2.GaussianBlur(
            gray,
            (9, 9),
            2
        )

        min_radius = max(
            5,
            int(torso_length * 0.20)
        )

        max_radius = min(
            int(torso_length * 0.75),
            min(gray.shape) // 2
        )

        if max_radius <= min_radius:
            return []

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(10, torso_length * 0.25),
            param1=100,
            param2=30,
            minRadius=min_radius,
            maxRadius=max_radius
        )

        # Always initialize candidates.
        candidates = []

        # No circles is a valid detection outcome.
        if circles is None:
            return candidates

        for circle in circles[0]:

            cx, cy, radius = circle

            # Convert ROI-local coordinates into
            # original video frame coordinates.

            candidates.append({
                "x": float(cx + x1),
                "y": float(cy + y1),
                "radius": float(radius)
            })

        return candidates

    # --------------------------------------------------
    # 4. Score individual candidates
    # --------------------------------------------------

    def score_candidate(
        self,
        frame,
        candidate,
        shoulder,
        torso_length
    ):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        cx = candidate["x"]
        cy = candidate["y"]
        radius = candidate["radius"]

        if radius <= 0 or torso_length <= 0:
            return None

        height, width = gray.shape

        x1 = max(0, int(cx - radius * 1.2))
        x2 = min(width, int(cx + radius * 1.2))

        y1 = max(0, int(cy - radius * 1.2))
        y2 = min(height, int(cy + radius * 1.2))

        patch = gray[y1:y2, x1:x2]

        if patch.size == 0:
            return None

        yy, xx = np.ogrid[y1:y2, x1:x2]

        distance = np.sqrt(
            (xx - cx) ** 2 +
            (yy - cy) ** 2
        )

        inner_mask = distance <= radius * 0.85

        outer_mask = (
            (distance >= radius * 1.02)
            & (distance <= radius * 1.18)
        )

        inside = patch[inner_mask]
        outside = patch[outer_mask]

        if inside.size < 20 or outside.size < 20:
            return None

        # Reject heavily cropped candidates.

        expected_area = np.pi * (radius * 0.85) ** 2

        coverage = inside.size / expected_area

        if coverage < 0.85:
            return None

        # Feature 1: Dark interior

        dark_ratio = np.mean(inside < 80)

        # Feature 2: Interior uniformity

        uniformity = 1.0 - np.clip(
            np.std(inside) / 80.0,
            0.0,
            1.0
        )

        # Feature 3: Contrast with surroundings

        contrast = np.clip(
            (np.mean(outside) - np.mean(inside))
            / 100.0,
            0.0,
            1.0
        )

        # Feature 4: Shoulder proximity

        shoulder_distance = np.hypot(
            cx - shoulder["x"],
            cy - shoulder["y"]
        )

        proximity = np.exp(
            -shoulder_distance / torso_length
        )

        # Weighted candidate score

        score = (
            0.40 * dark_ratio
            + 0.20 * uniformity
            + 0.25 * contrast
            + 0.15 * proximity
        )

        return {
            **candidate,
            "score": float(score),
            "features": {
                "dark_ratio": float(dark_ratio),
                "uniformity": float(uniformity),
                "contrast": float(contrast),
                "proximity": float(proximity)
            }
        }

    # --------------------------------------------------
    # 5. Rank all candidates
    # --------------------------------------------------

    def rank_candidates(
        self,
        frame,
        candidates,
        landmarks,
        side,
        torso_length
    ):

        shoulder = landmarks.get(f"{side}_shoulder")

        if not self.valid_landmark(shoulder):
            return []

        ranked = []

        for candidate in candidates:

            result = self.score_candidate(
                frame,
                candidate,
                shoulder,
                torso_length
            )

            if result is not None:
                ranked.append(result)

        ranked.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return ranked

    # --------------------------------------------------
    # 6. Select the most reliable candidate
    # --------------------------------------------------

    def select_candidate(self, ranked):

        if not ranked:
            return None

        best = ranked[0]

        # Reject weak detections.

        if best["score"] < self.min_score:
            return None

        # Reject ambiguous detections.

        if len(ranked) > 1:

            second = ranked[1]

            margin = (
                best["score"] - second["score"]
            )

            if margin < self.min_margin:
                return None

        return best

    # --------------------------------------------------
    # 7. Main detection pipeline
    # --------------------------------------------------

    def detect(self, frame, landmarks, side):

        if frame is None or frame.size == 0:
            return None

        if not landmarks:
            return None

        # Step 1: Obtain pose-guided ROI.

        roi_result = self.get_roi(
            frame,
            landmarks,
            side
        )

        if roi_result is None:
            return None

        roi = roi_result["roi"]

        torso_length = roi_result["torso_length"]

        # Step 2: Generate circle candidates.
        # This always returns a list, even when empty.

        candidates = self.generate_candidates(
            frame,
            roi,
            torso_length
        )

        # Step 3: Rank candidates.
        # ranked is ALWAYS initialized.

        ranked = self.rank_candidates(
            frame,
            candidates,
            landmarks,
            side,
            torso_length
        )

        # Step 4: Select the best candidate.
        # Returns None if no reliable candidate exists.

        best_candidate = self.select_candidate(
            ranked
        )

        # Step 5: Return consistent output structure.

        return {
            "roi": roi,
            "candidates": ranked,
            "best_candidate": best_candidate,
            "status": (
                "detected"
                if best_candidate is not None
                else "uncertain"
            )
        }
