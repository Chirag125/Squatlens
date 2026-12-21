"""Engineering reliability checks for barbell tracking.

These thresholds are engineering heuristics, not squat
technique standards or calibrated accuracy estimates.
"""

import math

from statistics import median, pstdev
from collections import Counter

from analysis.quality_checks import finite, plate_usable


class TrackingQualityEvaluator:

    MIN_COVERAGE = 0.50
    PREFERRED_COVERAGE = 0.90

    MAX_RADIUS_CV = 0.20
    MAX_NORMALIZED_JUMP = 0.50
    MAX_MISSING_SECONDS = 0.50

    @staticmethod
    def longest_missing_run(rows):

        longest = 0
        current = 0

        for row in rows:

            if plate_usable(row):
                current = 0
            else:
                current += 1
                longest = max(longest, current)

        return longest

    @staticmethod
    def calculate_jumps(rows, radius):

        if not finite(radius) or radius <= 0:
            return []

        jumps = []

        for previous, current in zip(rows, rows[1:]):

            if (
                current["frame_id"]
                != previous["frame_id"] + 1
            ):
                continue

            if not (
                plate_usable(previous)
                and plate_usable(current)
            ):
                continue

            distance = math.hypot(
                current["x"] - previous["x"],
                current["y"] - previous["y"],
            )

            jumps.append(distance / radius)

        return jumps

    def evaluate(
        self,
        rows,
        fps,
        initialization=None,
        identity_verified=False,
    ):

        if not finite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS")

        rows = sorted(
            rows,
            key=lambda row: row["frame_id"],
        )

        frame_ids = [
            row["frame_id"]
            for row in rows
        ]

        if len(set(frame_ids)) != len(frame_ids):
            raise ValueError("Duplicate tracking frame IDs")

        if any(
            b != a + 1
            for a, b in zip(frame_ids, frame_ids[1:])
        ):
            raise ValueError(
                "Tracking records must contain every frame"
            )

        valid = [
            row for row in rows
            if plate_usable(row)
        ]

        coverage = (
            len(valid) / len(rows)
            if rows else 0.0
        )

        counts = Counter(
            row["status"] for row in valid
        )

        radii = [
            row["radius"] for row in valid
        ]

        median_radius = (
            median(radii)
            if radii else None
        )

        mean_radius = (
            sum(radii) / len(radii)
            if radii else None
        )

        radius_cv = (
            pstdev(radii) / mean_radius
            if radii and mean_radius > 0
            else None
        )

        jumps = self.calculate_jumps(
            rows,
            median_radius,
        )

        maximum_jump = (
            max(jumps)
            if jumps else None
        )

        large_jump_count = sum(
            jump > self.MAX_NORMALIZED_JUMP
            for jump in jumps
        )

        longest_gap = self.longest_missing_run(rows)

        gap_seconds = longest_gap / fps

        limitations = []
        failed_checks = []

        if coverage < self.MIN_COVERAGE:

            failed_checks.append(
                "low_tracking_coverage"
            )

            limitations.append(
                "Less than half of the frames "
                "contain valid tracking observations."
            )

        elif coverage < self.PREFERRED_COVERAGE:

            limitations.append(
                "Tracking coverage is incomplete."
            )

        if (
            radius_cv is not None
            and radius_cv > self.MAX_RADIUS_CV
        ):

            failed_checks.append(
                "inconsistent_radius"
            )

            limitations.append(
                "Tracked radius varies substantially."
            )

        if large_jump_count:

            failed_checks.append(
                "large_position_jump"
            )

            limitations.append(
                "Large adjacent-frame position "
                "changes were detected."
            )

        if gap_seconds > self.MAX_MISSING_SECONDS:

            failed_checks.append(
                "long_tracking_gap"
            )

            limitations.append(
                "Tracking contains an extended "
                "missing interval."
            )

        if not initialization:

            limitations.append(
                "Multi-frame initialization "
                "confirmation is unavailable."
            )

        if not identity_verified:

            limitations.append(
                "Tracked object identity has not "
                "been independently verified."
            )

        if not jumps:

            limitations.append(
                "Insufficient consecutive observations "
                "to evaluate tracking continuity."
            )

        if not valid:

            reliability = "unavailable"

        elif failed_checks:

            reliability = "unreliable"

        elif (
            not identity_verified
            or not initialization
            or coverage < self.PREFERRED_COVERAGE
            or not jumps
        ):

            reliability = "limited"

        else:

            reliability = "usable"

        return {
            "reliability": reliability,

            "identity_verified": bool(
                identity_verified
            ),

            "initialization_confirmed": bool(
                initialization
            ),

            "initialization": initialization,

            "total_frames": len(rows),

            "valid_frames": len(valid),

            "coverage": coverage,

            "detected_frames": counts.get(
                "detected", 0
            ),

            "tracked_frames": counts.get(
                "tracked", 0
            ),

            "unavailable_frames": (
                len(rows) - len(valid)
            ),

            "median_radius_px": median_radius,

            "radius_cv": radius_cv,

            "max_normalized_jump": maximum_jump,

            "large_jump_count": large_jump_count,

            "longest_missing_run_frames": longest_gap,

            "longest_missing_run_seconds": gap_seconds,

            "failed_checks": failed_checks,

            "limitations": limitations,

            "policy": {
                "minimum_coverage":
                    self.MIN_COVERAGE,

                "preferred_coverage":
                    self.PREFERRED_COVERAGE,

                "maximum_radius_cv":
                    self.MAX_RADIUS_CV,

                "maximum_normalized_jump":
                    self.MAX_NORMALIZED_JUMP,

                "maximum_missing_seconds":
                    self.MAX_MISSING_SECONDS,

                "purpose":
                    "Engineering quality checks only",
            },
        }

    @staticmethod
    def measurement_quality(metrics, quality):

        fields = (
            "horizontal_range_px",
            "descent_vertical_px",
            "descent_horizontal_px",
            "midfoot_rmse_px",
            "max_abs_midfoot_offset_px",
        )

        result = {}

        for field in fields:

            value = metrics.get(field)

            if not finite(value):

                result[field] = "unavailable"

            else:

                result[field] = quality[
                    "reliability"
                ]

        return result