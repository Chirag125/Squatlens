import math

from statistics import median, pstdev
from copy import deepcopy


def valid(v):
    return (
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(v)
    )


def analyze_temporal(pose, evidence):

    result = deepcopy(evidence)

    side = pose["selected_side"]

    if side != evidence["pose"]["selected_side"]:
        raise ValueError("Pose and evidence sides differ")

    frames = {
        f["frame_id"]: f
        for f in pose["frames"]
    }

    if len(frames) != len(pose["frames"]):
        raise ValueError("Duplicate frame IDs")

    if len(frames) != evidence["video"]["processed_frame_count"]:
        raise ValueError("Frame count mismatch")

    policy = evidence["quality_policy"]

    # -----------------------------------------
    # Landmark extraction and quality checks
    # -----------------------------------------

    def point(i, name):

        p = (
            frames.get(i, {})
            .get("landmarks", {})
            .get(f"{side}_{name}", {})
        )

        if (
            p.get("in_frame") is True
            and all(
                valid(p.get(k))
                for k in ("x", "y", "visibility", "presence")
            )
            and p["visibility"] >= policy["landmark_visibility_min"]
            and p["presence"] >= policy["landmark_presence_min"]
        ):
            return p["x"], p["y"]

        return None

    def pair(i, a, b):

        x = point(i, a)
        y = point(i, b)

        return (
            (x, y)
            if x is not None and y is not None
            else None
        )

    # -----------------------------------------
    # Torso angle calculation
    # -----------------------------------------

    def angle(i):

        p = pair(i, "hip", "shoulder")

        if p is None:
            return None

        a, b = p

        dx = b[0] - a[0]
        dy = b[1] - a[1]

        return (
            math.degrees(
                math.atan2(abs(dy), abs(dx))
            )
            if dx or dy
            else None
        )

    # -----------------------------------------
    # Relative heel elevation
    # -----------------------------------------

    def heel(i):

        p = pair(i, "heel", "foot_index")

        return p[1][1] - p[0][1] if p else None

    # -----------------------------------------
    # Foot inclination
    # -----------------------------------------

    def foot_angle(i):

        p = pair(i, "heel", "foot_index")

        if not p:
            return None

        a, b = p

        return (
            math.degrees(
                math.atan2(
                    b[1] - a[1],
                    abs(b[0] - a[0])
                )
            )
            if a != b
            else None
        )

    # -----------------------------------------
    # Time series and statistical utilities
    # -----------------------------------------

    def series(ids, fn):

        return [
            (i, v)
            for i in ids
            if (v := fn(i)) is not None
        ]

    def stats(s, n):

        vals = [v for _, v in s]

        return {
            "coverage": len(vals) / n,
            "minimum": min(vals) if vals else None,
            "maximum": max(vals) if vals else None,
            "std": pstdev(vals) if vals else None,
        }

    # -----------------------------------------
    # Repetition-level temporal analysis
    # -----------------------------------------

    for rep in result["repetitions"]:

        t = rep["timing"]

        start, bottom, end = (
            t[k]
            for k in (
                "start_frame",
                "bottom_frame",
                "end_frame",
            )
        )

        if (
            not start < bottom < end
            or any(
                i not in frames
                for i in (start, bottom, end)
            )
        ):
            raise ValueError(
                "Invalid repetition boundaries"
            )

        # Verify alignment between pose and evidence

        for i, k in [
            (start, "start_time"),
            (bottom, "bottom_time"),
            (end, "end_time"),
        ]:

            if abs(
                frames[i]["timestamp_ms"] / 1000 - t[k]
            ) > 0.002:

                raise ValueError("Timestamp mismatch")

        # -------------------------------------
        # Early ascent: first 25%
        # -------------------------------------

        early = bottom + max(
            1,
            round((end - bottom) * 0.25)
        )

        a = pair(bottom, "hip", "shoulder")
        b = pair(early, "hip", "shoulder")

        hip = None
        shoulder = None
        dx = None
        delta = None

        if a and b:

            hip = a[0][1] - b[0][1]

            shoulder = a[1][1] - b[1][1]

            dx = b[0][0] - a[0][0]

            delta = hip - shoulder

        # -------------------------------------
        # Temporal measurement series
        # -------------------------------------

        ascent = range(bottom, end + 1)

        full = range(start, end + 1)

        angles = series(ascent, angle)

        heels = series(full, heel)

        feet = series(full, foot_angle)

        # -------------------------------------
        # Establish initial heel baseline
        # -------------------------------------

        baseline = series(
            range(
                start,
                min(start + 5, bottom + 1)
            ),
            heel
        )

        base = (
            median(v for _, v in baseline)
            if len(baseline) >= 3
            else None
        )

        peak = (
            max(heels, key=lambda x: x[1])
            if heels and base is not None
            else None
        )

        ba = angle(bottom)
        ea = angle(early)

        # -------------------------------------
        # Construct enriched evidence
        # -------------------------------------

        rep["temporal"] = {

            "hip_drive": {

                "bottom_frame": bottom,

                "early_ascent_frame": early,

                "early_ascent_time":
                    frames[early]["timestamp_ms"] / 1000,

                "hip_rise_px": hip,

                "shoulder_rise_px": shoulder,

                "hip_horizontal_delta_px": dx,

                "relative_rise_px": delta,

                "paired_coverage": (
                    sum(
                        pair(i, "hip", "shoulder") is not None
                        for i in range(bottom, early + 1)
                    )
                    / (early - bottom + 1)
                ),
            },

            "torso": {

                **stats(angles, len(ascent)),

                "early_ascent_change_deg": (
                    ea - ba
                    if ea is not None and ba is not None
                    else None
                ),
            },

            "foot": {

                "baseline_relative_heel_px": base,

                "peak_relative_heel_change_px": (
                    peak[1] - base
                    if peak
                    else None
                ),

                "peak_frame": (
                    peak[0]
                    if peak
                    else None
                ),

                "peak_time": (
                    frames[peak[0]]["timestamp_ms"] / 1000
                    if peak
                    else None
                ),

                "heel_coverage": (
                    len(heels) / len(full)
                ),

                "inclination_deg": stats(
                    feet,
                    len(full)
                ),
            },

            "keyframes": {

                k: {
                    "frame_id": i,
                    "timestamp_ms": frames[i]["timestamp_ms"],
                }

                for k, i in [
                    ("start", start),
                    ("mid_descent", (start + bottom) // 2),
                    ("bottom", bottom),
                    ("early_ascent", early),
                    ("mid_ascent", (bottom + end) // 2),
                    ("end", end),
                ]

                if i in frames
            },

            "limitations": [
                "Raw 2D landmark estimates; camera motion "
                "and perspective not validated",

                "Early ascent is first 25% of ascent "
                "frame interval, an engineering choice",

                "Heel elevation relative to toe is not "
                "floor contact; baseline is median of "
                "first five frames",

                "No technique pass/fail thresholds applied",
            ],
        }

    result["schema_version"] = "1.1"

    return result