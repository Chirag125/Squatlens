from analysis.tracking_quality import (
    TrackingQualityEvaluator,
)

from analysis.barbell_metrics import (
    summarize_reps,
)


def make_frames(count=100):

    return [
        {
            "frame_id": i,
            "timestamp_ms": round(i * 1000 / 30),

            "x": 200.0 + i * 0.1,
            "y": 300.0 + i * 0.5,

            "radius": 70.0,

            "midfoot_x": 205.0,

            "status": (
                "detected"
                if i % 10 == 0
                else "tracked"
            ),
        }
        for i in range(count)
    ]


def mark_missing(frame):

    frame.update({
        "status": "unavailable",
        "x": None,
        "y": None,
        "radius": None,
    })


INITIALIZATION = {
    "frame_id": 0,
    "hits": 9,
    "score": 0.85,
}


def test_stable_unverified_tracking():

    evaluator = TrackingQualityEvaluator()

    result = evaluator.evaluate(
        make_frames(),
        fps=30,
        initialization=INITIALIZATION,
    )

    assert result["coverage"] == 1.0

    assert result["reliability"] == "limited"

    assert not result["identity_verified"]

    assert not result["failed_checks"]

    print("Stable unverified tracking: PASSED")


def test_verified_tracking():

    evaluator = TrackingQualityEvaluator()

    result = evaluator.evaluate(
        make_frames(),
        fps=30,
        initialization=INITIALIZATION,
        identity_verified=True,
    )

    assert result["reliability"] == "usable"

    print("Verified tracking: PASSED")


def test_low_coverage():

    frames = make_frames()

    for frame in frames[:60]:
        mark_missing(frame)

    result = TrackingQualityEvaluator().evaluate(
        frames,
        fps=30,
    )

    assert result["coverage"] == 0.4

    assert result["reliability"] == "unreliable"

    assert (
        "low_tracking_coverage"
        in result["failed_checks"]
    )

    print("Low coverage: PASSED")


def test_inconsistent_radius():

    frames = make_frames()

    for i, frame in enumerate(frames):

        frame["radius"] = (
            140.0 if i % 2 == 0 else 25.0
        )

    result = TrackingQualityEvaluator().evaluate(
        frames,
        fps=30,
    )

    assert result["reliability"] == "unreliable"

    assert (
        "inconsistent_radius"
        in result["failed_checks"]
    )

    print("Inconsistent radius: PASSED")


def test_position_jump():

    frames = make_frames()

    frames[50]["x"] += 100

    result = TrackingQualityEvaluator().evaluate(
        frames,
        fps=30,
    )

    assert result["reliability"] == "unreliable"

    assert result["large_jump_count"] > 0

    print("Position jump: PASSED")


def test_extended_gap():

    frames = make_frames()

    for frame in frames[30:50]:
        mark_missing(frame)

    result = TrackingQualityEvaluator().evaluate(
        frames,
        fps=30,
    )

    assert result["longest_missing_run_frames"] == 20

    assert (
        "long_tracking_gap"
        in result["failed_checks"]
    )

    print("Extended tracking gap: PASSED")


def test_unavailable_tracking():

    frames = make_frames()

    for frame in frames:
        mark_missing(frame)

    result = TrackingQualityEvaluator().evaluate(
        frames,
        fps=30,
    )

    assert result["coverage"] == 0.0

    assert result["reliability"] == "unavailable"

    assert result["median_radius_px"] is None

    print("Unavailable tracking: PASSED")


def test_partial_measurements():

    frames = make_frames()

    mark_missing(frames[10])

    repetitions = [
        {
            "rep_id": 1,
            "start_frame": 10,
            "bottom_frame": 40,
            "end_frame": 80,
        }
    ]

    result = summarize_reps(
        frames,
        repetitions,
        fps=30,
        initialization=INITIALIZATION,
    )[0]

    assert result["frames"] == 71

    assert result["valid_frames"] == 70

    assert result["horizontal_range_px"] is not None

    assert result["descent_vertical_px"] is None

    assert result["descent_horizontal_px"] is None

    assert result["midfoot_rmse_px"] is not None

    quality = result["quality"][
        "measurement_quality"
    ]

    assert quality[
        "horizontal_range_px"
    ] == "limited"

    assert quality[
        "descent_vertical_px"
    ] == "unavailable"

    print("Partial measurements: PASSED")


def test_invalid_coordinates():

    frames = make_frames()

    frames[0]["y"] = None
    frames[1]["radius"] = -10
    frames[2]["x"] = float("nan")

    result = TrackingQualityEvaluator().evaluate(
        frames,
        fps=30,
    )

    assert result["valid_frames"] == 97

    print("Invalid coordinates: PASSED")


if __name__ == "__main__":

    test_stable_unverified_tracking()
    test_verified_tracking()
    test_low_coverage()
    test_inconsistent_radius()
    test_position_jump()
    test_extended_gap()
    test_unavailable_tracking()
    test_partial_measurements()
    test_invalid_coordinates()

    print("\nAll tracking quality tests passed.")