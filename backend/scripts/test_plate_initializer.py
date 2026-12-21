
from tracking.plate_initializer import (
    PlateInitializer,
)


def candidate(x, y, radius, score=0.85):
    return {
        "x": x,
        "y": y,
        "radius": radius,
        "score": score,
        "edge_support": 0.8,
    }


def test_transient_detection():
    initializer = PlateInitializer()

    result = initializer.update(
        [candidate(170, 270, 71)],
        frame_id=0,
    )

    assert result["status"] == "unconfirmed"

    result = initializer.update(
        [candidate(200, 220, 128)],
        frame_id=1,
    )

    assert result["status"] == "unconfirmed"

    result = initializer.update(
        [candidate(202, 223, 130)],
        frame_id=2,
    )

    assert result["status"] == "unconfirmed"

    result = initializer.update(
        [candidate(204, 227, 129)],
        frame_id=3,
    )

    assert result["status"] == "confirmed"
    assert result["radius_anchor"] == 129

    print("Transient detection: PASSED")


def test_stable_detection():
    initializer = PlateInitializer()

    for frame_id, radius in enumerate(
        [92, 94, 93]
    ):
        result = initializer.update(
            [
                candidate(
                    370,
                    435 + frame_id * 2,
                    radius,
                )
            ],
            frame_id,
        )

    assert result["status"] == "confirmed"
    assert result["radius_anchor"] == 93

    print("Stable detection: PASSED")


def test_ambiguous_detection():
    initializer = PlateInitializer()

    for frame_id in range(3):
        result = initializer.update(
            [
                candidate(170, 270, 71),
                candidate(200, 220, 129),
            ],
            frame_id,
        )

    assert result["status"] == "unconfirmed"

    assert (
        result["reason"]
        == "ambiguous_hypotheses"
    )

    print("Ambiguous detection: PASSED")


def test_expired_hypothesis():
    initializer = PlateInitializer(
        window_frames=5
    )

    initializer.update(
        [candidate(170, 270, 71)],
        frame_id=0,
    )

    result = initializer.update(
        [candidate(170, 270, 71)],
        frame_id=10,
    )

    assert result["status"] == "unconfirmed"

    assert result["hypotheses"][0]["hits"] == 1

    print("Expired hypothesis: PASSED")


def test_missing_candidates():
    initializer = PlateInitializer()

    result = initializer.update([], 0)

    assert result["status"] == "unconfirmed"
    assert result["candidate"] is None

    print("Missing candidates: PASSED")


if __name__ == "__main__":
    test_transient_detection()
    test_stable_detection()
    test_ambiguous_detection()
    test_expired_hypothesis()
    test_missing_candidates()

    print("\nAll initializer tests passed.")
