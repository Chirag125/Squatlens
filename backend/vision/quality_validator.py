from config import (
    MIN_LANDMARK_VISIBILITY,
    MIN_LANDMARK_PRESENCE
)


REQUIRED_JOINTS = [
    "shoulder",
    "hip",
    "knee",
    "ankle",
    "heel",
    "foot_index"
]


def is_valid_landmark(landmark):

    if landmark is None:
        return False

    return (
        landmark["visibility"]
        >= MIN_LANDMARK_VISIBILITY

        and landmark["presence"]
        >= MIN_LANDMARK_PRESENCE

        and landmark["in_frame"]
    )


def get_valid_point(landmarks, name):

    if landmarks is None:
        return None

    point = landmarks.get(name)

    if not is_valid_landmark(point):
        return None

    return [point["x"], point["y"]]


def select_body_side(frame_records):

    scores = {}

    for side in ["left", "right"]:

        total_score = 0
        total_points = 0

        for record in frame_records:

            landmarks = record["landmarks"]

            for joint in REQUIRED_JOINTS:

                total_points += 1

                if landmarks is None:
                    continue

                point = landmarks.get(
                    f"{side}_{joint}"
                )

                if is_valid_landmark(point):

                    total_score += (
                        point["visibility"]
                        * point["presence"]
                    )

        scores[side] = (
            total_score / total_points
            if total_points else 0
        )

    if max(scores.values()) == 0:
        raise ValueError(
            "No sufficiently visible body side"
        )

    return max(scores, key=scores.get), scores