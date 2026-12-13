import numpy as np

from vision.quality_validator import get_valid_point


def calculate_angle(a, b, c):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)

    vector_ba = a - b
    vector_bc = c - b

    denominator = (
        np.linalg.norm(vector_ba)
        * np.linalg.norm(vector_bc)
    )

    if denominator < 1e-8:
        return None

    cosine = (
        np.dot(vector_ba, vector_bc)
        / denominator
    )

    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine))

    return float(angle)


def calculate_back_angle(shoulder, hip):

    dx = shoulder[0] - hip[0]
    dy = shoulder[1] - hip[1]

    if np.hypot(dx, dy) < 1e-8:
        return None

    return float(
        np.degrees(
            np.arctan2(abs(dy), abs(dx))
        )
    )


def calculate_metrics(landmarks, side):

    def get(joint):
        return get_valid_point(
            landmarks,
            f"{side}_{joint}"
        )

    shoulder = get("shoulder")
    hip = get("hip")
    knee = get("knee")
    ankle = get("ankle")
    heel = get("heel")
    toe = get("foot_index")

    metrics = {
        "knee_angle": None,
        "hip_angle": None,
        "back_angle": None,
        "depth_proxy_px": None,
        "midfoot_x": None
    }

    if all(
        p is not None
        for p in [hip, knee, ankle]
    ):

        metrics["knee_angle"] = calculate_angle(
            hip, knee, ankle
        )

    if all(
        p is not None
        for p in [shoulder, hip, knee]
    ):

        metrics["hip_angle"] = calculate_angle(
            shoulder, hip, knee
        )

    if shoulder is not None and hip is not None:

        metrics["back_angle"] = calculate_back_angle(
            shoulder, hip
        )

    if hip is not None and knee is not None:

        metrics["depth_proxy_px"] = (
            hip[1] - knee[1]
        )

    if heel is not None and toe is not None:

        metrics["midfoot_x"] = (
            heel[0] + toe[0]
        ) / 2

    return metrics