
import cv2
import json

from config import OUTPUT_DIR
from tracking.barbell_detector import BarbellDetector


INPUT_PATH = OUTPUT_DIR / "rep_analysis.json"
VIDEO_PATH = OUTPUT_DIR.parent / "data" / "squat.mp4"
DEBUG_DIR = OUTPUT_DIR / "barbell_debug"


def draw_detections(frame, result):

    # Draw the region of interest
    x1, y1, x2, y2 = result["roi"]

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (255, 0, 0),
        2
    )

    best = result["best_candidate"]

    # Draw rejected candidates first
    for i, candidate in enumerate(result["candidates"]):

        if candidate is best:
            continue

        cx = int(candidate["x"])
        cy = int(candidate["y"])
        radius = int(candidate["radius"])
        score = candidate["score"]

        cv2.circle(
            frame,
            (cx, cy),
            radius,
            (0, 0, 255),
            1
        )

        cv2.putText(
            frame,
            f"{score:.2f}",
            (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1
        )

    # Draw the selected candidate last
    if best is not None:

        cx = int(best["x"])
        cy = int(best["y"])
        radius = int(best["radius"])
        score = best["score"]

        cv2.circle(
            frame,
            (cx, cy),
            radius,
            (0, 255, 0),
            3
        )

        cv2.circle(
            frame,
            (cx, cy),
            5,
            (255, 255, 0),
            -1
        )

        cv2.putText(
            frame,
            f"PLATE: {score:.2f}",
            (cx + 10, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "No reliable plate detected",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    return frame


def print_detections(frame_id, result):

    print(f"\n{'=' * 50}")
    print(f"Frame: {frame_id}")
    print(f"Status: {result['status']}")
    print(f"Candidates: {len(result['candidates'])}")

    for i, candidate in enumerate(result["candidates"]):

        features = candidate["features"]

        print(
            f"\nCandidate {i + 1}: "
            f"{candidate['score']:.3f}"
        )

        print(
            f"  Centre: "
            f"({candidate['x']:.1f}, "
            f"{candidate['y']:.1f})"
        )

        print(f"  Radius: {candidate['radius']:.2f}")
        print(f"  Darkness: {features['dark_ratio']:.3f}")
        print(f"  Uniformity: {features['uniformity']:.3f}")
        print(f"  Contrast: {features['contrast']:.3f}")
        print(f"  Proximity: {features['proximity']:.3f}")

    best = result["best_candidate"]

    if best is not None:

        print(
            f"\nSelected plate: "
            f"score={best['score']:.3f}"
        )

    else:

        print("\nNo reliable plate detected")


def main():

    DEBUG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Rep analysis not found: {INPUT_PATH}"
        )

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    side = data["selected_side"]

    records = {
        record["frame_id"]: record
        for record in data["frames"]
    }

    # Select start, bottom and end frames
    # from every detected repetition.

    target_frames = set()

    for rep in data["repetitions"]:

        target_frames.update([
            rep["start_frame"],
            rep["bottom_frame"],
            rep["end_frame"]
        ])

    if not target_frames:
        print("No repetitions found.")
        return

    print("Selected side:", side)
    print("Target frames:", sorted(target_frames))
    print("Video:", VIDEO_PATH)

    detector = BarbellDetector()

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Cannot open video: {VIDEO_PATH}"
        )

    frame_id = 0
    results = []
    detected_count = 0

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            if frame_id in target_frames:

                record = records.get(frame_id)

                if record is None:
                    print(f"Frame {frame_id}: Missing record")
                    frame_id += 1
                    continue

                landmarks = record.get("landmarks") or {}

                # Run detection on the original frame,
                # before drawing any annotations.

                result = detector.detect(
                    frame,
                    landmarks,
                    side
                )

                if result is None:

                    print(f"Frame {frame_id}: Invalid ROI")

                    results.append({
                        "frame_id": frame_id,
                        "timestamp_ms": record["timestamp_ms"],
                        "roi": None,
                        "candidates": [],
                        "best_candidate": None,
                        "status": "invalid_roi"
                    })

                    cv2.putText(
                        frame,
                        "Invalid ROI",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )

                else:

                    print_detections(
                        frame_id,
                        result
                    )

                    frame = draw_detections(
                        frame,
                        result
                    )

                    if result["best_candidate"] is not None:
                        detected_count += 1

                    results.append({
                        "frame_id": frame_id,
                        "timestamp_ms": record["timestamp_ms"],
                        **result
                    })

                cv2.putText(
                    frame,
                    f"Frame: {frame_id}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                output_path = (
                    DEBUG_DIR /
                    f"frame_{frame_id:04d}.jpg"
                )

                if not cv2.imwrite(str(output_path), frame):
                    print(f"Failed to save: {output_path}")

            frame_id += 1

            if frame_id > max(target_frames):
                break

    finally:

        cap.release()

    # Save all detection results.

    json_path = DEBUG_DIR / "detections.json"

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=2
        )

    print(f"\n{'=' * 50}")
    print("BARBELL DETECTION SUMMARY")
    print(f"{'=' * 50}")

    print(f"Target frames: {len(target_frames)}")
    print(f"Processed frames: {len(results)}")
    print(f"Selected plates: {detected_count}")
    print(f"Uncertain/invalid: {len(results) - detected_count}")

    if results:

        selection_rate = (
            detected_count / len(results)
        ) * 100

        print(f"Selection rate: {selection_rate:.2f}%")

    print(f"\nImages saved to: {DEBUG_DIR}")
    print(f"JSON saved to: {json_path}")


if __name__ == "__main__":
    main()
