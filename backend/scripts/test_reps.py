import json
import matplotlib.pyplot as plt

from config import OUTPUT_DIR

from biomechanics.smoothing import (
    smooth_frame_metrics
)

from biomechanics.rep_detector import (
    detect_repetitions
)


INPUT_PATH = OUTPUT_DIR / "pose_data.json"
OUTPUT_PATH = OUTPUT_DIR / "rep_analysis.json"


def plot_smoothed_angles(records):

    timestamps = [
        record["timestamp_ms"] / 1000
        for record in records
    ]

    metrics = [
        "knee_angle",
        "hip_angle",
        "back_angle"
    ]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(14, 10),
        sharex=True
    )

    for ax, metric in zip(axes, metrics):

        raw_values = [
            record["metrics"].get(metric)
            for record in records
        ]

        smoothed_values = [
            record["smoothed_metrics"].get(metric)
            for record in records
        ]

        ax.plot(
            timestamps,
            raw_values,
            label="Raw",
            alpha=0.45,
            color="gray"
        )

        ax.plot(
            timestamps,
            smoothed_values,
            label="Smoothed",
            color="blue",
            linewidth=2
        )

        ax.set_title(
            metric.replace("_", " ").title()
        )

        ax.set_ylabel("Angle (degrees)")
        ax.grid(alpha=0.3)
        ax.legend()

    axes[-1].set_xlabel("Time (seconds)")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "smoothed_angles.png",
        dpi=150
    )

    plt.close()


def plot_repetitions(records, repetitions):

    timestamps = [
        record["timestamp_ms"] / 1000
        for record in records
    ]

    knee_angles = [
        record["smoothed_metrics"]["knee_angle"]
        for record in records
    ]

    plt.figure(figsize=(14, 6))

    plt.plot(
        timestamps,
        knee_angles,
        label="Smoothed knee angle",
        linewidth=2
    )

    for rep in repetitions:

        start = rep["start_time"]
        bottom = rep["bottom_time"]
        end = rep["end_time"]

        plt.axvspan(
            start,
            bottom,
            color="blue",
            alpha=0.10
        )

        plt.axvspan(
            bottom,
            end,
            color="green",
            alpha=0.10
        )

        plt.scatter(
            bottom,
            rep["bottom_metrics"]["knee_angle"],
            color="red",
            zorder=5
        )

        plt.annotate(
            f"Rep {rep['rep_id']}\n"
            f"{bottom:.2f}s\n"
            f"{rep['min_knee_angle']:.1f}°",
            (
                bottom,
                rep["bottom_metrics"]["knee_angle"]
            ),
            xytext=(0, -35),
            textcoords="offset points",
            ha="center"
        )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Knee angle (degrees)")
    plt.title("Squat Repetition Detection")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.margins(y=0.2)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "rep_detection.png",
        dpi=150
    )

    plt.close()


def main():

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            "pose_data.json not found. "
            "Run scripts.test_pose first."
        )

    with open(INPUT_PATH, "r") as file:

        data = json.load(file)

    records = data["frames"]
    metadata = data["metadata"]
    fps = metadata["fps"]

    if not records:
        raise ValueError("No frame records found")

    # Preserve reported and decoded frame counts.

    metadata["reported_frame_count"] = metadata.get(
        "reported_frame_count",
        metadata["frame_count"]
    )

    metadata["decoded_frame_count"] = len(records)

    metadata["decoded_duration"] = (
        len(records) / fps
    )

    print("Reported frames:",
          metadata["reported_frame_count"])

    print("Decoded frames:",
          metadata["decoded_frame_count"])

    print("Applying temporal smoothing...")

    records = smooth_frame_metrics(
        records,
        fps
    )

    print("Detecting repetitions...")

    repetitions = detect_repetitions(records)

    result = {
        "metadata": metadata,
        "selected_side": data["selected_side"],
        "side_quality_scores": data[
            "side_quality_scores"
        ],
        "rep_count": len(repetitions),
        "repetitions": repetitions,
        "frames": records
    }

    with open(OUTPUT_PATH, "w") as file:

        json.dump(
            result,
            file,
            indent=2,
            allow_nan=False
        )

    plot_smoothed_angles(records)

    plot_repetitions(
        records,
        repetitions
    )

    print("\nAnalysis complete")

    print(
        f"Total repetitions: {len(repetitions)}"
    )

    for rep in repetitions:

        print(f"\nRepetition {rep['rep_id']}")

        print(
            f"Start: {rep['start_time']:.3f}s"
        )

        print(
            f"Bottom: {rep['bottom_time']:.3f}s"
        )

        print(
            f"End: {rep['end_time']:.3f}s"
        )

        print(
            f"Duration: {rep['duration']:.3f}s"
        )

        print(
            f"Minimum knee angle: "
            f"{rep['min_knee_angle']:.2f}°"
        )

    print("\nOutputs saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()