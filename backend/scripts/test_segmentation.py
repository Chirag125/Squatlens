
import argparse
import json

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from biomechanics.motion_signals import (
    build_motion_signals,
)

from biomechanics.rep_detector import (
    detect_repetitions,
)

from biomechanics.rep_detector_v1 import (
    detect_repetitions as detect_v1,
)

from biomechanics.smoothing import (
    smooth_frame_metrics,
)


def print_repetitions(name, repetitions):

    print(f"\n{name}")
    print("=" * 60)

    print(f"Detected cycles: {len(repetitions)}")

    for rep in repetitions:

        print(
            f"\nRep {rep['rep_id']}: "
            f"{rep['start_frame']} -> "
            f"{rep['bottom_frame']} -> "
            f"{rep['end_frame']}"
        )

        print(
            f"Duration: {rep['duration']:.3f}s"
        )

        print(
            f"Descent: "
            f"{rep['descent_duration']:.3f}s"
        )

        print(
            f"Ascent: "
            f"{rep['ascent_duration']:.3f}s"
        )

        if "segmentation" in rep:

            print(
                json.dumps(
                    rep["segmentation"],
                    indent=2,
                )
            )


def plot_results(
    records,
    motion,
    v1,
    v2,
    output_dir,
):

    frames = [
        record["frame_id"]
        for record in records
    ]

    knee = [
        record["smoothed_metrics"].get(
            "knee_angle"
        )
        for record in records
    ]

    knee = np.asarray(knee, dtype=float)

    fig, axes = plt.subplots(
        3, 1,
        figsize=(14, 12),
        sharex=True,
    )

    axes[0].plot(
        frames,
        knee,
        label="Smoothed knee angle",
    )

    axes[0].axhline(
        160,
        linestyle="--",
        label="V1 standing threshold",
    )

    axes[0].set_ylabel("Degrees")

    axes[1].plot(
        frames,
        motion["hip_y"],
        label="Hip Y",
    )

    axes[1].plot(
        frames,
        motion["shoulder_y"],
        label="Shoulder Y",
    )

    axes[1].set_ylabel("Pixels")

    axes[2].plot(
        frames,
        motion["displacement"],
        label="Normalized displacement",
    )

    axes[2].set_ylabel("Torso lengths")

    for axis in axes:

        for rep in v1:

            axis.axvspan(
                rep["start_frame"],
                rep["end_frame"],
                color="red",
                alpha=0.10,
            )

            axis.axvline(
                rep["bottom_frame"],
                color="red",
                linestyle=":",
            )

        for rep in v2:

            axis.axvspan(
                rep["start_frame"],
                rep["end_frame"],
                color="green",
                alpha=0.10,
            )

            axis.axvline(
                rep["bottom_frame"],
                color="green",
                linestyle="--",
            )

        axis.legend()

        axis.grid(alpha=0.2)

    axes[2].set_xlabel("Frame ID")

    fig.suptitle(
        "Segmentation comparison: "
        "V1 red, V2 green"
    )

    fig.tight_layout()

    path = (
        output_dir
        / "segmentation_comparison.png"
    )

    fig.savefig(path, dpi=150)

    plt.close(fig)

    print(f"\nPlot saved: {path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pose",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    args = parser.parse_args()

    pose_path = Path(args.pose)

    output_dir = Path(args.output)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with pose_path.open(
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    records = data["frames"]

    fps = data["metadata"]["fps"]

    selected_side = data.get("selected_side")

    smooth_frame_metrics(records, fps)

    motion = build_motion_signals(
        records,
        side=selected_side,
    )

    v1 = detect_v1(records)

    v2 = detect_repetitions(
        records,
        side=selected_side,
    )

    print(f"Frames: {len(records)}")

    print(f"Motion side: {motion['side']}")

    print(
        f"Motion coverage: "
        f"{motion['coverage']:.2%}"
    )

    print(
        f"Torso scale: "
        f"{motion['torso_scale_px']:.2f}px"
    )

    print_repetitions("V1", v1)

    print_repetitions("V2", v2)

    result = {
        "source": str(pose_path),

        "frame_count": len(records),

        "fps": fps,

        "motion_side": motion["side"],

        "motion_coverage": motion["coverage"],

        "torso_scale_px": motion["torso_scale_px"],

        "v1": v1,

        "v2": v2,
    }

    with (
        output_dir / "segmentation_comparison.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            result,
            file,
            indent=2,
            allow_nan=False,
        )

    plot_results(
        records,
        motion,
        v1,
        v2,
        output_dir,
    )


if __name__ == "__main__":
    main()
