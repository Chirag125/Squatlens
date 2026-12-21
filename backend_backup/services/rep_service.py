import math

from copy import deepcopy
from pathlib import Path

from biomechanics.smoothing import (
    smooth_frame_metrics,
)

from biomechanics.rep_detector import (
    detect_repetitions,
)

from services.storage import JobStorage
from biomechanics.rep_quality import RepetitionQualityEvaluator


def process_repetitions(
    pose_data,
    output_dir,
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Preserve original pose evidence

    data = deepcopy(pose_data)

    records = data["frames"]
    metadata = data["metadata"]

    fps = metadata["fps"]

    if not records:

        raise ValueError(
            "No frame records found"
        )

    if not math.isfinite(fps) or fps <= 0:

        raise ValueError(
            "Invalid video FPS"
        )

    # Preserve reported and decoded frame counts

    metadata["reported_frame_count"] = (
        metadata.get(
            "reported_frame_count",
            metadata["frame_count"],
        )
    )

    metadata["decoded_frame_count"] = len(
        records
    )

    metadata["decoded_duration"] = (
        len(records) / fps
    )

    # Temporal smoothing

    records = smooth_frame_metrics(
        records,
        fps,
    )

    # Repetition detection

    repetitions = detect_repetitions(
        records, side=data["selected_side"]
    )
    quality = RepetitionQualityEvaluator().evaluate_all(repetitions)
    repetitions = quality["repetitions"]

    result = {
        "metadata": metadata,

        "selected_side": data[
            "selected_side"
        ],

        "side_quality_scores": data[
            "side_quality_scores"
        ],

        "rep_count": len(repetitions),
        "candidate_count": quality["candidate_count"],
        "excluded_candidates": quality["excluded_candidates"],

        "repetitions": repetitions,

        "frames": records,
    }

    JobStorage.write_json(
        output_dir / "rep_analysis.json",
        result,
    )

    return result
