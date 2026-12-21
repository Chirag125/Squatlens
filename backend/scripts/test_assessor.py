import argparse
import json

from collections import Counter
from pathlib import Path

from agent.assessor import MultimodalAssessor
from agent.validator import AssessmentValidator


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--context",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--images",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--model",
        default=None,
    )

    parser.add_argument(
        "--text-only",
        action="store_true",
    )

    args = parser.parse_args()

    with args.context.open(
        "r",
        encoding="utf-8",
    ) as file:

        context = json.load(file)

    include_images = not args.text_only

    assessor = MultimodalAssessor(
        model=args.model,
    )

    validator = AssessmentValidator(
        context=context,
        include_images=include_images,
    )

    print("\n=== ASSESSMENT CONFIGURATION ===")

    print("Model:", assessor.model)
    print("Repetition:", context["rep_id"])

    print(
        "Retrieval mode:",
        context["retrieval_configuration"]["mode"],
    )

    print("Images included:", include_images)

    print(
        "Criteria:",
        len(context["criteria"]),
    )

    print("\nRunning multimodal inference...")

    result = assessor.assess(
        context=context,
        image_dir=args.images,
        include_images=include_images,
    )

    assessment = result["assessment"]
    statistics = result["statistics"]

    validation = validator.validate(
        assessment
    )

    print("\n=== INFERENCE STATISTICS ===")

    for key, value in statistics.items():

        if key == "usage":
            continue

        if isinstance(value, float):
            value = round(value, 3)

        print(f"{key:30s}: {value}")

    print("\n=== CRITERION ASSESSMENTS ===")

    for finding in assessment["findings"]:

        print("\n" + "-" * 65)

        print(
            "Criterion:",
            finding["criterion_id"],
        )

        print(
            "Verdict:",
            finding["verdict"],
        )

        print(
            "Visual assessability:",
            finding["visual_assessability"],
        )

        print(
            "Evidence basis:",
            finding["evidence_basis"],
        )

        print(
            "Confidence:",
            finding["confidence"],
        )

        print(
            "Visual observation:",
            finding["visual_observation"],
        )

        print(
            "Explanation:",
            finding["explanation"],
        )

        print(
            "Feedback:",
            finding["feedback"],
        )

        print(
            "Measurements:",
            finding["evidence"]["measurement_names"],
        )

        print(
            "Frames:",
            finding["evidence"]["frame_ids"],
        )

        print(
            "Document chunks:",
            finding["evidence"]["chunk_ids"],
        )

        print(
            "Uncertainties:",
            finding["uncertainties"],
        )

    verdict_counts = Counter(
        finding["verdict"]
        for finding in assessment["findings"]
    )

    visual_counts = Counter(
        finding["visual_assessability"]
        for finding in assessment["findings"]
    )

    print("\n=== VERDICT DISTRIBUTION ===")

    for verdict, count in verdict_counts.items():
        print(f"{verdict:25s}: {count}")

    print("\n=== VISUAL ASSESSABILITY ===")

    for status, count in visual_counts.items():
        print(f"{status:25s}: {count}")

    print("\n=== VALIDATION ===")

    print("Valid:", validation["valid"])
    print("Errors:", validation["error_count"])
    print("Warnings:", validation["warning_count"])

    for issue in validation["issues"]:

        print(
            f"[{issue['severity'].upper()}]",
            issue["criterion_id"],
            issue["code"],
            issue["message"],
        )

    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "assessments"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    mode = context[
        "retrieval_configuration"
    ]["mode"]

    modality = (
        "multimodal"
        if include_images
        else "text_only"
    )

    output_path = (
        output_dir
        / (
            f"rep_{context['rep_id']:03d}"
            f"_{mode}_{modality}.json"
        )
    )

    output = {
        "schema_version": "1.0",

        "status": (
            "validated"
            if validation["valid"]
            else "rejected"
        ),

        "statistics": statistics,

        "raw_assessment": assessment,

        "validation": validation,

        "verdict_distribution": dict(
            verdict_counts
        ),

        "visual_assessability_distribution": dict(
            visual_counts
        ),
    }

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("\nSaved:", output_path)

    if not validation["valid"]:

        print(
            "\nAssessment rejected. "
            "Inspect the validation issues."
        )

        raise SystemExit(1)

    print(
        "\nAssessment completed successfully."
    )


if __name__ == "__main__":
    main()