
import argparse
import json

from pathlib import Path

from agent.assessor import MultimodalAssessor
from agent.assessment_builder import AssessmentBuilder
from agent.validator import AssessmentValidator

from config import OUTPUT_DIR


DEFAULT_JOB_ID = (
    "16d583e62e7140f78877a0c2d709c5d4"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--job-id",
        default=DEFAULT_JOB_ID,
    )

    parser.add_argument(
        "--rep",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--visual",
        action="store_true",
    )

    args = parser.parse_args()

    job_dir = (
        OUTPUT_DIR / "jobs" / args.job_id
    )

    context_path = (
        job_dir
        / "contexts"
        / f"rep_{args.rep:03d}.json"
    )

    image_dir = job_dir / "keyframes"

    if not context_path.is_file():

        raise FileNotFoundError(context_path)

    context = json.loads(
        context_path.read_text(
            encoding="utf-8"
        )
    )

    builder = AssessmentBuilder()

    baseline = builder.build(
        context=context,
        visual_output=None,
        include_images=False,
    )

    assessor = MultimodalAssessor()

    result = assessor.assess(
        context=context,
        image_dir=image_dir,
        include_images=args.visual,
        include_reasoning=True,
    )

    assessment = result["assessment"]

    statistics = result["statistics"]

    validator = AssessmentValidator(
        context=context,
        include_images=statistics["images_included"],
    )

    validation = validator.validate(assessment)

    baseline_findings = {
        item["criterion_id"]: item
        for item in baseline["findings"]
    }

    grounded_findings = {
        item["criterion_id"]: item
        for item in assessment["findings"]
    }

    assert validation["valid"], validation["issues"]

    assert set(baseline_findings) == set(
        grounded_findings
    )

    # Verify that reasoning cannot modify verdicts
    # or the numerical measurement references.

    for criterion_id, finding in grounded_findings.items():

        original = baseline_findings[criterion_id]

        assert finding["verdict"] == original["verdict"]

        assert (
            finding["evidence"]["measurement_names"]
            == original["evidence"]["measurement_names"]
        )

        assert (
            finding["evidence"]["chunk_ids"]
            == original["evidence"]["chunk_ids"]
        )

        assert (
            finding["confidence"]
            == original["confidence"]
        )

    print("\n=== GENERATED INTERPRETATIONS ===")

    for interpretation in statistics[
        "reasoning_interpretations"
    ]:

        print("\n" + "=" * 60)

        print(
            "Criterion:",
            interpretation["criterion_id"],
        )

        print(
            "\nInterpretation:",
            interpretation["interpretation"],
        )

        print(
            "\nFeedback:",
            interpretation["actionable_feedback"],
        )

        print(
            "\nMeasurements:",
            interpretation["measurement_names"],
        )

        print(
            "Frames:",
            interpretation["frame_ids"],
        )

        print(
            "Document chunks:",
            interpretation["chunk_ids"],
        )

        print(
            "Uncertainties:",
            interpretation["uncertainties"],
        )

    print("\n=== REASONING STATISTICS ===")

    print(
        json.dumps(
            statistics["reasoning_statistics"],
            indent=2,
        )
    )

    print("\n=== REASONING FAILURES ===")

    print(
        json.dumps(
            statistics["reasoning_failures"],
            indent=2,
        )
    )

    print("\n=== VALIDATION ===")

    print("Valid:", validation["valid"])

    print("Errors:", validation["error_count"])

    print("Warnings:", validation["warning_count"])

    print("Verdicts preserved: PASSED")

    print("Measurement references preserved: PASSED")

    print("Document references preserved: PASSED")

    output_dir = job_dir / "reasoning_tests"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    mode = (
        "multimodal"
        if args.visual
        else "text"
    )

    output_path = (
        output_dir
        / f"rep_{args.rep:03d}_{mode}.json"
    )

    output = {
        "baseline": baseline,
        "assessment": assessment,
        "statistics": statistics,
        "validation": validation,
    }

    output_path.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\nSaved:", output_path)

    if not statistics["reasoning_applied"]:

        raise RuntimeError(
            "No grounded interpretations were applied. "
            "Inspect the reasoning diagnostics."
        )

    if statistics["reasoning_failures"]:

        print(
            "\nPARTIAL SUCCESS: Some reasoning "
            "requests failed."
        )

    else:

        print("\nGROUNDED REASONER TEST PASSED")


if __name__ == "__main__":

    main()
