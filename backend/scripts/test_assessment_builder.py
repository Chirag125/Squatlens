
import argparse
import json
import time

from pathlib import Path
from collections import Counter

from agent.assessment_builder import AssessmentBuilder
from agent.validator import AssessmentValidator


BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--context",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    context = json.loads(
        args.context.read_text(
            encoding="utf-8"
        )
    )

    builder = AssessmentBuilder()

    start = time.perf_counter()

    assessment = builder.build(
        context=context,
        visual_output=None,
        include_images=False,
    )

    build_seconds = (
        time.perf_counter() - start
    )

    validator = AssessmentValidator(
        context,
        include_images=False,
    )

    validation = validator.validate(
        assessment
    )

    verdicts = Counter(
        item["verdict"]
        for item in assessment["findings"]
    )

    evidence_basis = Counter(
        item["evidence_basis"]
        for item in assessment["findings"]
    )

    print("\n=== DETERMINISTIC ASSESSMENT ===")

    print("Repetition:", context["rep_id"])

    print(
        "Criteria:",
        len(assessment["findings"]),
    )

    print(
        "Build time:",
        round(build_seconds, 6),
        "seconds",
    )

    print(
        "Verdicts:",
        dict(verdicts),
    )

    print(
        "Evidence basis:",
        dict(evidence_basis),
    )

    for finding in assessment["findings"]:

        print("\nCriterion:", finding["criterion_id"])

        print("Verdict:", finding["verdict"])

        print(
            "Measurements:",
            finding["evidence"]["measurement_names"],
        )

        print(
            "Document chunks:",
            finding["evidence"]["chunk_ids"],
        )

        print("Feedback:", finding["feedback"])

    print("\n=== VALIDATION ===")

    print("Valid:", validation["valid"])

    print(
        "Errors:",
        validation["error_count"],
    )

    print(
        "Warnings:",
        validation["warning_count"],
    )

    for issue in validation["issues"]:

        print(issue)

    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "assessments"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / (
            f"rep_{context['rep_id']:03d}_"
            "deterministic.json"
        )
    )

    output = {
        "architecture": "deterministic",

        "status": (
            "validated"
            if validation["valid"]
            else "rejected"
        ),

        "assessment": assessment,

        "validation": validation,

        "statistics": {
            "build_seconds": build_seconds,
            "llm_requests": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
    }

    output_path.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nSaved:", output_path)

    if not validation["valid"]:

        raise SystemExit(1)

    print(
        "\nDeterministic assessment test: PASSED"
    )


if __name__ == "__main__":
    main()
