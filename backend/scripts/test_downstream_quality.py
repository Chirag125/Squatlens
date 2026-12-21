
import json

from copy import deepcopy

from config import OUTPUTS_DIR
from agent.evidence_retriever import EvidenceRetriever
from agent.rules_engine import RulesEngine
from agent.assessment_builder import AssessmentBuilder
from agent.grounded_reasoner import GroundedReasoner
from agent.validator import AssessmentValidator


JOBS = {
    "original": "5c0283703a064e67b25a70967a756089",
    "difficult": "7d19a7014a3440c88819698bb1df5317",
}

TRACKING_CRITERIA = {
    "vertical_bar_path",
    "midfoot_alignment",
}


def test_recording(name, job_id):

    root = OUTPUTS_DIR / "jobs" / job_id

    retriever = EvidenceRetriever(
        root / "evidence_enriched.json"
    )

    engine = RulesEngine()
    builder = AssessmentBuilder()
    reasoner = GroundedReasoner()

    print(f"\n=== {name.upper()} ===")

    for rep_id in retriever.get_repetition_ids():

        context_path = (
            root
            / "contexts"
            / f"rep_{rep_id:03d}.json"
        )

        context = json.loads(
            context_path.read_text(encoding="utf-8")
        )

        # Refresh deterministic assessments.
        # Saved contexts contain the older rules.

        for criterion in context["criteria"]:

            criterion_id = criterion["criterion_id"]

            evidence = retriever.get_evidence(
                rep_id,
                criterion_id,
            )

            criterion["deterministic_assessment"] = (
                engine.assess(evidence)
            )

        assessment = builder.build(
            context=context,
            include_images=False,
        )

        validator = AssessmentValidator(
            context=context,
            include_images=False,
        )

        validation = validator.validate(assessment)

        assert validation["valid"], validation["issues"]

        print(f"\nRepetition {rep_id}")
        print("Baseline validation: PASSED")

        # Prepare the reasoning payload without
        # actually calling Ollama.

        prepared, skipped = reasoner.prepare_context(
            context=context,
            assessment=assessment,
        )

        prepared_ids = {
            item["criterion_id"]
            for item in prepared
        }

        findings = {
            item["criterion_id"]: item
            for item in assessment["findings"]
        }

        print("Reasoning eligible:", sorted(prepared_ids))

        for criterion in context["criteria"]:

            criterion_id = criterion["criterion_id"]

            if criterion_id not in TRACKING_CRITERIA:
                continue

            deterministic = criterion[
                "deterministic_assessment"
            ]

            reliability = deterministic.get(
                "tracking_quality", {}
            ).get("reliability", "unavailable")

            finding = findings[criterion_id]

            print(f"\nCriterion: {criterion_id}")
            print("Reliability:", reliability)

            print(
                "Measurement references:",
                finding["evidence"]["measurement_names"],
            )

            if reliability in {"unreliable", "unavailable"}:

                assert not finding["evidence"][
                    "measurement_names"
                ]

                assert not finding["evidence"]["frame_ids"]

                assert finding["evidence_basis"] == (
                    "insufficient"
                )

                assert criterion_id not in prepared_ids

                assert "Measured evidence:" not in (
                    finding["explanation"]
                )

                print("Downstream suppression: PASSED")

                # Simulate an invalid measurement
                # reference entering the final assessment.

                corrupted = deepcopy(assessment)

                target = next(
                    item
                    for item in corrupted["findings"]
                    if item["criterion_id"] == criterion_id
                )

                target["evidence"]["measurement_names"] = [
                    "horizontal_range"
                    if criterion_id == "vertical_bar_path"
                    else "midfoot_rmse"
                ]

                target["evidence_basis"] = "numerical"

                invalid = validator.validate(corrupted)

                assert not invalid["valid"]

                codes = {
                    issue["code"]
                    for issue in invalid["issues"]
                }

                assert "invalid_measurement_reference" in codes

                assert "unreliable_tracking_evidence" in codes

                print("Invalid evidence rejection: PASSED")

            else:

                allowed_names = {
                    item["name"]
                    for item in deterministic["observations"]
                }

                assert set(
                    finding["evidence"]["measurement_names"]
                ) == allowed_names

                if allowed_names:
                    assert criterion_id in prepared_ids

                print("Eligible evidence preservation: PASSED")

        # Every numerical fact sent to the reasoner
        # must originate from an approved observation.

        for item in prepared:

            finding = findings[item["criterion_id"]]

            allowed_names = set(
                finding["evidence"]["measurement_names"]
            )

            for fact in item["facts"]:

                assert set(
                    fact["measurement_names"]
                ).issubset(allowed_names)

        print("\nReasoning payload isolation: PASSED")


def main():

    for name, job_id in JOBS.items():

        test_recording(name, job_id)

    print("\nAll downstream quality tests passed.")


if __name__ == "__main__":
    main()
