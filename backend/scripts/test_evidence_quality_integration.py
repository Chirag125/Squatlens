
from copy import deepcopy

from config import OUTPUTS_DIR
from agent.evidence_retriever import EvidenceRetriever
from agent.rules_engine import RulesEngine


ORIGINAL_JOB = "5c0283703a064e67b25a70967a756089"
DIFFICULT_JOB = "7d19a7014a3440c88819698bb1df5317"


def load_evidence(job_id):

    path = (
        OUTPUTS_DIR
        / "jobs"
        / job_id
        / "evidence_enriched.json"
    )

    return EvidenceRetriever(path)


def inspect_recording(name, retriever, engine):

    print(f"\n=== {name.upper()} RECORDING ===")

    for rep_id in retriever.get_repetition_ids():

        print(f"\nRepetition {rep_id}")

        for criterion_id in [
            "vertical_bar_path",
            "midfoot_alignment",
            "hip_drive",
        ]:

            evidence = retriever.get_evidence(
                rep_id, criterion_id
            )

            result = engine.assess(evidence)

            reliability = evidence.get(
                "tracking_quality", {}
            ).get("reliability", "unavailable")

            print(f"\nCriterion: {criterion_id}")
            print(f"Tracking reliability: {reliability}")
            print(f"Assessability: {result['assessability']}")
            print(f"Verdict: {result['verdict']}")
            print(f"Reason: {result['reason']}")

            for observation in result["observations"]:

                print(
                    f"  {observation['name']}: "
                    f"{observation['value']} "
                    f"{observation['unit']}"
                )

                print(
                    f"    {observation['interpretation']}"
                )

            if criterion_id in {
                "vertical_bar_path",
                "midfoot_alignment",
            }:

                if reliability in {
                    "unreliable",
                    "unavailable",
                }:

                    assert not result["observations"], (
                        "Unreliable tracking produced "
                        "technique observations."
                    )

                    assert result["assessability"] == (
                        "insufficient"
                    )

                assert not any(
                    item["name"] ==
                    "horizontal_to_descent_ratio"
                    for item in result["observations"]
                )

                assert (
                    result["measurements"]
                    == evidence["measurements"]
                ), "Raw measurements were modified."

            assert result["verdict"] == "cannot_assess"


def test_partial_evidence(retriever, engine):

    evidence = deepcopy(
        retriever.get_evidence(
            retriever.get_repetition_ids()[0],
            "vertical_bar_path",
        )
    )

    path = "barbell.descent_vertical_px"

    evidence["measurements"].pop(path, None)

    evidence["measurement_quality"][path] = "unavailable"

    evidence["all_paths_available"] = False

    evidence["null_paths"].append(path)

    result = engine.assess(evidence)

    names = {
        item["name"]
        for item in result["observations"]
    }

    assert "horizontal_range" in names
    assert "vertical_descent" not in names
    assert "horizontal_to_descent_ratio" not in names

    print("\nPartial evidence handling: PASSED")


def test_missing_quality(retriever, engine):

    evidence = deepcopy(
        retriever.get_evidence(
            retriever.get_repetition_ids()[0],
            "vertical_bar_path",
        )
    )

    evidence["tracking_quality"] = {}
    evidence["measurement_quality"] = {}

    result = engine.assess(evidence)

    assert not result["observations"]
    assert result["assessability"] == "insufficient"

    print("Missing quality metadata: PASSED")


def test_low_midfoot_coverage(retriever, engine):

    evidence = deepcopy(
        retriever.get_evidence(
            retriever.get_repetition_ids()[0],
            "midfoot_alignment",
        )
    )

    evidence["measurements"][
        "barbell.midfoot_coverage"
    ] = 0.20

    result = engine.assess(evidence)

    assert not result["observations"]
    assert result["assessability"] == "insufficient"

    print("Low paired midfoot coverage: PASSED")


def test_signed_displacement(retriever, engine):

    evidence = deepcopy(
        retriever.get_evidence(
            retriever.get_repetition_ids()[0],
            "hip_drive",
        )
    )

    measurements = evidence["measurements"]

    measurements[
        "temporal.hip_drive.hip_rise_px"
    ] = -2.0

    measurements[
        "temporal.hip_drive.shoulder_rise_px"
    ] = -10.0

    measurements[
        "temporal.hip_drive.relative_rise_px"
    ] = 8.0

    result = engine.assess(evidence)

    relative = next(
        item
        for item in result["observations"]
        if item["name"] == "relative_hip_shoulder_rise"
    )

    interpretation = relative["interpretation"].lower()

    assert "downward" in interpretation
    assert "greater upward" not in interpretation

    print("Signed displacement interpretation: PASSED")


def main():

    original = load_evidence(ORIGINAL_JOB)
    difficult = load_evidence(DIFFICULT_JOB)

    engine = RulesEngine()

    inspect_recording("original", original, engine)

    inspect_recording("difficult", difficult, engine)

    test_partial_evidence(original, engine)

    test_missing_quality(original, engine)

    test_low_midfoot_coverage(original, engine)

    test_signed_displacement(original, engine)

    print("\nAll evidence quality integration tests passed.")


if __name__ == "__main__":
    main()
