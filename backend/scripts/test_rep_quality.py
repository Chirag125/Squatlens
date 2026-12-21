
import json

from config import OUTPUTS_DIR

from biomechanics.rep_quality import (
    RepetitionQualityEvaluator,
)


JOBS = {
    "original": "02c380b63e934ae1bf2c2dc38d5e1c07",
    "difficult": "91af7711eaee440ca391034a363ce827",
}


def main():

    evaluator = RepetitionQualityEvaluator()

    for name, job_id in JOBS.items():

        path = (
            OUTPUTS_DIR
            / "jobs"
            / job_id
            / "rep_analysis.json"
        )

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        result = evaluator.evaluate_all(
            data["repetitions"]
        )

        print(f"\n=== {name.upper()} ===")

        print("Candidates:", result["candidate_count"])
        print("Accepted:", result["accepted_count"])
        print("Excluded:", result["excluded_count"])

        for rep in result["repetitions"]:

            quality = rep["segmentation_validation"]

            print(
                f"\nRep {rep['rep_id']} "
                f"(candidate {rep['candidate_id']})"
            )

            print("Status:", quality["status"])
            print("Flags:", quality["flags"])
            print("Warnings:", quality["warnings"])

        for rep in result["excluded_candidates"]:

            quality = rep["segmentation_validation"]

            print(
                f"\nExcluded candidate "
                f"{rep['candidate_id']}"
            )

            print("Status:", quality["status"])
            print("Flags:", quality["flags"])
            print("Warnings:", quality["warnings"])

        assert result["accepted_count"] == 2

        assert result["excluded_count"] == (
            0 if name == "original" else 1
        )

        if name == "original":

            assert all(
                rep["segmentation_validation"]["status"]
                == "supported"
                for rep in result["repetitions"]
            )

        else:

            assert result["excluded_candidates"][0][
                "candidate_id"
            ] == 2

        print("\nRegression: PASSED")

    print("\nAll repetition quality regression tests passed.")


if __name__ == "__main__":
    main()
