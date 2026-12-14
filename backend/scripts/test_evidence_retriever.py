import json

from agent.evidence_retriever import EvidenceRetriever


def main():

    retriever = EvidenceRetriever()

    rep_ids = retriever.get_repetition_ids()

    print("\n--- Available Repetitions ---")

    print(rep_ids)

    for rep_id in rep_ids:

        print("\n" + "=" * 60)
        print(f"REPETITION {rep_id}")
        print("=" * 60)

        results = retriever.get_all_evidence(
            rep_id
        )

        for result in results:

            print(
                "\nCriterion:",
                result["criterion_id"],
            )

            print(
                "Mode:",
                result["assessment_mode"],
            )

            print(
                "Available measurements:",
                len(result["measurements"]),
            )

            print(
                "Missing paths:",
                result["missing_paths"],
            )

            print(
                "Null paths:",
                result["null_paths"],
            )

            print(
                "All paths available:",
                result["all_paths_available"],
            )

    print("\n--- Detailed Depth Evidence ---")

    depth_evidence = retriever.get_evidence(
        rep_id=1,
        criterion_id="squat_depth",
    )

    print(
        json.dumps(
            depth_evidence,
            indent=2,
        )
    )

    print("\n--- Detailed Bar Path Evidence ---")

    bar_evidence = retriever.get_evidence(
        rep_id=1,
        criterion_id="vertical_bar_path",
    )

    print(
        json.dumps(
            bar_evidence,
            indent=2,
        )
    )

    print("\nEvidence retrieval completed.")


if __name__ == "__main__":
    main()