import json

from pathlib import Path
from collections import Counter

from agent.skill_loader import SkillLoader
from agent.evidence_retriever import EvidenceRetriever
from agent.rules_engine import RulesEngine


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "rule_assessment.json"
)


def main():

    skill = SkillLoader()

    evidence_retriever = EvidenceRetriever(
        skill_loader=skill
    )

    rules_engine = RulesEngine(
        skill_loader=skill
    )

    all_results = []

    for rep_id in (
        evidence_retriever.get_repetition_ids()
    ):

        print("\n" + "=" * 65)
        print(f"REPETITION {rep_id}")
        print("=" * 65)

        evidence = (
            evidence_retriever.get_all_evidence(
                rep_id
            )
        )

        results = rules_engine.assess_all(
            evidence
        )

        for result in results:

            print(
                "\nCriterion:",
                result["criterion_name"],
            )

            print(
                "Assessability:",
                result["assessability"],
            )

            print(
                "Verdict:",
                result["verdict"],
            )

            for observation in result["observations"]:

                print(
                    f"  {observation['name']}: "
                    f"{observation['value']:.2f} "
                    f"{observation['unit']}"
                )

            print("Reason:", result["reason"])

            print(
                "Reference pages:",
                [
                    citation["reference_page"]
                    for citation in result["citations"]
                ],
            )

        all_results.extend(results)

    print("\n--- Assessability Distribution ---")

    assessability_counts = Counter(
        result["assessability"]
        for result in all_results
    )

    for state, count in assessability_counts.items():

        print(f"{state}: {count}")

    print("\n--- Verdict Distribution ---")

    verdict_counts = Counter(
        result["verdict"]
        for result in all_results
    )

    for verdict, count in verdict_counts.items():

        print(f"{verdict}: {count}")

    output = {
        "schema_version": "1.0",
        "skill": skill.get_metadata(),
        "video": evidence_retriever.get_video_metadata(),
        "assessment_count": len(all_results),
        "assessability_distribution": dict(
            assessability_counts
        ),
        "verdict_distribution": dict(
            verdict_counts
        ),
        "assessments": all_results,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            output,
            file,
            indent=2,
            allow_nan=False,
        )

    print("\nSaved:", OUTPUT_PATH)

    print("\nRules engine completed successfully.")


if __name__ == "__main__":
    main()