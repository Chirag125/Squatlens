from collections import Counter
from agent.skill_loader import SkillLoader


def main():
    loader = SkillLoader()

    print("\n--- Skill Metadata ---")
    print(loader.get_metadata())

    criteria = loader.get_all_criteria()

    print("\n--- Available Criteria ---")

    for criterion in criteria:
        print(
            criterion["id"],
            criterion["assessment_mode"]
        )

    print("\n--- Assessment Modes ---")

    modes = Counter(
        criterion["assessment_mode"]
        for criterion in criteria
    )

    for mode, count in modes.items():
        print(f"{mode}: {count}")

    print("\n--- Criterion Retrieval ---")

    criterion = loader.get_criterion("squat_depth")

    print("Standard:", criterion["standard"])
    print("Evidence:", criterion["evidence"])
    print("Limitation:", criterion["limitation"])

    print("\n--- Citations ---")

    for citation in loader.get_citations("squat_depth"):
        print(citation)

    print("\nSkill loaded successfully.")


if __name__ == "__main__":
    main()