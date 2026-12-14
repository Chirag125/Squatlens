import json
import time
import argparse
from pathlib import Path

from agent.context_builder import ContextBuilder


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "contexts"
)


def validate_context(context):

    criteria = context["criteria"]

    image_ids = {
        image["frame_id"]
        for image in context["image_registry"]
    }

    chunk_ids = {
        chunk["chunk_id"]
        for chunk in context["document_registry"]
    }

    assert len(criteria) == (
        context["skill"]["criteria_count"]
    )

    assert len(image_ids) == len(
        context["image_registry"]
    )

    assert len(chunk_ids) == len(
        context["document_registry"]
    )

    criterion_ids = {
        criterion["criterion_id"]
        for criterion in criteria
    }

    assert len(criterion_ids) == len(criteria)

    for criterion in criteria:

        assert criterion["rep_id"] == context["rep_id"]

        assert (
            criterion["deterministic_assessment"]["rep_id"]
            == context["rep_id"]
        )

        assert (
            criterion["deterministic_assessment"][
                "criterion_id"
            ]
            == criterion["criterion_id"]
        )

        for frame_id in (
            criterion["visual_evidence"]["frame_ids"]
        ):

            assert frame_id in image_ids, (
                f"Unknown frame: {frame_id}"
            )

        for reference in (
            criterion["document_evidence"][
                "chunk_references"
            ]
        ):

            assert reference["chunk_id"] in chunk_ids

    return True


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "none",
            "structured",
            "semantic",
            "hybrid",
        ],
        default="hybrid",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n--- Initializing Context Builder ---")

    start = time.perf_counter()

    builder = ContextBuilder(
        retrieval_mode=args.mode,
        top_k=args.top_k,
    )

    initialization_time = (
        time.perf_counter() - start
    )

    print("Retrieval mode:", args.mode)

    print("Top K:", args.top_k)

    print(
        "Initialization time:",
        round(initialization_time, 3),
        "seconds",
    )

    print("\n--- Building Contexts ---")

    start = time.perf_counter()

    contexts = builder.build_all_contexts()

    context_build_time = (
        time.perf_counter() - start
    )

    for context in contexts:

        rep_id = context["rep_id"]

        print("\n" + "=" * 65)

        print(f"REPETITION {rep_id}")

        print("=" * 65)

        stats = context["context_statistics"]

        for key, value in stats.items():

            print(f"{key:30s}: {value}")

        print("\n--- Criterion Contexts ---")

        for criterion in context["criteria"]:

            criterion_id = criterion["criterion_id"]

            frame_ids = (
                criterion["visual_evidence"]["frame_ids"]
            )

            document_references = (
                criterion["document_evidence"][
                    "chunk_references"
                ]
            )

            assessability = (
                criterion["deterministic_assessment"][
                    "assessability"
                ]
            )

            print(f"\nCriterion: {criterion_id}")

            print(
                "  Assessability:",
                assessability,
            )

            print(
                "  Visual frames:",
                frame_ids,
            )

            print(
                "  Document chunks:",
                [
                    reference["chunk_id"]

                    for reference in document_references
                ],
            )

        validate_context(context)

        output_path = (
            OUTPUT_DIR
            / f"rep_{rep_id:03d}_{args.mode}.json"
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                context,
                file,
                indent=2,
                allow_nan=False,
            )

        print("\nContext validation: PASSED")

        print("Saved:", output_path)

        print(
            "Context JSON size:",
            round(
                output_path.stat().st_size / 1024,
                2,
            ),
            "KB",
        )

    print("\n--- Final Summary ---")

    print(
        "Repetition contexts:",
        len(contexts),
    )

    print(
        "Total unique images across repetitions:",
        len({
            image["frame_id"]

            for context in contexts

            for image in context["image_registry"]
        }),
    )

    print(
        "Cached criteria:",
        len(builder.document_cache),
    )

    print(
        "Context building time:",
        round(context_build_time, 3),
        "seconds",
    )

    print(
        "Total time:",
        round(
            initialization_time
            + context_build_time,
            3,
        ),
        "seconds",
    )

    print(
        "\nAll contexts built successfully."
    )


if __name__ == "__main__":

    main()