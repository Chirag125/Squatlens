import argparse
import json

from pathlib import Path

from agent.context_splitter import ContextSplitter
from agent.prompts import compact_context


def context_size(context):

    return len(
        json.dumps(
            compact_context(context),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--context",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    with args.context.open(
        "r",
        encoding="utf-8",
    ) as file:

        context = json.load(file)

    splitter = ContextSplitter()

    groups = splitter.split(context)

    original_size = context_size(context)

    total_size = 0
    largest_size = 0
    total_images = 0
    total_criteria = 0

    print("\n=== ORIGINAL CONTEXT ===")

    print(
        f"Compact size: "
        f"{original_size / 1024:.2f} KB"
    )

    print("\n=== GROUPED CONTEXTS ===")

    for group in groups:

        size = context_size(group)

        total_size += size

        largest_size = max(
            largest_size,
            size,
        )

        total_images += len(
            group["image_registry"]
        )

        total_criteria += len(
            group["criteria"]
        )

        print("\nGroup:", group["group_name"])

        print(
            "Criteria:",
            [
                criterion["criterion_id"]
                for criterion in group["criteria"]
            ],
        )

        print(
            "Images:",
            len(group["image_registry"]),
        )

        print(
            "Document chunks:",
            len(group["document_registry"]),
        )

        print(
            f"Compact size: {size / 1024:.2f} KB"
        )

    assert total_criteria == len(
        context["criteria"]
    )

    print("\n=== SUMMARY ===")

    print("Groups:", len(groups))

    print("Total criteria:", total_criteria)

    print(
        "Total image submissions:",
        total_images,
    )

    print(
        f"Largest group: "
        f"{largest_size / 1024:.2f} KB"
    )

    print(
        f"Peak text size reduction: "
        f"{(1 - largest_size / original_size) * 100:.2f}%"
    )

    print(
        f"Total grouped text size: "
        f"{total_size / 1024:.2f} KB"
    )

    print("\nContext splitting successful.")


if __name__ == "__main__":
    main()