import argparse
import json

from pathlib import Path

from agent.prompts import (
    SYSTEM_PROMPT,
    compact_context,
    build_multimodal_input,
)

from agent.schemas import RepetitionAssessment


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--context",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--images",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--text-only",
        action="store_true",
    )

    args = parser.parse_args()

    with args.context.open(
        "r",
        encoding="utf-8",
    ) as file:
        context = json.load(file)

    compact = compact_context(context)

    original_json = json.dumps(
        context,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    compact_json = json.dumps(
        compact,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    original_size = len(
        original_json.encode("utf-8")
    )

    compact_size = len(
        compact_json.encode("utf-8")
    )

    reduction = (
        1 - compact_size / original_size
    ) * 100

    content = build_multimodal_input(
        context=context,
        image_dir=args.images,
        include_images=not args.text_only,
    )

    text_blocks = [
        item
        for item in content
        if item["type"] == "input_text"
    ]

    image_blocks = [
        item
        for item in content
        if item["type"] == "input_image"
    ]

    print("\n=== CONTEXT STATISTICS ===")

    print("Repetition:", context["rep_id"])
    print("Criteria:", len(compact["criteria"]))

    print(
        "Document chunks:",
        len(compact["document_registry"]),
    )

    print(
        "Unique keyframes:",
        len(compact["image_registry"]),
    )

    print(
        f"Original context: "
        f"{original_size / 1024:.2f} KB"
    )

    print(
        f"Compact context: "
        f"{compact_size / 1024:.2f} KB"
    )

    print(
        f"Context reduction: {reduction:.2f}%"
    )

    print("\n=== MULTIMODAL INPUT ===")

    print("Text blocks:", len(text_blocks))
    print("Image blocks:", len(image_blocks))
    print("Total blocks:", len(content))

    print(
        "System prompt characters:",
        len(SYSTEM_PROMPT),
    )

    print("\n=== IMAGE LABELS ===")

    for item in text_blocks[1:]:
        print(item["text"])

    output_dir = (
        args.context.parent / "prompt_debug"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with (
        output_dir / "compact_context.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            compact,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    with (
        output_dir / "system_prompt.txt"
    ).open("w", encoding="utf-8") as file:

        file.write(SYSTEM_PROMPT)

    with (
        output_dir / "response_schema.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            RepetitionAssessment.model_json_schema(),
            file,
            indent=2,
        )

    print("\nSaved debug files:", output_dir)

    print("\nPrompt construction successful.")
    print("No LLM API calls were made.")


if __name__ == "__main__":
    main()



