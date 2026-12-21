
import argparse
import json

from pathlib import Path

from dotenv import load_dotenv

from agent.context_splitter import ContextSplitter
from agent.providers.ollama_provider import (
    OllamaProvider,
)
from agent.validator import AssessmentValidator


BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent

load_dotenv(BACKEND_DIR / ".env")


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
        "--group",
        default="anatomical",
    )

    parser.add_argument(
        "--text-only",
        action="store_true",
    )

    parser.add_argument(
        "--model",
        default=None,
    )

    args = parser.parse_args()

    context = json.loads(
        args.context.read_text(
            encoding="utf-8"
        )
    )

    splitter = ContextSplitter()

    groups = splitter.split(context)

    group_map = {
        group["group_name"]: group
        for group in groups
    }

    if args.group not in group_map:

        raise ValueError(
            f"Unknown group: {args.group}. "
            f"Available: {list(group_map)}"
        )

    group_context = group_map[args.group]

    include_images = not args.text_only

    print("\n=== ISOLATED GROUP TEST ===")

    print("Group:", args.group)

    print(
        "Criteria:",
        [
            criterion["criterion_id"]
            for criterion
            in group_context["criteria"]
        ],
    )

    print(
        "Images:",
        len(group_context["image_registry"])
        if include_images
        else 0,
    )

    provider = OllamaProvider(
        model=args.model,
    )

    result = provider.assess(
        context=group_context,
        image_dir=args.images,
        include_images=include_images,
    )

    validator = AssessmentValidator(
        group_context,
        include_images=include_images,
    )

    validation = validator.validate(
        result["assessment"]
    )

    print("\n=== MODEL ASSESSMENT ===")

    print(
        json.dumps(
            result["assessment"],
            indent=2,
            ensure_ascii=False,
        )
    )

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

    output = {
        "group": args.group,

        "images_included": include_images,

        "status": (
            "validated"
            if validation["valid"]
            else "rejected"
        ),

        "assessment": result["assessment"],

        "statistics": result["statistics"],

        "validation": validation,
    }

    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "group_assessments"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    mode = (
        "multimodal"
        if include_images
        else "text_only"
    )

    output_path = (
        output_dir
        / (
            f"rep_{context['rep_id']:03d}_"
            f"{args.group}_{mode}.json"
        )
    )

    output_path.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nResult saved to:", output_path)

    if not validation["valid"]:

        raise SystemExit(1)


if __name__ == "__main__":
    main()
