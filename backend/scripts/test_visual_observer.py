
import argparse
import json

from pathlib import Path

from dotenv import load_dotenv

from agent.visual_observer import VisualObserver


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
        "--model",
        default=None,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    context = json.loads(
        args.context.read_text(
            encoding="utf-8"
        )
    )

    observer = VisualObserver(
        model=args.model
    )

    frames = observer.select_frames(
        context
    )

    print("\n=== SELECTIVE FRAME SELECTION ===")

    print("Repetition:", context["rep_id"])

    print(
        "Original unique images:",
        len(context["image_registry"]),
    )

    print(
        "Selected images:",
        len(frames),
    )

    for frame in frames:

        print(
            "\nFrame:",
            frame["frame_id"],
        )

        print(
            "Timestamp:",
            frame["timestamp_ms"],
        )

        print(
            "Criteria:",
            frame["criterion_ids"],
        )

        print(
            "Image:",
            frame["image_path"],
        )

    if args.dry_run:

        print(
            "\nDry run completed. "
            "No model inference performed."
        )

        return

    result = observer.observe(
        context=context,
        image_dir=args.images,
        include_images=True,
    )

    print("\n=== VISUAL OBSERVATIONS ===")

    print(
        json.dumps(
            result["observations"],
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n=== STATISTICS ===")

    print(
        json.dumps(
            result["statistics"],
            indent=2,
        )
    )

    print("\n=== FAILURES ===")

    print(
        json.dumps(
            result["failures"],
            indent=2,
        )
    )

    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "visual_observations"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / (
            f"rep_{context['rep_id']:03d}_"
            "observations.json"
        )
    )

    output_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nSaved:", output_path)

    if (
        not frames
        or result["failures"]
        or len(result["observations"]) != len(frames)
    ):

        raise SystemExit(1)

    print("\nVisual observer test: PASSED")


if __name__ == "__main__":
    main()
