
import json
import time

from pathlib import Path

from ollama import Client
from pydantic import BaseModel
from typing import Literal

from config import OUTPUT_DIR


MODEL = "qwen3-vl:2b-instruct"

JOB_ID = "16d583e62e7140f78877a0c2d709c5d4"

JOB_DIR = OUTPUT_DIR / "jobs" / JOB_ID

KEYFRAME_DIR = JOB_DIR / "keyframes"

MANIFEST_PATH = KEYFRAME_DIR / "manifest.json"

TEST_FRAMES = [57, 59, 180]


class VisualResult(BaseModel):

    hip_crease_visibility: Literal[
        "clear",
        "partial",
        "occluded",
        "uncertain",
    ]

    knee_top_visibility: Literal[
        "clear",
        "partial",
        "occluded",
        "uncertain",
    ]

    depth_relation: Literal[
        "below",
        "at_or_above",
        "uncertain",
    ]

    heel_contact: Literal[
        "appears_planted",
        "appears_lifted",
        "uncertain",
    ]

    observation: str


SYSTEM_PROMPT = """
You are a visual evidence extractor.

Inspect only the supplied image.

Do not assume correct squat technique.
Do not infer hidden anatomical landmarks.
If evidence is ambiguous, return uncertain.

Return only the requested JSON object.
Keep the observation under 30 words.
"""


USER_PROMPT = """
Inspect this squat image.

1. Is the hip crease visible?
2. Is the top of the kneecap visible?
3. If both are clear, is the hip crease
   below the top of the kneecap?
4. Does the visible heel appear planted
   or lifted?

Return uncertain when the image does
not support a reliable observation.
"""


def main():

    client = Client(
        host="http://localhost:11434",
        timeout=120,
    )

    manifest = json.loads(
        MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )

    images = {
        item["frame_id"]: item
        for item in manifest["images"]
    }

    results = []

    for frame_id in TEST_FRAMES:

        print("\n" + "=" * 50)
        print("Frame:", frame_id)
        print("=" * 50)

        image_info = images[frame_id]

        image_path = Path(
            image_info["image_path"]
        )

        if not image_path.is_absolute():

            image_path = (
                KEYFRAME_DIR / image_path
            )

        if not image_path.is_file():

            raise FileNotFoundError(
                image_path
            )

        start = time.perf_counter()

        try:

            response = client.chat(
                model=MODEL,

                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": USER_PROMPT,
                        "images": [
                            image_path.read_bytes()
                        ],
                    },
                ],

                format=VisualResult.model_json_schema(),

                stream=False,

                options={
                    "temperature": 0,
                    "num_ctx": 4096,
                    "num_predict": 512,
                    "repeat_penalty": 1.1,
                },
            )

            elapsed = (
                time.perf_counter() - start
            )

            content = (
                response.message.content or ""
            )

            thinking = (
                getattr(
                    response.message,
                    "thinking",
                    "",
                ) or ""
            )

            statistics = {
                "frame_id": frame_id,
                "elapsed_seconds": round(
                    elapsed, 3
                ),
                "input_tokens": (
                    response.prompt_eval_count
                ),
                "output_tokens": (
                    response.eval_count
                ),
                "done_reason": (
                    response.done_reason
                ),
                "thinking_characters": len(
                    thinking
                ),
                "content_characters": len(
                    content
                ),
            }

            print(
                json.dumps(
                    statistics,
                    indent=2,
                )
            )

            print("\nRaw response:")
            print(content)

            try:

                parsed = (
                    VisualResult.model_validate_json(
                        content
                    )
                )

                valid = (
                    response.done_reason != "length"
                )

                print(
                    "\nValidation:",
                    "PASSED" if valid else "FAILED",
                )

                results.append({
                    "statistics": statistics,
                    "valid": valid,
                    "observation": (
                        parsed.model_dump()
                    ),
                })

            except Exception as exc:

                print(
                    "Validation FAILED:",
                    exc,
                )

                results.append({
                    "statistics": statistics,
                    "valid": False,
                    "error": str(exc),
                    "content": content,
                })

        except Exception as exc:

            print("Inference FAILED:", exc)

            results.append({
                "frame_id": frame_id,
                "valid": False,
                "error": str(exc),
                "elapsed_seconds": round(
                    time.perf_counter() - start,
                    3,
                ),
            })

    successful = sum(
        result["valid"]
        for result in results
    )

    print("\n=== FINAL BENCHMARK ===")

    print("Model:", MODEL)
    print("Requests:", len(results))
    print("Successful:", successful)
    print("Failed:", len(results) - successful)

    output_path = (
        JOB_DIR / "vlm_instruct_benchmark.json"
    )

    output_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("Saved to:", output_path)


if __name__ == "__main__":
    main()
