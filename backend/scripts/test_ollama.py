
import os
import json
import time

from pathlib import Path

from dotenv import load_dotenv
from ollama import Client
from pydantic import BaseModel, ConfigDict, Field


BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent

load_dotenv(BACKEND_DIR / ".env")


class VisualObservation(BaseModel):

    model_config = ConfigDict(extra="forbid")

    description: str = Field(
        description="Concise description of the visible scene."
    )

    hip_visible: bool
    knee_visible: bool
    shoulder_visible: bool
    feet_visible: bool

    occluded_regions: list[str] = Field(
        description="Short names of obscured anatomical regions."
    )

    limitations: list[str] = Field(
        description="Short descriptions of visual limitations."
    )


def duration_seconds(duration):

    if duration is None:
        return None

    return round(duration / 1e9, 3)


def save_debug_output(response, statistics):

    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "ollama_debug"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_content = response.message.content or ""

    thinking = getattr(
        response.message,
        "thinking",
        None,
    )

    raw_path = output_dir / "raw_response.txt"

    raw_path.write_text(
        raw_content,
        encoding="utf-8",
    )

    debug_data = {
        "model": response.model,
        "done_reason": response.done_reason,
        "content": raw_content,
        "thinking": thinking,
        "statistics": statistics,
    }

    debug_path = output_dir / "diagnostics.json"

    debug_path.write_text(
        json.dumps(
            debug_data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n=== DEBUG FILES ===")
    print("Raw response:", raw_path)
    print("Diagnostics:", debug_path)

    return output_dir


def main():

    model = os.getenv(
        "OLLAMA_MODEL",
        "qwen3-vl:2b",
    )

    host = os.getenv(
        "OLLAMA_HOST",
        "http://localhost:11434",
    )

    num_ctx = int(
        os.getenv(
            "OLLAMA_NUM_CTX",
            "8192",
        )
    )

    num_predict = int(
        os.getenv(
            "OLLAMA_NUM_PREDICT",
            "2048",
        )
    )

    temperature = float(
        os.getenv(
            "OLLAMA_TEMPERATURE",
            "0",
        )
    )

    timeout = float(
        os.getenv(
            "OLLAMA_TIMEOUT",
            "600",
        )
    )

    image_path = (
        PROJECT_ROOT
        / "outputs"
        / "keyframes"
        / "frame_000059.jpg"
    )

    if not image_path.is_file():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    client = Client(
        host=host,
        timeout=timeout,
    )

    print("\n=== LOCAL MODEL CONFIGURATION ===")

    print("Model:", model)
    print("Host:", host)
    print("Image:", image_path.name)
    print("Context window:", num_ctx)
    print("Maximum output tokens:", num_predict)
    print("Temperature:", temperature)
    print("Timeout:", timeout)

    print(
        "Image size:",
        round(image_path.stat().st_size / 1024, 2),
        "KB",
    )

    system_prompt = """
You are a visual observation assistant.

Describe only what is clearly visible in the image.

Do not infer hidden anatomical landmarks.
Do not evaluate squat correctness.
Do not provide medical advice.

Return exactly one JSON object matching the supplied schema.

Keep all responses concise.
"""

    user_prompt = """
Inspect this squat image.

Identify whether the following anatomical regions
are clearly visible:

- Hip
- Knee
- Shoulder
- Feet

Return a concise JSON observation.

Requirements:

- Limit the description to 40 words.
- Use short phrases for occluded regions.
- Use short phrases for limitations.
- Use no more than 4 items in each list.
- Use an empty list if there are no applicable items.
- Do not repeat observations.
- Do not include markdown or code fences.
- Stop after completing the JSON object.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt.strip(),
        },
        {
            "role": "user",
            "content": user_prompt.strip(),
            "images": [
                str(image_path)
            ],
        },
    ]

    print("\nRunning local multimodal inference...")

    start = time.perf_counter()

    response = client.chat(
        model=model,

        messages=messages,

        format=VisualObservation.model_json_schema(),

        options={
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "repeat_penalty": 1.1,
        },

        think=False,

        keep_alive="10m",

        stream=False,
    )

    elapsed = time.perf_counter() - start

    generation_throughput = None

    if (
        response.eval_count
        and response.eval_duration
    ):

        generation_throughput = round(
            response.eval_count
            / (response.eval_duration / 1e9),
            2,
        )

    prompt_throughput = None

    if (
        response.prompt_eval_count
        and response.prompt_eval_duration
    ):

        prompt_throughput = round(
            response.prompt_eval_count
            / (response.prompt_eval_duration / 1e9),
            2,
        )

    statistics = {
        "model": model,

        "num_ctx": num_ctx,

        "num_predict": num_predict,

        "temperature": temperature,

        "wall_clock_seconds": round(
            elapsed,
            3,
        ),

        "input_tokens": (
            response.prompt_eval_count
        ),

        "output_tokens": (
            response.eval_count
        ),

        "total_duration_seconds": duration_seconds(
            response.total_duration
        ),

        "model_loading_seconds": duration_seconds(
            response.load_duration
        ),

        "prompt_processing_seconds": duration_seconds(
            response.prompt_eval_duration
        ),

        "generation_seconds": duration_seconds(
            response.eval_duration
        ),

        "prompt_tokens_per_second": (
            prompt_throughput
        ),

        "generation_tokens_per_second": (
            generation_throughput
        ),

        "done_reason": response.done_reason,
    }

    print("\n=== RAW MODEL DIAGNOSTICS ===")

    print(
        json.dumps(
            statistics,
            indent=2,
        )
    )

    print("\n=== RAW MODEL RESPONSE ===")

    print(response.message.content)

    thinking = getattr(
        response.message,
        "thinking",
        None,
    )

    if thinking:

        print("\n=== THINKING OUTPUT ===")
        print(thinking)

    # Save diagnostics before validating the response.
    # This ensures failed generations can be inspected.

    output_dir = save_debug_output(
        response,
        statistics,
    )

    if response.done_reason == "length":

        print(
            "\nWARNING: Generation reached "
            "the configured length limit."
        )

        raise RuntimeError(
            "Output token limit reached. "
            "Inspect the saved diagnostics before "
            "increasing the generation budget."
        )

    if not response.message.content:

        raise RuntimeError(
            "Ollama returned empty content."
        )

    try:

        observation = (
            VisualObservation.model_validate_json(
                response.message.content
            )
        )

    except Exception as error:

        print("\n=== VALIDATION FAILED ===")
        print(error)

        raise

    print("\n=== STRUCTURED VISUAL OBSERVATION ===")

    print(
        observation.model_dump_json(
            indent=2
        )
    )

    result = {
        "status": "validated",

        "model": model,

        "image": image_path.name,

        "observation": observation.model_dump(
            mode="json"
        ),

        "statistics": statistics,
    }

    result_path = (
        output_dir
        / "visual_observation.json"
    )

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n=== FINAL RESULT ===")

    print("Structured output validation: PASSED")
    print("Result saved to:", result_path)

    print(
        "\nNote: Schema validation does not "
        "establish visual observation accuracy."
    )


if __name__ == "__main__":
    main()
