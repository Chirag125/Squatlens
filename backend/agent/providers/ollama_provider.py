
import os
import json
import time

from pathlib import Path

from ollama import Client

from agent.schemas import RepetitionAssessment
from agent.prompts import (
    SYSTEM_PROMPT,
    compact_context,
)


BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent


class OllamaProvider:

    def __init__(self, model=None):

        self.model = (
            model
            or os.getenv("OLLAMA_MODEL")
            or "qwen3-vl:2b"
        )

        self.host = os.getenv(
            "OLLAMA_HOST",
            "http://localhost:11434",
        )

        self.num_ctx = int(
            os.getenv("OLLAMA_NUM_CTX", "8192")
        )

        self.num_predict = int(
            os.getenv("OLLAMA_NUM_PREDICT", "4096")
        )

        self.temperature = float(
            os.getenv("OLLAMA_TEMPERATURE", "0")
        )

        self.timeout = float(
            os.getenv("OLLAMA_TIMEOUT", "600")
        )

        self.debug_dir = (
            PROJECT_ROOT
            / "outputs"
            / "ollama_debug"
            / "assessments"
        )

        self.debug_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.client = Client(
            host=self.host,
            timeout=self.timeout,
        )

    @staticmethod
    def _seconds(duration):

        if duration is None:
            return None

        return duration / 1e9

    def build_messages(
        self,
        context,
        image_dir,
        include_images=True,
    ):

        image_dir = Path(image_dir).resolve()

        compact = compact_context(context)

        images = []
        image_labels = []

        if include_images:

            registry = sorted(
                context["image_registry"],
                key=lambda item: item["frame_id"],
            )

            for index, image in enumerate(
                registry,
                start=1,
            ):

                image_path = (
                    image_dir
                    / image["image_path"]
                ).resolve()

                if not image_path.is_relative_to(
                    image_dir
                ):

                    raise ValueError(
                        f"Invalid image path: {image_path}"
                    )

                if not image_path.is_file():

                    raise FileNotFoundError(
                        image_path
                    )

                images.append(str(image_path))

                image_labels.append({
                    "image_number": index,
                    "frame_id": image["frame_id"],
                    "timestamp_ms": image["timestamp_ms"],
                    "phases": image["phases"],
                })

        else:

            compact["image_registry"] = []

            for criterion in compact["criteria"]:

                criterion["visual_frame_ids"] = []

        compact["images_supplied"] = bool(images)

        compact["image_order"] = image_labels

        criterion_ids = [
            criterion["criterion_id"]
            for criterion in context["criteria"]
        ]

        group_prompt = f"""
CURRENT GROUP INSTRUCTIONS

Assess only these criteria:

{", ".join(criterion_ids)}

Return exactly {len(criterion_ids)} findings.

Use only the supplied evidence.

The attached images are ordered according
to the image_order field.

Keep visual observations and explanations
under 40 words each.

Keep feedback under 30 words.

Use short uncertainty statements.

Do not repeat the source passages.

Do not invent measurements, frame IDs,
chunk IDs or anatomical observations.

When evidence is insufficient, use cannot_assess.

Return exactly one JSON object matching
the supplied schema.

Stop after completing the JSON object.
"""

        user_content = (
            "Assess the following repetition evidence.\n\n"
            + json.dumps(
                compact,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
        )

        user_message = {
            "role": "user",
            "content": user_content,
        }

        if images:

            user_message["images"] = images

        messages = [
            {
                "role": "system",
                "content": (
                    SYSTEM_PROMPT
                    + "\n"
                    + group_prompt
                ),
            },
            user_message,
        ]

        return messages

    def _save_diagnostics(
        self,
        context,
        response,
        statistics,
    ):

        rep_id = context["rep_id"]

        group_name = context.get(
            "group_name",
            "full",
        )

        prefix = (
            f"rep_{rep_id:03d}_{group_name}"
        )

        raw_content = (
            response.message.content or ""
        )

        thinking = getattr(
            response.message,
            "thinking",
            None,
        )

        diagnostics = {
            "rep_id": rep_id,
            "group_name": group_name,
            "model": self.model,
            "done_reason": response.done_reason,
            "content": raw_content,
            "thinking": thinking,
            "statistics": statistics,
        }

        debug_path = (
            self.debug_dir
            / f"{prefix}_diagnostics.json"
        )

        debug_path.write_text(
            json.dumps(
                diagnostics,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print("\nDiagnostics saved to:")
        print(debug_path)

        return debug_path

    def assess(
        self,
        context,
        image_dir,
        include_images=True,
    ):

        preparation_start = time.perf_counter()

        messages = self.build_messages(
            context=context,
            image_dir=image_dir,
            include_images=include_images,
        )

        preparation_seconds = (
            time.perf_counter()
            - preparation_start
        )

        image_count = len(
            messages[-1].get("images", [])
        )

        print("\n=== GROUP INFERENCE ===")

        print(
            "Group:",
            context.get("group_name", "full"),
        )

        print("Model:", self.model)
        print("Context window:", self.num_ctx)
        print("Output budget:", self.num_predict)
        print("Images:", image_count)

        inference_start = time.perf_counter()

        response = self.client.chat(
            model=self.model,

            messages=messages,

            format=(
                RepetitionAssessment
                .model_json_schema()
            ),

            options={
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
                "repeat_penalty": 1.1,
            },

            think=False,

            keep_alive="10m",

            stream=False,
        )

        inference_seconds = (
            time.perf_counter()
            - inference_start
        )

        generation_throughput = None

        if (
            response.eval_count
            and response.eval_duration
        ):

            generation_throughput = (
                response.eval_count
                / (response.eval_duration / 1e9)
            )

        prompt_throughput = None

        if (
            response.prompt_eval_count
            and response.prompt_eval_duration
        ):

            prompt_throughput = (
                response.prompt_eval_count
                / (
                    response.prompt_eval_duration
                    / 1e9
                )
            )

        content = (
            response.message.content or ""
        )

        thinking = (
            getattr(
                response.message,
                "thinking",
                None,
            )
            or ""
        )

        statistics = {
            "provider": "ollama",

            "model": self.model,

            "group_name": context.get(
                "group_name",
                "full",
            ),

            "criteria_count": len(
                context["criteria"]
            ),

            "image_count": image_count,

            "document_chunk_count": len(
                context["document_registry"]
            ),

            "preparation_seconds": (
                preparation_seconds
            ),

            "inference_seconds": (
                inference_seconds
            ),

            "input_tokens": (
                response.prompt_eval_count
            ),

            "output_tokens": (
                response.eval_count
            ),

            "model_load_seconds": self._seconds(
                response.load_duration
            ),

            "prompt_processing_seconds": self._seconds(
                response.prompt_eval_duration
            ),

            "generation_seconds": self._seconds(
                response.eval_duration
            ),

            "generation_tokens_per_second": (
                generation_throughput
            ),

            "prompt_tokens_per_second": (
                prompt_throughput
            ),

            "num_ctx": self.num_ctx,

            "num_predict": self.num_predict,

            "content_characters": len(content),

            "thinking_characters": len(thinking),

            "done_reason": response.done_reason,
        }

        print("\n=== INFERENCE DIAGNOSTICS ===")

        print(
            json.dumps(
                statistics,
                indent=2,
            )
        )

        debug_path = self._save_diagnostics(
            context=context,
            response=response,
            statistics=statistics,
        )

        # Inspect termination before checking content.

        if response.done_reason == "length":

            raise RuntimeError(
                "Generation length limit reached. "
                f"Input tokens: "
                f"{response.prompt_eval_count}; "
                f"Generated tokens: "
                f"{response.eval_count}. "
                f"Diagnostics: {debug_path}"
            )

        if not content.strip():

            raise RuntimeError(
                "Ollama returned empty final content. "
                f"Done reason: {response.done_reason}; "
                f"Thinking characters: {len(thinking)}. "
                f"Diagnostics: {debug_path}"
            )

        try:

            assessment = (
                RepetitionAssessment
                .model_validate_json(content)
            )

        except Exception as error:

            print("\n=== INVALID MODEL RESPONSE ===")
            print(content)

            raise RuntimeError(
                "Model output failed schema validation. "
                f"Diagnostics: {debug_path}"
            ) from error

        print("\nGroup schema validation: PASSED")

        return {
            "assessment": assessment.model_dump(
                mode="json"
            ),

            "statistics": statistics,
        }
