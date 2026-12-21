
import os
import time

from pathlib import Path

from dotenv import load_dotenv

from agent.visual_observer import VisualObserver
from agent.assessment_builder import AssessmentBuilder
from agent.grounded_reasoner import GroundedReasoner
from agent.validator import AssessmentValidator


BACKEND_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BACKEND_DIR / ".env")


class MultimodalAssessor:

    def __init__(self, model=None):

        self.model = (
            model
            or os.getenv("OLLAMA_MODEL")
            or "qwen3-vl:2b-instruct"
        )

        self.provider = os.getenv(
            "LLM_PROVIDER",
            "ollama",
        )

        if self.provider != "ollama":

            raise ValueError(
                "Current assessment supports Ollama."
            )

        self.visual_enabled = (
            os.getenv(
                "VISUAL_ENABLED",
                "true",
            ).lower()
            in {"true", "1", "yes"}
        )

        self.reasoning_enabled = (
            os.getenv(
                "REASONING_ENABLED",
                "true",
            ).lower()
            in {"true", "1", "yes"}
        )

        self.builder = AssessmentBuilder()

        self.observer = None

        self.reasoner = None

        if self.visual_enabled:

            self.observer = VisualObserver(
                model=self.model
            )

        if self.reasoning_enabled:

            self.reasoner = GroundedReasoner(
                model=(
                    os.getenv("REASONING_MODEL")
                    or self.model
                )
            )

    @staticmethod
    def _empty_visual_output():

        return {
            "observations": [],
            "failures": [],
            "statistics": {
                "selected_frames": 0,
                "successful_frames": 0,
                "failed_frames": 0,
                "inference_seconds": 0.0,
                "input_tokens": 0,
                "output_tokens": 0,
            },
        }

    @staticmethod
    def _empty_reasoning_output():

        return {
            "interpretations": [],
            "failures": [],
            "skipped": [],
            "statistics": {
                "model": None,
                "eligible_criteria": 0,
                "skipped_criteria": 0,
                "requests": 0,
                "successful_requests": 0,
                "failed_requests": 0,
                "successful_criteria": 0,
                "unique_document_chunks_submitted": 0,
                "document_chunk_references_submitted": 0,
                "inference_seconds": 0.0,
                "input_tokens": 0,
                "output_tokens": 0,
                "batches": [],
            },
        }

    def assess(
        self,
        context,
        image_dir,
        include_images=True,
        include_reasoning=None,
    ):

        total_start = time.perf_counter()

        preparation_start = time.perf_counter()

        use_visual = (
            include_images
            and self.visual_enabled
            and self.observer is not None
        )

        # Preserve existing text-only benchmark behavior.
        # Explicit include_reasoning=True enables
        # text reasoning without visual inference.

        if include_reasoning is None:

            include_reasoning = include_images

        use_reasoning = (
            include_reasoning
            and self.reasoning_enabled
            and self.reasoner is not None
        )

        visual_output = self._empty_visual_output()

        reasoning_output = self._empty_reasoning_output()

        preparation_seconds = (
            time.perf_counter() - preparation_start
        )

        print("\n=== GROUNDED ASSESSMENT ===")

        print("Model:", self.model)

        print("Repetition:", context["rep_id"])

        print("Criteria:", len(context["criteria"]))

        print("Visual inference enabled:", use_visual)

        print("Grounded reasoning enabled:", use_reasoning)

        # ---------------------------------------------
        # Stage 1: Visual observations
        # ---------------------------------------------

        if use_visual:

            visual_output = self.observer.observe(
                context=context,
                image_dir=image_dir,
                include_images=True,
            )

        # ---------------------------------------------
        # Stage 2: Baseline assessment
        # ---------------------------------------------

        build_start = time.perf_counter()

        baseline = self.builder.build(
            context=context,
            visual_output=visual_output,
            include_images=use_visual,
        )

        build_seconds = (
            time.perf_counter() - build_start
        )

        fallback_used = bool(
            visual_output["failures"]
        )

        validation_seconds = 0.0

        validation_start = time.perf_counter()

        validator = AssessmentValidator(
            context,
            include_images=use_visual,
        )

        validation = validator.validate(baseline)

        # Validate baseline before reasoning.

        if not validation["valid"]:

            print(
                "Baseline visual assessment failed validation."
            )

            print(validation["issues"])

            fallback_used = True

            baseline = self.builder.build(
                context=context,
                visual_output=None,
                include_images=False,
            )

            baseline["limitations"].append(
                "Visual-enhanced assessment failed "
                "validation. Deterministic fallback used."
            )

            validator = AssessmentValidator(
                context,
                include_images=False,
            )

            validation = validator.validate(baseline)

            if not validation["valid"]:

                raise RuntimeError(
                    "Deterministic fallback failed validation: "
                    f"{validation['issues']}"
                )

        validation_seconds += (
            time.perf_counter() - validation_start
        )

        assessment = baseline

        reasoning_applied = False

        # ---------------------------------------------
        # Stage 3: Grounded reasoning
        # ---------------------------------------------

        if use_reasoning:

            debug_dir = (
                Path(image_dir).resolve().parent
                / "reasoning"
            )

            reasoning_start = time.perf_counter()

            try:

                reasoning_output = self.reasoner.reason(
                    context=context,
                    assessment=baseline,
                    debug_dir=debug_dir,
                )

                if reasoning_output["failures"]:

                    fallback_used = True

                candidate = self.reasoner.merge(
                    assessment=baseline,
                    reasoning_output=reasoning_output,
                )

                # -------------------------------------
                # Stage 4: Final validation
                # -------------------------------------

                validation_start = time.perf_counter()

                try:

                    final_validation = validator.validate(
                        candidate
                    )

                finally:

                    validation_seconds += (
                        time.perf_counter()
                        - validation_start
                    )

                if not final_validation["valid"]:

                    raise RuntimeError(
                        "Grounded assessment failed validation: "
                        f"{final_validation['issues']}"
                    )

                assessment = candidate

                reasoning_applied = bool(
                    reasoning_output["interpretations"]
                )

            except Exception as error:

                fallback_used = True

                assessment = baseline

                reasoning_output["failures"].append({
                    "criterion_ids": [],
                    "error": str(error),
                    "elapsed_seconds": (
                        time.perf_counter()
                        - reasoning_start
                    ),
                })

                assessment["limitations"].append(
                    "Grounded reasoning could not be applied. "
                    "Baseline assessment retained."
                )

                print(
                    "Grounded reasoning fallback:",
                    error,
                )

        # ---------------------------------------------
        # Stage 5: Statistics
        # ---------------------------------------------

        visual_statistics = visual_output[
            "statistics"
        ]

        reasoning_statistics = reasoning_output[
            "statistics"
        ]

        input_tokens = (
            visual_statistics["input_tokens"]
            + reasoning_statistics["input_tokens"]
        )

        output_tokens = (
            visual_statistics["output_tokens"]
            + reasoning_statistics["output_tokens"]
        )

        inference_seconds = (
            visual_statistics["inference_seconds"]
            + reasoning_statistics["inference_seconds"]
        )

        total_seconds = (
            time.perf_counter() - total_start
        )

        statistics = {
            "provider": "ollama",
            "model": self.model,
            "architecture": "selective_visual_grounded",
            "rep_id": context["rep_id"],
            "retrieval_mode": context[
                "retrieval_configuration"
            ]["mode"],

            "images_included": use_visual,

            "image_count": visual_statistics[
                "selected_frames"
            ],

            "total_image_submissions": visual_statistics[
                "selected_frames"
            ],

            "successful_visual_requests": visual_statistics[
                "successful_frames"
            ],

            "failed_visual_requests": visual_statistics[
                "failed_frames"
            ],

            "document_chunk_count": len(
                context["document_registry"]
            ),

            # Visual requests still receive images only.
            "document_chunks_sent_to_vlm": 0,

            # Actual passages sent to text reasoning.
            "document_chunks_sent_to_reasoner": (
                reasoning_statistics[
                    "unique_document_chunks_submitted"
                ]
            ),

            "criteria_count": len(context["criteria"]),

            "group_count": reasoning_statistics[
                "requests"
            ],

            "preparation_seconds": preparation_seconds,

            "inference_seconds": inference_seconds,

            "visual_inference_seconds": visual_statistics[
                "inference_seconds"
            ],

            "reasoning_inference_seconds": (
                reasoning_statistics["inference_seconds"]
            ),

            "assessment_build_seconds": build_seconds,

            "validation_seconds": validation_seconds,

            "total_seconds": total_seconds,

            "input_tokens": input_tokens,

            "output_tokens": output_tokens,

            "total_tokens": input_tokens + output_tokens,

            "fallback_used": fallback_used,

            "groups": reasoning_statistics["batches"],

            "visual_observations": visual_output[
                "observations"
            ],

            "visual_failures": visual_output[
                "failures"
            ],

            "reasoning_enabled": use_reasoning,

            "reasoning_applied": reasoning_applied,

            "reasoning_statistics": reasoning_statistics,

            "reasoning_interpretations": reasoning_output[
                "interpretations"
            ],

            "reasoning_failures": reasoning_output[
                "failures"
            ],

            "reasoning_skipped": reasoning_output[
                "skipped"
            ],

            "usage": None,
        }

        print("\n=== ASSESSMENT COMPLETE ===")

        print(
            "Visual requests:",
            visual_statistics["selected_frames"],
        )

        print(
            "Successful visual requests:",
            visual_statistics["successful_frames"],
        )

        print(
            "Failed visual requests:",
            visual_statistics["failed_frames"],
        )

        print(
            "Reasoning requests:",
            reasoning_statistics["requests"],
        )

        print(
            "Successful reasoning requests:",
            reasoning_statistics["successful_requests"],
        )

        print(
            "Grounded criteria:",
            reasoning_statistics["successful_criteria"],
        )

        print(
            "Document chunks sent to reasoner:",
            statistics["document_chunks_sent_to_reasoner"],
        )

        print(
            "Inference seconds:",
            round(inference_seconds, 3),
        )

        print(
            "Validation seconds:",
            round(validation_seconds, 3),
        )

        print(
            "Total seconds:",
            round(total_seconds, 3),
        )

        print("Fallback used:", fallback_used)

        return {
            "assessment": assessment,
            "statistics": statistics,
        }
