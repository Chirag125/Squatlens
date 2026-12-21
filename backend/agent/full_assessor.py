import os
import time

from pathlib import Path
from collections import Counter

from dotenv import load_dotenv

from agent.schemas import RepetitionAssessment
from agent.context_splitter import ContextSplitter

from agent.providers.ollama_provider import (
    OllamaProvider,
)


BACKEND_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BACKEND_DIR / ".env")


class MultimodalAssessor:

    def __init__(self, model=None):

        provider_name = os.getenv(
            "LLM_PROVIDER",
            "ollama",
        )

        if provider_name != "ollama":
            raise ValueError(
                f"Unsupported provider: {provider_name}"
            )

        self.provider = OllamaProvider(
            model=model,
        )

        self.model = self.provider.model

        self.splitter = ContextSplitter()

    @staticmethod
    def _validate_group(
        assessment,
        group_context,
    ):

        if (
            assessment["rep_id"]
            != group_context["rep_id"]
        ):

            raise ValueError(
                "Group repetition ID mismatch"
            )

        expected = Counter(
            criterion["criterion_id"]
            for criterion in group_context["criteria"]
        )

        actual = Counter(
            finding["criterion_id"]
            for finding in assessment["findings"]
        )

        if expected != actual:

            raise ValueError(
                f"Group criterion mismatch. "
                f"Expected: {expected}; "
                f"Received: {actual}"
            )

    @staticmethod
    def _unique(items):

        return list(dict.fromkeys(items))

    def assess(
        self,
        context,
        image_dir,
        include_images=True,
    ):

        start = time.perf_counter()

        groups = self.splitter.split(context)

        findings = []
        summaries = []
        strengths = []
        priorities = []
        limitations = []
        group_statistics = []

        for index, group in enumerate(groups):

            print(
                f"\n[{index + 1}/{len(groups)}] "
                f"Assessing {group['group_name']}..."
            )

            print(
                "Criteria:",
                len(group["criteria"]),
            )

            print(
                "Images:",
                len(group["image_registry"])
                if include_images
                else 0,
            )

            result = self.provider.assess(
                context=group,
                image_dir=image_dir,
                include_images=include_images,
            )

            assessment = result["assessment"]

            self._validate_group(
                assessment,
                group,
            )

            findings.extend(
                assessment["findings"]
            )

            summaries.append(
                assessment["summary"]
            )

            strengths.extend(
                assessment["strengths"]
            )

            priorities.extend(
                assessment["improvement_priorities"]
            )

            limitations.extend(
                assessment["limitations"]
            )

            group_statistics.append(
                result["statistics"]
            )

            print(
                "Completed in",
                round(
                    result["statistics"][
                        "inference_seconds"
                    ],
                    2,
                ),
                "seconds",
            )

        # Restore original criterion ordering.

        finding_map = {
            finding["criterion_id"]: finding
            for finding in findings
        }

        ordered_findings = [
            finding_map[
                criterion["criterion_id"]
            ]

            for criterion in context["criteria"]
        ]

        assessment = RepetitionAssessment(
            rep_id=context["rep_id"],

            findings=ordered_findings,

            summary=" ".join(summaries),

            strengths=self._unique(strengths),

            improvement_priorities=self._unique(
                priorities
            ),

            limitations=self._unique(
                limitations
                + context["limitations"]
            ),
        )

        total_seconds = (
            time.perf_counter() - start
        )

        def sum_stat(key):

            values = [
                group.get(key)
                for group in group_statistics
            ]

            if any(
                value is None
                for value in values
            ):
                return None

            return sum(values)

        input_tokens = sum_stat(
            "input_tokens"
        )

        output_tokens = sum_stat(
            "output_tokens"
        )

        statistics = {
            "provider": "ollama",

            "model": self.model,

            "rep_id": context["rep_id"],

            "retrieval_mode": context[
                "retrieval_configuration"
            ]["mode"],

            "images_included": include_images,

            "group_count": len(groups),

            "image_count": (
                len(context["image_registry"])
                if include_images
                else 0
            ),

            "total_image_submissions": sum_stat(
                "image_count"
            ),

            "document_chunk_count": len(
                context["document_registry"]
            ),

            "total_chunk_submissions": sum_stat(
                "document_chunk_count"
            ),

            "preparation_seconds": sum_stat(
                "preparation_seconds"
            ),

            "inference_seconds": sum_stat(
                "inference_seconds"
            ),

            "total_seconds": total_seconds,

            "input_tokens": input_tokens,

            "output_tokens": output_tokens,

            "total_tokens": (
                input_tokens + output_tokens

                if input_tokens is not None
                and output_tokens is not None

                else None
            ),

            "groups": group_statistics,

            "usage": None,
        }

        return {
            "assessment": assessment.model_dump(
                mode="json"
            ),

            "statistics": statistics,
        }