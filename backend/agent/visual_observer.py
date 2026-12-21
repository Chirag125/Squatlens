
import os
import json
import time

from pathlib import Path
from typing import Literal

from ollama import Client
from pydantic import BaseModel, ConfigDict

from config import (
    OLLAMA_MODEL,
    OLLAMA_HOST,
    OLLAMA_TIMEOUT,
    VISUAL_NUM_CTX,
    VISUAL_NUM_PREDICT,
)

from analysis.pose_roi import PoseROI
from analysis.roi_extractor import ROIExtractor


Visibility = Literal[
    "clear",
    "partial",
    "occluded",
    "out_of_frame",
    "uncertain",
]


class FrameObservation(BaseModel):

    model_config = ConfigDict(extra="forbid")

    hip_crease_visibility: Visibility

    knee_top_visibility: Visibility

    foot_visibility: Visibility

    heel_contact: Literal[
        "appears_planted",
        "appears_lifted",
        "uncertain",
    ]

    depth_relation: Literal[
        "below",
        "at_or_above",
        "uncertain",
    ]

    observation: str


class VisualObserver:

    def __init__(self, model=None):

        self.model = (
            model
            or OLLAMA_MODEL
            or "qwen3-vl:2b-instruct"
        )

        self.host = OLLAMA_HOST

        self.num_ctx = VISUAL_NUM_CTX

        self.num_predict = VISUAL_NUM_PREDICT

        self.timeout = OLLAMA_TIMEOUT

        self.use_roi = os.getenv(
            "VISUAL_USE_ROI",
            "true",
        ).lower() in {"true", "1", "yes"}

        self.client = Client(
            host=self.host,
            timeout=self.timeout,
        )

    # -------------------------------------------------
    # Keyframe selection
    # -------------------------------------------------

    def select_frames(self, context):

        registry = {
            item["frame_id"]: item
            for item in context["image_registry"]
        }

        criteria = {
            item["criterion_id"]: item
            for item in context["criteria"]
        }

        selected = {}

        # Depth: use the detected bottom frame.

        depth = criteria.get("squat_depth")

        if depth:

            bottom_frame = context["timing"][
                "bottom_frame"
            ]

            allowed = set(
                depth["visual_evidence"]["frame_ids"]
            )

            if (
                bottom_frame in registry
                and bottom_frame in allowed
            ):

                selected.setdefault(
                    bottom_frame,
                    [],
                ).append("squat_depth")

        # Foot contact: use the frame where the
        # heel displacement proxy reaches its peak.

        foot = criteria.get("foot_contact")

        if foot:

            deterministic = foot[
                "deterministic_assessment"
            ]

            location = deterministic.get(
                "evidence_location",
                {},
            ) or {}

            peak_frame = location.get(
                "frame_id"
            )

            allowed = set(
                foot["visual_evidence"]["frame_ids"]
            )

            if (
                peak_frame in registry
                and peak_frame in allowed
            ):

                selected.setdefault(
                    peak_frame,
                    [],
                ).append("foot_contact")

        return [
            {
                **registry[frame_id],
                "criterion_ids": criterion_ids,
            }
            for frame_id, criterion_ids
            in sorted(selected.items())
        ]

    # -------------------------------------------------
    # Prompt construction
    # -------------------------------------------------

    def build_prompt(self, criterion_ids):

        tasks = []

        if "squat_depth" in criterion_ids:

            tasks.append(
                "Inspect the exact hip crease and "
                "top of the kneecap. If both are "
                "clearly visible, describe their "
                "relative vertical position. "
                "Otherwise use uncertain."
            )

        if "foot_contact" in criterion_ids:

            tasks.append(
                "Inspect the visible heel and its "
                "contact with the floor. If the "
                "contact point is obscured or "
                "ambiguous, use uncertain."
            )

        return (
            "Observe this single squat image. "
            "Do not evaluate overall technique. "
            "Do not infer hidden anatomy. "
            + " ".join(tasks)
            + " For unrequested observations use "
              "uncertain. Distinguish general body "
              "region visibility from exact landmark "
              "visibility. Keep observation under "
              "30 words. Return only the requested "
              "JSON object."
        )

    # -------------------------------------------------
    # Job-specific diagnostic directory
    # -------------------------------------------------

    @staticmethod
    def get_debug_dir(image_dir):

        image_dir = Path(image_dir).resolve()

        debug_dir = (
            image_dir.parent / "visual_observations"
        )

        debug_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        return debug_dir

    # -------------------------------------------------
    # Pose-guided image preparation
    # -------------------------------------------------

    def prepare_image(
        self,
        frame,
        image_path,
        image_dir,
        rep_id,
    ):

        image_path = Path(image_path)

        image_dir = Path(image_dir).resolve()

        job_dir = image_dir.parent

        metadata = {
            "image_mode": "full_frame",
            "source_image": frame["image_path"],
            "roi_requested": self.use_roi,
            "roi_error": None,
        }

        if not self.use_roi:

            return (
                image_path.read_bytes(),
                metadata,
            )

        try:

            pose_path = job_dir / "pose_data.json"

            extractor = PoseROI(pose_path)

            crop, crop_metadata = extractor.extract(
                frame_id=frame["frame_id"],
                image_path=image_path,
                criterion_ids=frame["criterion_ids"],
                timestamp_ms=frame["timestamp_ms"],
            )

            debug_dir = self.get_debug_dir(
                image_dir
            )

            crop_dir = debug_dir / "crops"

            crop_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            crop_name = (
                f"rep_{rep_id:03d}_"
                f"frame_{frame['frame_id']:06d}.jpg"
            )

            crop_path = crop_dir / crop_name

            encoded = ROIExtractor.encode_jpeg(
                crop
            )

            crop_path.write_bytes(encoded)

            metadata.update({
                "image_mode": "pose_guided_roi",
                "crop_image": str(crop_path),
                "crop_metadata": crop_metadata,
            })

            return encoded, metadata

        except Exception as error:

            metadata["roi_error"] = str(error)

            print(
                "ROI extraction unavailable:",
                error,
            )

            print(
                "Using original keyframe."
            )

            return (
                image_path.read_bytes(),
                metadata,
            )

    # -------------------------------------------------
    # Observation consistency safeguards
    # -------------------------------------------------

    @staticmethod
    def enforce_consistency(
        observation,
        criterion_ids,
    ):

        observation = dict(observation)

        # Prevent unrequested fields from becoming
        # evidence for unrelated criteria.

        if "squat_depth" not in criterion_ids:

            observation[
                "hip_crease_visibility"
            ] = "uncertain"

            observation[
                "knee_top_visibility"
            ] = "uncertain"

            observation[
                "depth_relation"
            ] = "uncertain"

        if "foot_contact" not in criterion_ids:

            observation[
                "foot_visibility"
            ] = "uncertain"

            observation[
                "heel_contact"
            ] = "uncertain"

        # Depth requires both exact anatomical
        # landmarks to be clearly visible.

        if (
            observation["hip_crease_visibility"] != "clear"
            or observation["knee_top_visibility"] != "clear"
        ):

            observation[
                "depth_relation"
            ] = "uncertain"

        # Heel contact cannot be established if
        # the relevant foot region is unclear.

        if observation["foot_visibility"] != "clear":

            observation[
                "heel_contact"
            ] = "uncertain"

        return observation

    # -------------------------------------------------
    # Single-frame VLM inference
    # -------------------------------------------------

    def observe_frame(
        self,
        frame,
        image_dir,
        rep_id,
    ):

        image_dir = Path(image_dir).resolve()

        image_path = (
            image_dir / frame["image_path"]
        ).resolve()

        if not image_path.is_relative_to(
            image_dir
        ):

            raise ValueError(
                f"Unsafe image path: {image_path}"
            )

        if not image_path.is_file():

            raise FileNotFoundError(image_path)

        # Prepare either the pose-guided crop
        # or the original keyframe.

        image_bytes, image_metadata = (
            self.prepare_image(
                frame=frame,
                image_path=image_path,
                image_dir=image_dir,
                rep_id=rep_id,
            )
        )

        print(
            "Image mode:",
            image_metadata["image_mode"],
        )

        if image_metadata["image_mode"] == "pose_guided_roi":

            crop_metadata = image_metadata[
                "crop_metadata"
            ]

            print(
                "Crop dimensions:",
                crop_metadata["crop_width"],
                "x",
                crop_metadata["crop_height"],
            )

            print(
                "Crop bounding box:",
                crop_metadata["bbox_xyxy"],
            )

            print(
                "Crop clipped:",
                crop_metadata["clipped"],
            )

        prompt = self.build_prompt(
            frame["criterion_ids"]
        )

        if image_metadata["image_mode"] == "pose_guided_roi":

            prompt += (
                " This image is a cropped region of "
                "the original video frame. Inspect "
                "only the anatomy visible in this crop. "
                "Do not assume that anatomy outside "
                "the crop is visible."
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a concise visual "
                    "observation assistant. "
                    "Report only visible evidence. "
                    "Use uncertain when necessary. "
                    "Return one JSON object."
                ),
            },
            {
                "role": "user",
                "content": prompt,
                "images": [image_bytes],
            },
        ]

        start = time.perf_counter()

        response = self.client.chat(
            model=self.model,
            messages=messages,
            format=FrameObservation.model_json_schema(),
            options={
                "temperature": 0,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
                "repeat_penalty": 1.1,
            },
            think=False,
            keep_alive="10m",
            stream=False,
        )

        elapsed = time.perf_counter() - start

        content = response.message.content or ""

        thinking = (
            getattr(
                response.message,
                "thinking",
                None,
            )
            or ""
        )

        throughput = None

        if (
            response.eval_count
            and response.eval_duration
        ):

            throughput = (
                response.eval_count
                / (response.eval_duration / 1e9)
            )

        statistics = {
            "provider": "ollama",
            "model": self.model,
            "frame_id": frame["frame_id"],
            "criterion_ids": frame["criterion_ids"],
            "inference_seconds": elapsed,
            "input_tokens": response.prompt_eval_count,
            "output_tokens": response.eval_count,
            "generation_tokens_per_second": throughput,
            "thinking_characters": len(thinking),
            "content_characters": len(content),
            "done_reason": response.done_reason,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
            "image_metadata": image_metadata,
        }

        diagnostics = {
            "rep_id": rep_id,
            "frame_id": frame["frame_id"],
            "content": content,
            "thinking": thinking,
            "statistics": statistics,
        }

        # Store diagnostics inside the job directory.

        debug_dir = self.get_debug_dir(
            image_dir
        )

        debug_path = (
            debug_dir
            / (
                f"rep_{rep_id:03d}_"
                f"frame_{frame['frame_id']:06d}.json"
            )
        )

        debug_path.write_text(
            json.dumps(
                diagnostics,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        if response.done_reason == "length":

            raise RuntimeError(
                "Visual generation limit reached. "
                f"Diagnostics: {debug_path}"
            )

        if not content.strip():

            raise RuntimeError(
                "Empty visual observation. "
                f"Diagnostics: {debug_path}"
            )

        observation = (
            FrameObservation.model_validate_json(
                content
            )
        )

        observation = observation.model_dump(
            mode="json"
        )

        observation = self.enforce_consistency(
            observation=observation,
            criterion_ids=frame["criterion_ids"],
        )

        # Preserve both raw model output and the
        # observation after consistency checks.

        diagnostics["validated_observation"] = (
            observation
        )

        debug_path.write_text(
            json.dumps(
                diagnostics,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        return {
            "status": "validated",
            "frame_id": frame["frame_id"],
            "timestamp_ms": frame["timestamp_ms"],
            "criterion_ids": frame["criterion_ids"],
            "observation": observation,
            "statistics": statistics,
        }

    # -------------------------------------------------
    # Repetition-level visual observation
    # -------------------------------------------------

    def observe(
        self,
        context,
        image_dir,
        include_images=True,
    ):

        if not include_images:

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

        frames = self.select_frames(context)

        observations = []
        failures = []

        total_start = time.perf_counter()

        for index, frame in enumerate(
            frames,
            start=1,
        ):

            print(
                f"\n[Visual {index}/{len(frames)}] "
                f"Frame {frame['frame_id']}"
            )

            print(
                "Criteria:",
                frame["criterion_ids"],
            )

            frame_start = time.perf_counter()

            try:

                result = self.observe_frame(
                    frame=frame,
                    image_dir=image_dir,
                    rep_id=context["rep_id"],
                )

                observations.append(result)

                print(
                    "Visual schema validation: PASSED"
                )

                print(
                    json.dumps(
                        result["observation"],
                        indent=2,
                    )
                )

            except Exception as error:

                failure = {
                    "frame_id": frame["frame_id"],
                    "criterion_ids": frame[
                        "criterion_ids"
                    ],
                    "error": str(error),
                    "elapsed_seconds": (
                        time.perf_counter()
                        - frame_start
                    ),
                }

                failures.append(failure)

                print(
                    "Visual inference failed:",
                    error,
                )

                print(
                    "Continuing with deterministic "
                    "assessment."
                )

        statistics = {
            "selected_frames": len(frames),
            "successful_frames": len(observations),
            "failed_frames": len(failures),
            "inference_seconds": (
                time.perf_counter() - total_start
            ),
            "input_tokens": sum(
                item["statistics"]["input_tokens"] or 0
                for item in observations
            ),
            "output_tokens": sum(
                item["statistics"]["output_tokens"] or 0
                for item in observations
            ),
        }

        return {
            "observations": observations,
            "failures": failures,
            "statistics": statistics,
        }
