import cv2
import math
import time

from pathlib import Path
from collections import Counter

from config import (
    MAX_VIDEO_SIZE_BYTES,
    MAX_VIDEO_DURATION_SECONDS,
    SUPPORTED_VIDEO_EXTENSIONS,
    RETRIEVAL_INDEX_DIR,
    DEFAULT_RETRIEVAL_TOP_K,
)

from services.storage import JobStorage, JobPaths
from services.pose_service import process_pose
from services.rep_service import process_repetitions
from services.tracking_service import process_tracking

from analysis.evidence_builder import build_evidence
from analysis.temporal_analysis import analyze_temporal
from analysis.keyframe_extractor import KeyframeExtractor

from agent.context_builder import ContextBuilder
from agent.assessor import MultimodalAssessor
from agent.validator import AssessmentValidator


class AnalysisPipeline:

    def __init__(
        self,
        tracking_mode="hybrid",
        retrieval_mode="hybrid",
        include_visual=True,
        progress_callback=None,
        include_reasoning=None,
    ):

        self.tracking_mode = tracking_mode
        self.retrieval_mode = retrieval_mode
        self.include_visual = include_visual
        self.include_reasoning = include_visual if include_reasoning is None else include_reasoning
        self.progress_callback = progress_callback

        self.stage_timings = {}

    # ==========================================
    # Progress reporting
    # ==========================================

    def report(self, stage, progress, message):

        print(
            f"[{progress:3d}%] "
            f"{stage}: {message}"
        )

        if self.progress_callback:

            self.progress_callback(
                stage,
                progress,
                message,
            )

    # ==========================================
    # Performance measurement
    # ==========================================

    def timed(self, stage, function, *args, **kwargs):

        start = time.perf_counter()

        try:

            return function(*args, **kwargs)

        finally:

            self.stage_timings[stage] = round(
                time.perf_counter() - start,
                4,
            )

    # ==========================================
    # Video validation
    # ==========================================

    @staticmethod
    def validate_video(video_path):

        video_path = Path(video_path)

        if not video_path.is_file():

            raise FileNotFoundError(
                "Input video not found"
            )

        if (
            video_path.suffix.lower()
            not in SUPPORTED_VIDEO_EXTENSIONS
        ):

            raise ValueError(
                "Unsupported video extension"
            )

        size = video_path.stat().st_size

        if size <= 0:

            raise ValueError(
                "Uploaded video is empty"
            )

        if size > MAX_VIDEO_SIZE_BYTES:

            raise ValueError(
                "Video exceeds upload size limit"
            )

        cap = cv2.VideoCapture(str(video_path))

        try:

            if not cap.isOpened():

                raise ValueError(
                    "Unable to decode video"
                )

            fps = cap.get(cv2.CAP_PROP_FPS)

            frames = cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )

            width = int(
                cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            )

            height = int(
                cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )

            if (
                not math.isfinite(fps)
                or fps <= 0
                or not math.isfinite(frames)
                or frames <= 0
                or min(width, height) <= 0
            ):

                raise ValueError(
                    "Invalid video metadata"
                )

            duration = frames / fps

            if duration > MAX_VIDEO_DURATION_SECONDS:

                raise ValueError(
                    "Video exceeds duration limit"
                )

            success, frame = cap.read()

            if not success or frame is None:

                raise ValueError(
                    "Unable to decode first frame"
                )

            return {
                "fps": fps,
                "frame_count": int(frames),
                "width": width,
                "height": height,
                "duration": duration,
                "size_bytes": size,
            }

        finally:

            cap.release()

    # ==========================================
    # Main pipeline
    # ==========================================

    def run(self, video_path, paths: JobPaths):

        video_path = Path(video_path)

        paths.initialize()

        self.stage_timings = {}

        total_start = time.perf_counter()

        warnings = []

        # ======================================
        # Stage 1: Video validation
        # ======================================

        self.report(
            "validating_video",
            5,
            "Validating uploaded video",
        )

        video_metadata = self.timed(
            "video_validation",
            self.validate_video,
            video_path,
        )

        # ======================================
        # Stage 2: Pose estimation
        # ======================================

        self.report(
            "pose_estimation",
            15,
            "Extracting body landmarks",
        )

        pose = self.timed(
            "pose_estimation",
            process_pose,
            video_path=video_path,
            output_dir=paths.root,
            render_video=False,
        )

        metadata = pose["metadata"]

        if (
            metadata["decoded_duration"]
            > MAX_VIDEO_DURATION_SECONDS
        ):

            raise ValueError(
                "Decoded video exceeds duration limit"
            )

        if (
            metadata["reported_frame_count"]
            != metadata["decoded_frame_count"]
        ):

            warnings.append(
                "Reported and decoded frame "
                "counts differ."
            )

        # ======================================
        # Stage 3: Repetition segmentation
        # ======================================

        self.report(
            "repetition_analysis",
            30,
            "Detecting squat repetitions",
        )

        rep_data = self.timed(
            "repetition_analysis",
            process_repetitions,
            pose_data=pose,
            output_dir=paths.root,
        )

        for rep in rep_data["repetitions"]:
            warnings.extend(f"Rep {rep['rep_id']}: {w}" for w in rep.get("segmentation_validation", {}).get("warnings", []))
        if rep_data.get("excluded_candidates"):
            warnings.append("Suspicious movement candidates excluded from technique assessment; see diagnostics.")
        if not rep_data["repetitions"]:

            raise ValueError(
                "No complete squat repetitions "
                "could be detected. Please upload "
                "a clear side-view recording."
            )

        # ======================================
        # Stage 4: Barbell tracking
        # ======================================

        self.report(
            "barbell_tracking",
            40,
            "Tracking barbell and rendering annotations",
        )

        tracking = self.timed(
            "barbell_tracking",
            process_tracking,
            video_path=video_path,
            rep_data=rep_data,
            output_dir=paths.root,
            mode=self.tracking_mode,
            include_pose_overlay=True,
        )

        # ======================================
        # Stage 5: Evidence construction
        # ======================================

        self.report(
            "evidence_construction",
            55,
            "Combining pose and tracking evidence",
        )

        evidence = self.timed(
            "evidence_construction",
            build_evidence,
            pose,
            tracking,
        )

        JobStorage.write_json(
            paths.evidence,
            evidence,
        )

        warnings.extend(
            evidence.get("warnings", [])
        )

        # ======================================
        # Stage 6: Temporal analysis
        # ======================================

        self.report(
            "temporal_analysis",
            60,
            "Analyzing movement over time",
        )

        enriched = self.timed(
            "temporal_analysis",
            analyze_temporal,
            pose,
            evidence,
        )

        JobStorage.write_json(
            paths.enriched_evidence,
            enriched,
        )

        # ======================================
        # Stage 7: Keyframe extraction
        # ======================================

        self.report(
            "keyframe_extraction",
            65,
            "Extracting relevant visual evidence",
        )

        extractor = KeyframeExtractor(
            video_path=video_path,
            evidence_path=paths.enriched_evidence,
            output_dir=paths.keyframes,
            jpeg_quality=95,
        )

        manifest = self.timed(
            "keyframe_extraction",
            extractor.extract,
        )

        warnings.extend(
            manifest["video"].get("warnings", [])
        )

        if manifest.get("missing_frames"):

            warnings.append(
                "Some requested keyframes "
                "could not be extracted."
            )

        # ======================================
        # Stage 8: Context construction
        # ======================================

        self.report(
            "retrieval",
            75,
            "Retrieving reference criteria "
            "and document passages",
        )

        def construct_contexts():

            builder = ContextBuilder(
                evidence_path=paths.enriched_evidence,
                manifest_path=paths.manifest,
                index_dir=RETRIEVAL_INDEX_DIR,
                retrieval_mode=self.retrieval_mode,
                top_k=DEFAULT_RETRIEVAL_TOP_K,
                device="cpu",
            )

            return builder.build_all_contexts()

        contexts = self.timed(
            "retrieval",
            construct_contexts,
        )

        for context in contexts:

            rep_id = context["rep_id"]

            JobStorage.write_json(
                paths.contexts / f"rep_{rep_id:03d}.json",
                context,
            )

        # ======================================
        # Stage 9: Technique assessment
        # ======================================

        self.report(
            "assessment",
            85,
            "Assessing detected repetitions",
        )

        assessor = MultimodalAssessor()

        assessments = []

        assessment_start = time.perf_counter()

        for index, context in enumerate(contexts):

            rep_id = context["rep_id"]

            progress = 85 + int(
                7 * index / len(contexts)
            )

            self.report(
                "assessment",
                progress,
                f"Assessing repetition "
                f"{index + 1}/{len(contexts)}",
            )

            result = assessor.assess(
                context=context,
                image_dir=paths.keyframes,
                include_images=self.include_visual,
                include_reasoning=self.include_reasoning,
            )

            statistics = result["statistics"]

            assessment_data = result["assessment"]

            # Support Pydantic or dictionary output.

            if hasattr(assessment_data, "model_dump"):

                assessment_data = (
                    assessment_data.model_dump(
                        mode="json"
                    )
                )

            validation = AssessmentValidator(
                context=context,
                include_images=statistics.get(
                    "images_included",
                    self.include_visual,
                ),
            ).validate(assessment_data)

            if not validation["valid"]:

                raise RuntimeError(
                    f"Assessment validation failed "
                    f"for repetition {rep_id}"
                )

            if statistics.get("fallback_used"):

                warnings.append(
                    f"Repetition {rep_id}: "
                    "AI inference was incomplete "
                    "or unavailable. Deterministic "
                    "fallback was used."
                )

            assessment = {
                "rep_id": rep_id,
                "assessment": assessment_data,
                "validation": validation,
                "statistics": statistics,
            }

            JobStorage.write_json(
                paths.assessments
                / f"rep_{rep_id:03d}.json",
                assessment,
            )

            assessments.append(assessment)

        self.stage_timings["assessment"] = round(
            time.perf_counter() - assessment_start,
            4,
        )

        # ======================================
        # Stage 10: Final validation
        # ======================================

        self.report(
            "validation",
            93,
            "Validating final analysis",
        )

        expected_ids = {
            rep["rep_id"]
            for rep in enriched["repetitions"]
        }

        assessed_ids = {
            item["rep_id"]
            for item in assessments
        }

        if (
            expected_ids != assessed_ids
            or len(assessments) != len(expected_ids)
        ):

            raise RuntimeError(
                "Repetition assessment mismatch"
            )

        verdicts = Counter()

        for item in assessments:

            for finding in item["assessment"]["findings"]:

                verdicts[finding["verdict"]] += 1

        # ======================================
        # Stage 11: Save final result
        # ======================================

        self.report(
            "saving_results",
            95,
            "Saving analysis results",
        )

        result = {
            "schema_version": "1.0",

            "job_id": paths.job_id,

            "status": "completed",

            "video": {
                **video_metadata,

                "processed_frame_count": len(
                    pose["frames"]
                ),

                "decoded_duration": metadata[
                    "decoded_duration"
                ],
            },

            "configuration": {
                "tracking_mode": self.tracking_mode,
                "retrieval_mode": self.retrieval_mode,
                "visual_requested": self.include_visual,
                "reasoning_requested": self.include_reasoning,
            },

            "summary": {
                "repetition_count": len(assessments),

                "verdict_distribution": dict(verdicts),

                "selected_side": pose["selected_side"],

                "tracking_counts": tracking["counts"],
            },

            "repetitions": enriched["repetitions"],
            "excluded_candidates": rep_data.get("excluded_candidates", []),
            "candidate_count": rep_data.get("candidate_count", len(assessments)),
            "tracking_identity_verified": False,

            "assessments": assessments,

            "warnings": list(dict.fromkeys(warnings)),

            "statistics": {
                "stage_timings": self.stage_timings,

                "total_seconds": round(
                    time.perf_counter() - total_start,
                    4,
                ),
            },

            "artifacts": {
                "annotated_video": (
                    "barbell_annotated.mp4"
                ),

                "pose_data": "pose_data.json",

                "rep_analysis": "rep_analysis.json",

                "barbell_tracking": (
                    "barbell_tracking.json"
                ),

                "evidence": "evidence.json",

                "enriched_evidence": (
                    "evidence_enriched.json"
                ),

                "keyframe_manifest": (
                    "keyframes/manifest.json"
                ),
            },
        }

        from agent.coaching_summary import build_coaching_summary
        result["coaching_summary"] = build_coaching_summary(result)

        JobStorage.write_json(
            paths.result,
            result,
        )

        self.report(
            "completed",
            100,
            "Analysis completed successfully",
        )

        return result
