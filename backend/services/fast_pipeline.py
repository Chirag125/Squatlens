import cv2
import math
import time
import yaml

from pathlib import Path

from config import (
    MAX_VIDEO_SIZE_BYTES,
    MAX_VIDEO_DURATION_SECONDS,
    SUPPORTED_VIDEO_EXTENSIONS,
    SKILL_PATH,
)

from services.storage import JobStorage, JobPaths
from services.pose_service import process_pose
from services.rep_service import process_repetitions
from services.tracking_service import process_tracking

from analysis.evidence_builder import build_evidence
from analysis.temporal_analysis import analyze_temporal



class FastAnalysisPipeline:

    def __init__(self, tracking_mode="hybrid", progress_callback=None):
        self.tracking_mode = tracking_mode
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

        # No keyframe extraction, document retrieval, multimodal assessment,
        # or generative inference on the fast path. The original reference
        # and detailed pipeline remain unchanged.
        self.report("assessment", 85, "Scoring measured movement")
        repetitions = enriched["repetitions"]
        if [r["rep_id"] for r in repetitions] != [r["rep_id"] for r in rep_data["repetitions"]]:
            raise RuntimeError("Repetition evidence mismatch")
        result = {
            "schema_version": "1.0",
            "job_id": paths.job_id,
            "status": "completed",
            "video": {
                **video_metadata,
                "processed_frame_count": len(pose["frames"]),
                "decoded_duration": metadata["decoded_duration"],
            },
            "configuration": {
                "analysis_mode": "quick",
                "tracking_mode": self.tracking_mode,
                "retrieval_mode": "skipped",
                "reference_assessment": "skipped_in_quick_mode",
                "visual_requested": False,
                "reasoning_requested": False,
            },
            "summary": {
                "repetition_count": len(repetitions),
                "verdict_distribution": {},
                "selected_side": pose["selected_side"],
                "tracking_counts": tracking["counts"],
            },
            "repetitions": repetitions,
            "excluded_candidates": rep_data.get("excluded_candidates", []),
            "candidate_count": rep_data.get("candidate_count", len(repetitions)),
            "tracking_identity_verified": False,
            "assessments": [],
            "warnings": list(dict.fromkeys(warnings)),
            "statistics": {"stage_timings": self.stage_timings},
            "artifacts": {
                "annotated_video": "barbell_annotated.mp4",
                "pose_data": "pose_data.json",
                "rep_analysis": "rep_analysis.json",
                "barbell_tracking": "barbell_tracking.json",
                "evidence": "evidence.json",
                "enriched_evidence": "evidence_enriched.json",
            },
        }
        # Read the original skill metadata (no change or external retrieval).
        # Reference pages are for manual review, not proof of compliance.
        reference = yaml.safe_load(Path(SKILL_PATH).read_text(encoding="utf-8-sig"))
        offset = reference.get("source", {}).get("reference_page_offset")
        result["reference_criteria"] = [
            {"id": c["id"], "standard": c.get("standard"),
             "citations": [
                 {"reference_page": page, "pdf_page": page + offset}
                 for page in c.get("reference_pages", [])
                 if type(page) is int and type(offset) is int and page+offset > 0
             ]}
            for c in reference["criteria"]
        ]
        from agent.movement_score import score_session
        result["movement_score"] = self.timed("assessment", score_session, result)
        result["statistics"]["total_seconds"] = round(time.perf_counter() - total_start, 4)
        self.report("saving_results", 95, "Saving fast movement review")
        # main.run_job finalizes the result after browser video encoding.
        return result
