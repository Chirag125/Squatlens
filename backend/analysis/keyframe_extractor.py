import json
import math
from pathlib import Path

import cv2


class KeyframeExtractor:

    CRITERION_PHASES = {
        "squat_depth": [
            "bottom",
        ],

        "vertical_bar_path": [
            "start",
            "mid_descent",
            "bottom",
            "early_ascent",
            "mid_ascent",
            "end",
        ],

        "midfoot_alignment": [
            "start",
            "bottom",
            "mid_ascent",
        ],

        "back_angle": [
            "bottom",
            "early_ascent",
            "mid_ascent",
        ],

        "hip_drive": [
            "bottom",
            "early_ascent",
            "mid_ascent",
        ],

        "foot_contact": [
            "start",
            "bottom",
            "peak_heel_elevation",
        ],

        "knee_alignment": [
            "bottom",
            "mid_ascent",
        ],

        "stance": [
            "start",
            "bottom",
        ],

        "eye_gaze": [
            "start",
            "bottom",
            "mid_ascent",
        ],

        "bar_placement": [
            "start",
            "bottom",
        ],

        "rack_height": [],
    }

    def __init__(
        self,
        video_path,
        evidence_path,
        output_dir,
        jpeg_quality=95,
    ):

        self.video_path = Path(video_path)
        self.evidence_path = Path(evidence_path)
        self.output_dir = Path(output_dir)

        if not 1 <= jpeg_quality <= 100:
            raise ValueError("Invalid JPEG quality")

        self.jpeg_quality = jpeg_quality

        if not self.video_path.is_file():
            raise FileNotFoundError(self.video_path)

        if not self.evidence_path.is_file():
            raise FileNotFoundError(self.evidence_path)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        with self.evidence_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            self.evidence = json.load(file)

    def _collect_requests(self):

        requests = {}

        for rep in self.evidence["repetitions"]:

            rep_id = rep["rep_id"]
            temporal = rep["temporal"]

            phases = dict(temporal["keyframes"])

            foot = temporal.get("foot", {})

            peak_frame = foot.get("peak_frame")
            peak_time = foot.get("peak_time")

            if (
                peak_frame is not None
                and peak_time is not None
            ):

                phases["peak_heel_elevation"] = {
                    "frame_id": peak_frame,
                    "timestamp_ms": round(
                        peak_time * 1000
                    ),
                }

            for phase, location in phases.items():

                frame_id = location["frame_id"]
                timestamp_ms = location["timestamp_ms"]

                if (
                    type(frame_id) is not int
                    or frame_id < 0
                ):

                    raise ValueError(
                        f"Invalid frame ID: {frame_id}"
                    )

                if not (
                    rep["timing"]["start_frame"]
                    <= frame_id
                    <= rep["timing"]["end_frame"]
                ):

                    raise ValueError(
                        f"Frame {frame_id} is outside "
                        f"repetition {rep_id}"
                    )

                if not (
                    isinstance(timestamp_ms, (int, float))
                    and math.isfinite(timestamp_ms)
                    and timestamp_ms >= 0
                ):

                    raise ValueError(
                        f"Invalid timestamp: {timestamp_ms}"
                    )

                request = {
                    "rep_id": rep_id,
                    "phase": phase,
                    "timestamp_ms": timestamp_ms,
                }

                requests.setdefault(
                    frame_id,
                    [],
                ).append(request)

        if not requests:
            raise ValueError("No keyframes requested")

        return requests

    def _validate_video(self, capture):

        fps = capture.get(cv2.CAP_PROP_FPS)

        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        expected = self.evidence["video"]

        if not math.isfinite(fps) or fps <= 0:

            raise ValueError("Invalid video FPS")

        if not math.isclose(
            fps,
            expected["fps"],
            abs_tol=0.1,
        ):

            raise ValueError(
                "Video FPS does not match evidence"
            )

        if (
            width != expected["width"]
            or height != expected["height"]
        ):

            raise ValueError(
                "Video dimensions do not match evidence"
            )

        warnings = []

        if frame_count != expected["frame_count"]:

            warnings.append(
                "Reported video frame count differs "
                "from evidence metadata."
            )

        return {
            "fps": fps,
            "width": width,
            "height": height,
            "reported_frame_count": frame_count,
            "warnings": warnings,
        }

    def extract(self):

        requests = self._collect_requests()

        capture = cv2.VideoCapture(
            str(self.video_path)
        )

        if not capture.isOpened():

            capture.release()

            raise RuntimeError(
                f"Unable to open {self.video_path}"
            )

        extracted = {}
        missing_frames = []

        frame_id = 0
        last_requested_frame = max(requests)

        try:

            video_metadata = self._validate_video(
                capture
            )

            while frame_id <= last_requested_frame:

                success, frame = capture.read()

                if not success:
                    break

                if frame_id in requests:

                    filename = (
                        f"frame_{frame_id:06d}.jpg"
                    )

                    output_path = (
                        self.output_dir / filename
                    )

                    saved = cv2.imwrite(
                        str(output_path),
                        frame,
                        [
                            cv2.IMWRITE_JPEG_QUALITY,
                            self.jpeg_quality,
                        ],
                    )

                    if not saved:

                        raise RuntimeError(
                            f"Unable to save {output_path}"
                        )

                    extracted[frame_id] = {
                        "frame_id": frame_id,
                        "image_path": filename,
                        "width": frame.shape[1],
                        "height": frame.shape[0],
                        "size_bytes": (
                            output_path.stat().st_size
                        ),
                        "references": requests[frame_id],
                    }

                frame_id += 1

        finally:

            capture.release()

        missing_frames = sorted(
            set(requests) - set(extracted)
        )

        manifest = self._build_manifest(
            video_metadata=video_metadata,
            requests=requests,
            extracted=extracted,
            missing_frames=missing_frames,
        )

        manifest_path = (
            self.output_dir / "manifest.json"
        )

        with manifest_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                manifest,
                file,
                indent=2,
                allow_nan=False,
            )

        return manifest

    def _build_manifest(
        self,
        video_metadata,
        requests,
        extracted,
        missing_frames,
    ):

        repetitions = {}

        for rep in self.evidence["repetitions"]:

            rep_id = str(rep["rep_id"])

            repetitions[rep_id] = {
                "rep_id": rep["rep_id"],
                "phases": {},
                "criterion_images": {},
            }

        for frame_id, references in requests.items():

            image = extracted.get(frame_id)

            for reference in references:

                rep_id = str(reference["rep_id"])
                phase = reference["phase"]

                repetitions[rep_id]["phases"][phase] = {
                    "frame_id": frame_id,
                    "timestamp_ms": (
                        reference["timestamp_ms"]
                    ),
                    "image_path": (
                        image["image_path"]
                        if image is not None
                        else None
                    ),
                    "available": image is not None,
                }

        for repetition in repetitions.values():

            phases = repetition["phases"]

            for criterion_id, phase_names in (
                self.CRITERION_PHASES.items()
            ):

                criterion_images = []

                for phase in phase_names:

                    image = phases.get(phase)

                    if image is None:
                        continue

                    if not image["available"]:
                        continue

                    criterion_images.append({
                        "phase": phase,
                        **image,
                    })

                repetition["criterion_images"][
                    criterion_id
                ] = criterion_images

        return {
            "schema_version": "1.0",

            "source_video": self.video_path.name,

            "video": video_metadata,

            "requested_references": sum(
                len(refs)
                for refs in requests.values()
            ),

            "unique_requested_frames": len(requests),

            "extracted_frames": len(extracted),

            "missing_frames": missing_frames,

            "total_image_bytes": sum(
                image["size_bytes"]
                for image in extracted.values()
            ),

            "images": [
                extracted[frame_id]
                for frame_id in sorted(extracted)
            ],

            "repetitions": repetitions,

            "limitations": [
                "Frames are selected using estimated "
                "repetition boundaries.",

                "Selected frames do not represent "
                "continuous movement.",

                "Criterion-specific frame availability "
                "does not establish visual assessability.",

                "Frame alignment assumes the original "
                "video and the same decoding order.",

                "Timestamps are inherited from the "
                "numerical evidence pipeline.",
            ],
        }