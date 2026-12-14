import json
import base64
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "keyframes"
    / "manifest.json"
)


class VisualRetriever:

    def __init__(
        self,
        manifest_path=DEFAULT_MANIFEST_PATH,
    ):

        self.manifest_path = Path(manifest_path)

        self.image_dir = (
            self.manifest_path.parent.resolve()
        )

        with self.manifest_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            self.manifest = json.load(file)

        self.repetitions = self.manifest["repetitions"]

        self.images = {
            image["frame_id"]: image
            for image in self.manifest["images"]
        }

        self._validate_manifest()

    def _resolve_image_path(self, filename):

        path = (
            self.image_dir / filename
        ).resolve()

        if not path.is_relative_to(self.image_dir):

            raise ValueError(
                f"Invalid image path: {filename}"
            )

        return path

    def _validate_manifest(self):

        if len(self.images) != len(
            self.manifest["images"]
        ):

            raise ValueError(
                "Duplicate frame IDs in manifest"
            )

        if len(self.images) != (
            self.manifest["extracted_frames"]
        ):

            raise ValueError(
                "Manifest frame count mismatch"
            )

        for frame_id, image in self.images.items():

            path = self._resolve_image_path(
                image["image_path"]
            )

            if not path.is_file():

                raise FileNotFoundError(path)

            if path.stat().st_size != image["size_bytes"]:

                raise ValueError(
                    f"Image size mismatch: frame {frame_id}"
                )

        for rep_id, repetition in self.repetitions.items():

            if str(repetition["rep_id"]) != rep_id:

                raise ValueError(
                    "Repetition ID mismatch"
                )

            for phase, reference in (
                repetition["phases"].items()
            ):

                if not reference["available"]:
                    continue

                self._validate_reference(
                    reference,
                    repetition["rep_id"],
                    phase,
                )

            for references in (
                repetition["criterion_images"].values()
            ):

                for reference in references:

                    self._validate_reference(
                        reference,
                        repetition["rep_id"],
                        reference["phase"],
                    )

    def _validate_reference(
        self,
        reference,
        rep_id,
        phase,
    ):

        frame_id = reference["frame_id"]

        if frame_id not in self.images:

            raise ValueError(
                f"Unknown frame reference: {frame_id}"
            )

        image = self.images[frame_id]

        if reference["image_path"] != image["image_path"]:

            raise ValueError(
                f"Image path mismatch: frame {frame_id}"
            )

        valid_reference = any(
            item["rep_id"] == rep_id
            and item["phase"] == phase
            and item["timestamp_ms"]
            == reference["timestamp_ms"]

            for item in image["references"]
        )

        if not valid_reference:

            raise ValueError(
                f"Invalid phase reference: {frame_id}"
            )

    def get_repetition(self, rep_id):

        key = str(rep_id)

        if key not in self.repetitions:

            raise KeyError(
                f"Repetition {rep_id} not found"
            )

        return self.repetitions[key]

    def get_repetition_ids(self):

        return sorted(
            int(rep_id)
            for rep_id in self.repetitions
        )

    def get_criterion_images(
        self,
        rep_id,
        criterion_id,
    ):

        repetition = self.get_repetition(rep_id)

        criterion_images = (
            repetition["criterion_images"]
        )

        if criterion_id not in criterion_images:

            raise KeyError(
                f"Unknown criterion: {criterion_id}"
            )

        references = criterion_images[criterion_id]

        unique_images = {}

        for reference in references:

            if not reference["available"]:
                continue

            frame_id = reference["frame_id"]

            if frame_id not in unique_images:

                unique_images[frame_id] = {
                    "frame_id": frame_id,

                    "timestamp_ms": (
                        reference["timestamp_ms"]
                    ),

                    "image_path": (
                        reference["image_path"]
                    ),

                    "phases": [],
                }

            phases = unique_images[frame_id]["phases"]

            if reference["phase"] not in phases:

                phases.append(reference["phase"])

        return sorted(
            unique_images.values(),
            key=lambda image: image["frame_id"],
        )

    def get_repetition_images(self, rep_id):

        repetition = self.get_repetition(rep_id)

        unique_images = {}

        for phase, reference in (
            repetition["phases"].items()
        ):

            if not reference["available"]:
                continue

            frame_id = reference["frame_id"]

            if frame_id not in unique_images:

                unique_images[frame_id] = {
                    "frame_id": frame_id,

                    "timestamp_ms": (
                        reference["timestamp_ms"]
                    ),

                    "image_path": (
                        reference["image_path"]
                    ),

                    "phases": [],
                }

            unique_images[frame_id]["phases"].append(
                phase
            )

        return sorted(
            unique_images.values(),
            key=lambda image: image["frame_id"],
        )

    def encode_image(self, frame_id):

        if frame_id not in self.images:

            raise KeyError(
                f"Frame {frame_id} not found"
            )

        image = self.images[frame_id]

        path = self._resolve_image_path(
            image["image_path"]
        )

        encoded = base64.b64encode(
            path.read_bytes()
        ).decode("utf-8")

        return encoded

    def get_image_data_url(self, frame_id):

        encoded = self.encode_image(frame_id)

        return f"data:image/jpeg;base64,{encoded}"

    def get_metadata(self):

        return {
            "source_video": (
                self.manifest["source_video"]
            ),

            "video": self.manifest["video"],

            "extracted_frames": (
                self.manifest["extracted_frames"]
            ),

            "missing_frames": (
                self.manifest["missing_frames"]
            ),

            "limitations": (
                self.manifest["limitations"]
            ),
        }