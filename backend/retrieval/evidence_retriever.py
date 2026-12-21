import json

from pathlib import Path

from agent.skill_loader import SkillLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_EVIDENCE_PATH = (
    PROJECT_ROOT / "outputs" / "evidence_enriched.json"
)

MISSING = object()


class EvidenceRetriever:

    def __init__(
        self,
        path=DEFAULT_EVIDENCE_PATH,
        skill_loader=None,
    ):

        self.path = Path(path)

        self.skill_loader = (
            skill_loader or SkillLoader()
        )

        with self.path.open(
            "r",
            encoding="utf-8",
        ) as file:

            self.evidence = json.load(file)

        repetitions = self.evidence["repetitions"]

        self.repetitions = {
            rep["rep_id"]: rep
            for rep in repetitions
        }

        if len(self.repetitions) != len(repetitions):

            raise ValueError(
                "Duplicate repetition IDs"
            )

    def get_repetition(self, rep_id):

        if rep_id not in self.repetitions:

            raise KeyError(
                f"Repetition {rep_id} not found"
            )

        return self.repetitions[rep_id]

    def get_repetition_ids(self):

        return sorted(
            self.repetitions.keys()
        )

    @staticmethod
    def resolve_path(data, path):

        current = data

        for key in path.split("."):

            if not isinstance(current, dict):

                return MISSING

            if key not in current:

                return MISSING

            current = current[key]

        return current

    def get_evidence(
        self,
        rep_id,
        criterion_id,
    ):

        repetition = self.get_repetition(
            rep_id
        )

        criterion = (
            self.skill_loader.get_criterion(
                criterion_id
            )
        )

        required_paths = criterion["evidence"]

        measurements = {}
        missing_paths = []
        null_paths = []

        for path in required_paths:

            value = self.resolve_path(
                repetition,
                path,
            )

            if value is MISSING:

                missing_paths.append(path)

            elif value is None:

                null_paths.append(path)

            else:

                measurements[path] = value

        tracking_quality = repetition.get("barbell", {}).get("quality", {})
        measurement_quality = {}
        for path in required_paths:
            if path not in measurements:
                measurement_quality[path] = "unavailable"
            elif path.startswith("barbell."):
                field = path.split(".", 1)[1]
                measurement_quality[path] = tracking_quality.get("measurement_quality", {}).get(field, "limited")
            else:
                measurement_quality[path] = "not_evaluated"

        return {
            "tracking_quality": tracking_quality,
            "measurement_quality": measurement_quality,
            "rep_id": rep_id,
            "criterion_id": criterion_id,
            "assessment_mode": criterion[
                "assessment_mode"
            ],
            "timing": repetition["timing"],
            "measurements": measurements,
            "required_paths": required_paths,
            "missing_paths": missing_paths,
            "null_paths": null_paths,
            "has_measurements": bool(measurements),
            "all_paths_available": (
                bool(required_paths)
                and not missing_paths
                and not null_paths
            ),
           "limitations": [
    *repetition.get("limitations", []),
    *repetition.get("temporal", {}).get("limitations", []),
],
        }

    def get_all_evidence(self, rep_id):

        return [
            self.get_evidence(
                rep_id,
                criterion["id"],
            )
            for criterion in
            self.skill_loader.get_all_criteria()
        ]

    def get_video_metadata(self):

        return self.evidence["video"]
