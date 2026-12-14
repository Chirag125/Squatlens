
from pathlib import Path
import yaml


BACKEND_DIR = Path(__file__).resolve().parents[1]

DEFAULT_SKILL_PATH = (
    BACKEND_DIR / "skills" / "squat_standards.yaml"
)


class SkillLoader:

    VALID_MODES = {
        "proxy_only",
        "unavailable",
        "direct",
    }

    REQUIRED_FIELDS = {
        "id",
        "name",
        "reference_pages",
        "standard",
        "evidence",
        "assessment_mode",
        "limitation",
        "feedback",
    }

    def __init__(self, path=DEFAULT_SKILL_PATH):
        self.path = Path(path)
        self.skill = self._load()
        self._validate()

        self.criteria = {
            criterion["id"]: criterion
            for criterion in self.skill["criteria"]
        }

    def _load(self):
        with self.path.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file)

    def _validate(self):
        if not isinstance(self.skill, dict):
            raise ValueError("Invalid skill format")

        for field in ("skill_name", "version", "source", "criteria"):
            if field not in self.skill:
                raise ValueError(f"Missing skill field: {field}")

        criteria = self.skill["criteria"]

        if not isinstance(criteria, list) or not criteria:
            raise ValueError("Skill contains no criteria")

        seen_ids = set()

        for criterion in criteria:
            missing = self.REQUIRED_FIELDS - criterion.keys()

            if missing:
                raise ValueError(
                    f"Missing criterion fields: {missing}"
                )

            criterion_id = criterion["id"]

            if criterion_id in seen_ids:
                raise ValueError(
                    f"Duplicate criterion: {criterion_id}"
                )

            seen_ids.add(criterion_id)

            if criterion["assessment_mode"] not in self.VALID_MODES:
                raise ValueError(
                    f"Invalid assessment mode: {criterion_id}"
                )

            pages = criterion["reference_pages"]

            if not isinstance(pages, list) or not pages:
                raise ValueError(
                    f"Missing citations: {criterion_id}"
                )

            if any(
                type(page) is not int or page < 1 or page > 35
                for page in pages
            ):
                raise ValueError(
                    f"Invalid reference pages: {criterion_id}"
                )

            if not isinstance(criterion["evidence"], list):
                raise ValueError(
                    f"Invalid evidence paths: {criterion_id}"
                )

    def get_criterion(self, criterion_id):
        if criterion_id not in self.criteria:
            raise KeyError(
                f"Unknown criterion: {criterion_id}"
            )

        return self.criteria[criterion_id]

    def get_all_criteria(self):
        return list(self.criteria.values())

    def get_citations(self, criterion_id):
        criterion = self.get_criterion(criterion_id)
        source = self.skill["source"]
        offset = source["reference_page_offset"]

        return [
            {
                "document": source["file"],
                "reference_page": page,
                "pdf_page": page + offset,
            }
            for page in criterion["reference_pages"]
        ]

    def get_metadata(self):
        return {
            "skill_name": self.skill["skill_name"],
            "version": self.skill["version"],
            "source": self.skill["source"],
            "criteria_count": len(self.criteria),
        }
