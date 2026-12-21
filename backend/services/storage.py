import json
import uuid
import time
import threading

from pathlib import Path
from dataclasses import dataclass

from config import JOBS_DIR


@dataclass(frozen=True)
class JobPaths:

    job_id: str
    root: Path

    @property
    def input_video(self):
        return self.root / "input.mp4"

    @property
    def annotated_video(self):
        return self.root / "annotated.mp4"

    @property
    def barbell_video(self):
        return self.root / "barbell_annotated.mp4"

    @property
    def pose_data(self):
        return self.root / "pose_data.json"

    @property
    def rep_analysis(self):
        return self.root / "rep_analysis.json"

    @property
    def barbell_tracking(self):
        return self.root / "barbell_tracking.json"

    @property
    def evidence(self):
        return self.root / "evidence.json"

    @property
    def enriched_evidence(self):
        return self.root / "evidence_enriched.json"

    @property
    def keyframes(self):
        return self.root / "keyframes"

    @property
    def manifest(self):
        return self.keyframes / "manifest.json"

    @property
    def contexts(self):
        return self.root / "contexts"

    @property
    def assessments(self):
        return self.root / "assessments"

    @property
    def result(self):
        return self.root / "result.json"

    @property
    def status(self):
        return self.root / "status.json"

    @property
    def debug(self):
        return self.root / "debug"

    def initialize(self):

        for directory in [
            self.root,
            self.keyframes,
            self.contexts,
            self.assessments,
            self.debug,
        ]:

            directory.mkdir(
                parents=True,
                exist_ok=True,
            )


class JobStorage:

    _json_lock = threading.RLock()

    MAX_WRITE_ATTEMPTS = 10
    INITIAL_RETRY_DELAY = 0.05

    def __init__(self, root=JOBS_DIR):

        self.root = Path(root).resolve()

        self.root.mkdir(
            parents=True,
            exist_ok=True,
        )

    def create_job(self):

        job_id = uuid.uuid4().hex

        paths = JobPaths(
            job_id=job_id,
            root=self.root / job_id,
        )

        paths.initialize()

        return paths

    def get_job(self, job_id):

        try:
            parsed = uuid.UUID(job_id)

        except (ValueError, TypeError):
            raise ValueError("Invalid job ID")

        if parsed.hex != job_id:
            raise ValueError(
                "Invalid job ID format"
            )

        root = self.root / job_id

        if not root.is_dir():

            raise FileNotFoundError(
                f"Job not found: {job_id}"
            )

        return JobPaths(
            job_id=job_id,
            root=root,
        )

    @staticmethod
    def write_json(path, data):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = path.with_name(
            f"{path.name}.{uuid.uuid4().hex}.tmp"
        )

        try:

            temporary.write_text(
                json.dumps(
                    data,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )

            delay = JobStorage.INITIAL_RETRY_DELAY

            for attempt in range(
                JobStorage.MAX_WRITE_ATTEMPTS
            ):

                try:

                    with JobStorage._json_lock:

                        temporary.replace(path)

                    return

                except PermissionError:

                    if attempt == (
                        JobStorage.MAX_WRITE_ATTEMPTS - 1
                    ):
                        raise

                    time.sleep(delay)

                    delay = min(
                        delay * 2,
                        0.5,
                    )

        finally:

            try:
                temporary.unlink(missing_ok=True)

            except OSError:
                pass

    @staticmethod
    def read_json(path):

        with JobStorage._json_lock:

            return json.loads(
                Path(path).read_text(
                    encoding="utf-8"
                )
            )