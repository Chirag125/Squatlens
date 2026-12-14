from pathlib import Path

from agent.skill_loader import SkillLoader
from agent.evidence_retriever import EvidenceRetriever
from agent.rules_engine import RulesEngine
from agent.visual_retriever import VisualRetriever

from retrieval.retriever import DocumentRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_EVIDENCE_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "evidence_enriched.json"
)


class ContextBuilder:

    VALID_RETRIEVAL_MODES = {
        "structured",
        "semantic",
        "hybrid",
        "none",
    }

    def __init__(
        self,
        evidence_path=DEFAULT_EVIDENCE_PATH,
        manifest_path=None,
        index_dir=None,
        retrieval_mode="hybrid",
        top_k=3,
        device="cpu",
    ):

        if retrieval_mode not in self.VALID_RETRIEVAL_MODES:

            raise ValueError(
                f"Invalid retrieval mode: {retrieval_mode}"
            )

        if type(top_k) is not int or top_k <= 0:

            raise ValueError(
                "top_k must be a positive integer"
            )

        self.retrieval_mode = retrieval_mode
        self.top_k = top_k

        self.skill_loader = SkillLoader()

        self.evidence_retriever = EvidenceRetriever(
            path=evidence_path,
            skill_loader=self.skill_loader,
        )

        self.rules_engine = RulesEngine(
            skill_loader=self.skill_loader,
        )

        if manifest_path is None:

            self.visual_retriever = VisualRetriever()

        else:

            self.visual_retriever = VisualRetriever(
                manifest_path=manifest_path
            )

        self.document_retriever = None

        if retrieval_mode != "none":

            if index_dir is None:

                self.document_retriever = (
                    DocumentRetriever(device=device)
                )

            else:

                self.document_retriever = (
                    DocumentRetriever(
                        index_dir=index_dir,
                        device=device,
                    )
                )

        self.document_cache = {}

        self._validate_alignment()

    def _validate_alignment(self):

        numerical_ids = (
            self.evidence_retriever.get_repetition_ids()
        )

        visual_ids = (
            self.visual_retriever.get_repetition_ids()
        )

        if numerical_ids != visual_ids:

            raise ValueError(
                "Numerical and visual repetition IDs "
                "do not match"
            )

        numerical_video = (
            self.evidence_retriever.get_video_metadata()
        )

        visual_video = (
            self.visual_retriever.get_metadata()["video"]
        )

        for field in ["width", "height", "fps"]:

            if numerical_video[field] != visual_video[field]:

                raise ValueError(
                    f"Video metadata mismatch: {field}"
                )

        for rep_id in numerical_ids:

            repetition = (
                self.evidence_retriever.get_repetition(
                    rep_id
                )
            )

            timing = repetition["timing"]

            expected_frames = {
                "start": timing["start_frame"],
                "bottom": timing["bottom_frame"],
                "end": timing["end_frame"],
            }

            visual_rep = (
                self.visual_retriever.get_repetition(
                    rep_id
                )
            )

            for phase, expected_frame in (
                expected_frames.items()
            ):

                reference = visual_rep["phases"].get(
                    phase
                )

                if reference is None:

                    raise ValueError(
                        f"Missing phase: {rep_id}, {phase}"
                    )

                if reference["frame_id"] != expected_frame:

                    raise ValueError(
                        f"Frame alignment mismatch: "
                        f"{rep_id}, {phase}"
                    )

            for phase, reference in (
                visual_rep["phases"].items()
            ):

                frame_id = reference["frame_id"]

                if not (
                    timing["start_frame"]
                    <= frame_id
                    <= timing["end_frame"]
                ):

                    raise ValueError(
                        f"Frame outside repetition: {frame_id}"
                    )

    def _build_query(self, criterion):

        return (
            f"{criterion['name']}. "
            f"{criterion['standard']} "
            "Relevant technique requirements, "
            "exceptions and limitations."
        )

    def _retrieve_document_context(
        self,
        criterion_id,
    ):

        if criterion_id in self.document_cache:

            return self.document_cache[criterion_id]

        criterion = self.skill_loader.get_criterion(
            criterion_id
        )

        query = self._build_query(criterion)

        if self.retrieval_mode == "none":

            passages = []

        elif self.retrieval_mode == "structured":

            passages = (
                self.document_retriever.retrieve_structured(
                    criterion_id
                )
            )

        elif self.retrieval_mode == "semantic":

            passages = self.document_retriever.search(
                query=query,
                top_k=self.top_k,
            )

        elif self.retrieval_mode == "hybrid":

            passages = (
                self.document_retriever.retrieve_hybrid(
                    criterion_id=criterion_id,
                    query=query,
                    top_k=self.top_k,
                )
            )

        result = {
            "query": query,

            "retrieval_mode": self.retrieval_mode,

            "passages": passages,
        }

        self.document_cache[criterion_id] = result

        return result

    def _build_criterion_context(
        self,
        rep_id,
        criterion,
        image_registry,
        document_registry,
    ):

        criterion_id = criterion["id"]

        evidence = self.evidence_retriever.get_evidence(
            rep_id,
            criterion_id,
        )

        rule_result = self.rules_engine.assess(
            evidence
        )

        document_context = (
            self._retrieve_document_context(
                criterion_id
            )
        )

        visual_images = (
            self.visual_retriever.get_criterion_images(
                rep_id,
                criterion_id,
            )
        )

        frame_ids = []

        for image in visual_images:

            frame_id = image["frame_id"]

            if frame_id not in image_registry:

                raise ValueError(
                    f"Unregistered frame: {frame_id}"
                )

            frame_ids.append(frame_id)

        document_references = []

        for passage in document_context["passages"]:

            chunk_id = passage["chunk_id"]

            # Similarity depends on the criterion query,
            # so it belongs to the reference rather than
            # the shared document registry.

            shared_passage = {
                key: value

                for key, value in passage.items()

                if key != "similarity"
            }

            if chunk_id not in document_registry:

                document_registry[chunk_id] = (
                    shared_passage
                )

            elif document_registry[chunk_id] != shared_passage:

                raise ValueError(
                    f"Inconsistent document chunk: {chunk_id}"
                )

            document_references.append({
                "chunk_id": chunk_id,

                "similarity": passage.get(
                    "similarity"
                ),
            })

        return {
            "rep_id": rep_id,

            "criterion_id": criterion_id,

            "criterion_name": criterion["name"],

            "standard": criterion["standard"],

            "assessment_mode": (
                criterion["assessment_mode"]
            ),

            "deterministic_assessment": rule_result,

            "evidence_quality": {
                "has_measurements": (
                    evidence["has_measurements"]
                ),

                "all_paths_available": (
                    evidence["all_paths_available"]
                ),

                "missing_paths": (
                    evidence["missing_paths"]
                ),

                "null_paths": (
                    evidence["null_paths"]
                ),
            },

            "visual_evidence": {
                "available": bool(frame_ids),

                "frame_ids": frame_ids,

                "references": visual_images,
            },

            "document_evidence": {
                "query": document_context["query"],

                "retrieval_mode": (
                    document_context["retrieval_mode"]
                ),

                "chunk_references": document_references,
            },

            "skill_citations": (
                self.skill_loader.get_citations(
                    criterion_id
                )
            ),

            "limitation": criterion["limitation"],

            "reference_feedback": criterion["feedback"],
        }

    def build_repetition_context(self, rep_id):

        repetition = (
            self.evidence_retriever.get_repetition(
                rep_id
            )
        )

        images = (
            self.visual_retriever.get_repetition_images(
                rep_id
            )
        )

        image_registry = {
            image["frame_id"]: image
            for image in images
        }

        document_registry = {}

        criteria_context = []

        for criterion in (
            self.skill_loader.get_all_criteria()
        ):

            context = self._build_criterion_context(
                rep_id=rep_id,
                criterion=criterion,
                image_registry=image_registry,
                document_registry=document_registry,
            )

            criteria_context.append(context)

        return {
            "schema_version": "1.0",

            "rep_id": rep_id,

            "timing": repetition["timing"],

            "skill": self.skill_loader.get_metadata(),

            "video": (
                self.evidence_retriever.get_video_metadata()
            ),

            "retrieval_configuration": {
                "mode": self.retrieval_mode,
                "top_k": self.top_k,
            },

            "criteria": criteria_context,

            "image_registry": images,

            "document_registry": list(
                document_registry.values()
            ),

            "limitations": list(
                dict.fromkeys(
                    repetition.get("limitations", [])
                    + repetition.get(
                        "temporal", {}
                    ).get("limitations", [])
                    + self.visual_retriever.get_metadata()[
                        "limitations"
                    ]
                )
            ),

            "context_statistics": {
                "criteria_count": len(criteria_context),

                "unique_images": len(image_registry),

                "unique_document_chunks": len(
                    document_registry
                ),

                "document_references": sum(
                    len(
                        item["document_evidence"][
                            "chunk_references"
                        ]
                    )
                    for item in criteria_context
                ),

                "image_references": sum(
                    len(
                        item["visual_evidence"][
                            "frame_ids"
                        ]
                    )
                    for item in criteria_context
                ),
            },
        }

    def build_all_contexts(self):

        return [
            self.build_repetition_context(rep_id)

            for rep_id in (
                self.evidence_retriever.get_repetition_ids()
            )
        ]