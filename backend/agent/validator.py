from collections import Counter

from agent.schemas import RepetitionAssessment


class AssessmentValidator:

    # These criteria cannot be conclusively assessed
    # using our current sparse-frame pipeline.
    RESTRICTED_CRITERIA = {
        "vertical_bar_path",
        "midfoot_alignment",
        "back_angle",
        "hip_drive",
        "knee_alignment",
        "stance",
        "eye_gaze",
        "bar_placement",
        "rack_height",
    }

    def __init__(self, context, include_images=True):

        self.context = context
        self.include_images = include_images

        self.criteria = {
            item["criterion_id"]: item
            for item in context["criteria"]
        }

        self.images = {
            item["frame_id"]: item
            for item in context["image_registry"]
        }

        self.documents = {
            item["chunk_id"]: item
            for item in context["document_registry"]
        }

    @staticmethod
    def _issue(
        criterion_id,
        code,
        message,
        severity="error",
    ):

        return {
            "criterion_id": criterion_id,
            "code": code,
            "message": message,
            "severity": severity,
        }

    def _validate_structure(self, assessment):

        issues = []

        if assessment["rep_id"] != self.context["rep_id"]:

            issues.append(
                self._issue(
                    None,
                    "rep_id_mismatch",
                    "Assessment repetition ID is incorrect.",
                )
            )

        expected = set(self.criteria)

        counts = Counter(
            finding["criterion_id"]
            for finding in assessment["findings"]
        )

        actual = set(counts)

        for criterion_id in sorted(expected - actual):

            issues.append(
                self._issue(
                    criterion_id,
                    "missing_criterion",
                    "Required criterion is missing.",
                )
            )

        for criterion_id in sorted(actual - expected):

            issues.append(
                self._issue(
                    criterion_id,
                    "unknown_criterion",
                    "Criterion does not exist in the skill.",
                )
            )

        for criterion_id, count in counts.items():

            if count > 1:

                issues.append(
                    self._issue(
                        criterion_id,
                        "duplicate_criterion",
                        "Criterion appears multiple times.",
                    )
                )

        return issues

    def _validate_references(
        self,
        finding,
        criterion,
    ):

        issues = []

        criterion_id = finding["criterion_id"]
        evidence = finding["evidence"]

        observations = criterion[
            "deterministic_assessment"
        ]["observations"]

        allowed_measurements = {
            observation["name"]
            for observation in observations
        }

        allowed_frames = (
            set(
                criterion["visual_evidence"]["frame_ids"]
            )
            if self.include_images
            else set()
        )

        allowed_chunks = {
            reference["chunk_id"]

            for reference in criterion[
                "document_evidence"
            ]["chunk_references"]
        }

        reference_groups = [
            (
                "measurement",
                evidence["measurement_names"],
                allowed_measurements,
            ),
            (
                "frame",
                evidence["frame_ids"],
                allowed_frames,
            ),
            (
                "chunk",
                evidence["chunk_ids"],
                allowed_chunks,
            ),
        ]

        for name, references, allowed in reference_groups:

            for reference in references:

                if reference not in allowed:

                    issues.append(
                        self._issue(
                            criterion_id,
                            f"invalid_{name}_reference",
                            f"Unsupported {name}: {reference}",
                        )
                    )

            if len(references) != len(set(references)):

                issues.append(
                    self._issue(
                        criterion_id,
                        f"duplicate_{name}_reference",
                        f"Repeated {name} references.",
                        severity="warning",
                    )
                )

        return issues

    def _validate_verdict(
        self,
        finding,
        criterion,
    ):

        issues = []

        criterion_id = finding["criterion_id"]

        verdict = finding["verdict"]

        visual = finding["visual_assessability"]

        basis = finding["evidence_basis"]

        evidence = finding["evidence"]

        deterministic = criterion[
            "deterministic_assessment"
        ]

        has_measurements = bool(
            evidence["measurement_names"]
        )

        has_frames = bool(
            evidence["frame_ids"]
        )

        if basis == "numerical" and not has_measurements:

            issues.append(
                self._issue(
                    criterion_id,
                    "missing_numerical_evidence",
                    "Numerical basis requires measurements.",
                )
            )

        if basis == "visual" and not has_frames:

            issues.append(
                self._issue(
                    criterion_id,
                    "missing_visual_evidence",
                    "Visual basis requires frame references.",
                )
            )

        if basis == "combined" and not (
            has_measurements and has_frames
        ):

            issues.append(
                self._issue(
                    criterion_id,
                    "missing_combined_evidence",
                    "Combined basis requires both modalities.",
                )
            )

        if not self.include_images:

            if visual != "unavailable":

                issues.append(
                    self._issue(
                        criterion_id,
                        "images_not_supplied",
                        "Visual assessment attempted without images.",
                    )
                )



        if criterion_id in {
            "vertical_bar_path",
            "midfoot_alignment",
        }:

            tracking_quality = deterministic.get(
                "tracking_quality", {}
            )

            reliability = tracking_quality.get(
                "reliability", "unavailable"
            )

            if reliability not in {"usable", "limited"}:

                if has_measurements or has_frames:

                    issues.append(
                        self._issue(
                            criterion_id,
                            "unreliable_tracking_evidence",
                            "Unreliable or unavailable tracking "
                            "cannot support technique observations.",
                        )
                    )

                if basis != "insufficient":

                    issues.append(
                        self._issue(
                            criterion_id,
                            "invalid_tracking_evidence_basis",
                            "Withheld tracking requires an "
                            "insufficient evidence basis.",
                        )
                    )


        if verdict == "cannot_assess":

            return issues

        if basis == "insufficient":

            issues.append(
                self._issue(
                    criterion_id,
                    "insufficient_evidence_verdict",
                    "Definitive verdict uses insufficient evidence.",
                )
            )

        if deterministic["verdict"] == "cannot_assess":

            if (
                visual != "clear"
                or not has_frames
                or basis not in {"visual", "combined"}
            ):

                issues.append(
                    self._issue(
                        criterion_id,
                        "unsupported_verdict_upgrade",
                        "Definitive verdict requires clear "
                        "and relevant visual evidence.",
                    )
                )

        if criterion_id in self.RESTRICTED_CRITERIA:

            issues.append(
                self._issue(
                    criterion_id,
                    "restricted_criterion",
                    "Current pipeline cannot establish "
                    "definitive compliance for this criterion.",
                )
            )

        if (
            criterion_id == "foot_contact"
            and verdict == "meets"
        ):

            issues.append(
                self._issue(
                    criterion_id,
                    "continuous_contact_not_established",
                    "Sparse keyframes cannot establish "
                    "continuous floor contact.",
                )
            )

        if (
            criterion_id == "squat_depth"
            and deterministic["verdict"] == "cannot_assess"
        ):

            bottom_frame = self.context[
                "timing"
            ]["bottom_frame"]

            if bottom_frame not in evidence["frame_ids"]:

                issues.append(
                    self._issue(
                        criterion_id,
                        "missing_bottom_frame",
                        "Depth assessment requires the bottom frame.",
                    )
                )

        return issues

    def _resolve_evidence(
        self,
        finding,
        criterion,
    ):

        evidence = finding["evidence"]

        observation_map = {
            observation["name"]: observation

            for observation in criterion[
                "deterministic_assessment"
            ]["observations"]
        }

        measurements = [
            observation_map[name]

            for name in dict.fromkeys(
                evidence["measurement_names"]
            )

            if name in observation_map
        ]

        frames = [
            self.images[frame_id]

            for frame_id in dict.fromkeys(
                evidence["frame_ids"]
            )

            if frame_id in self.images
        ]

        passages = []

        for chunk_id in dict.fromkeys(
            evidence["chunk_ids"]
        ):

            if chunk_id not in self.documents:
                continue

            document = self.documents[chunk_id]

            passages.append({
                "chunk_id": chunk_id,

                "document": document["document"],

                "reference_page": (
                    document["reference_page"]
                ),

                "pdf_page": document["pdf_page"],
            })

        return {
            "measurements": measurements,

            "frames": frames,

            "retrieved_passage_citations": passages,

            "skill_citations": criterion[
                "skill_citations"
            ],
        }

    def validate(self, assessment):

        # Validate schema even if this method is called
        # independently of the LLM assessor.

        assessment = (
            RepetitionAssessment
            .model_validate(assessment)
            .model_dump(mode="json")
        )

        issues = self._validate_structure(
            assessment
        )

        resolved_findings = []

        for finding in assessment["findings"]:

            criterion_id = finding["criterion_id"]

            if criterion_id not in self.criteria:
                continue

            criterion = self.criteria[criterion_id]

            reference_issues = self._validate_references(
                finding,
                criterion,
            )

            verdict_issues = self._validate_verdict(
                finding,
                criterion,
            )

            finding_issues = (
                reference_issues + verdict_issues
            )

            issues.extend(finding_issues)

            has_errors = any(
                issue["severity"] == "error"
                for issue in finding_issues
            )

            resolved = {
                **finding,

                "criterion_name": criterion[
                    "criterion_name"
                ],

                "standard": criterion["standard"],

                "timing": self.context["timing"],

                "validation_passed": not has_errors,

                "resolved_evidence": (
                    self._resolve_evidence(
                        finding,
                        criterion,
                    )
                    if not has_errors
                    else None
                ),
            }

            resolved_findings.append(resolved)

        error_count = sum(
            issue["severity"] == "error"
            for issue in issues
        )

        warning_count = sum(
            issue["severity"] == "warning"
            for issue in issues
        )

        return {
            "valid": error_count == 0,

            "error_count": error_count,

            "warning_count": warning_count,

            "issues": issues,

            "findings": resolved_findings,
        }