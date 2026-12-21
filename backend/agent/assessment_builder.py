
from agent.schemas import RepetitionAssessment


class AssessmentBuilder:

    def __init__(self):

        self.visual_criteria = {
            "squat_depth",
            "foot_contact",
        }

    @staticmethod
    def _unique(items):

        return list(
            dict.fromkeys(
                item
                for item in items
                if item
            )
        )

    @staticmethod
    def _format_value(value):

        if isinstance(value, float):

            return f"{value:.2f}"

        return str(value)

    def _format_observations(
        self,
        observations,
    ):

        descriptions = []

        for item in observations:

            name = item["name"].replace(
                "_",
                " ",
            )

            value = self._format_value(
                item["value"]
            )

            unit = item.get("unit") or ""

            description = (
                f"{name.capitalize()}: "
                f"{value} {unit}"
            ).strip()

            interpretation = item.get(
                "interpretation"
            )

            if interpretation:

                description += (
                    f" ({interpretation})"
                )

            descriptions.append(description)

        return "; ".join(descriptions)

    @staticmethod
    def _get_document_ids(criterion):

        return list(
            dict.fromkeys(
                item["chunk_id"]
                for item in criterion[
                    "document_evidence"
                ]["chunk_references"]
            )
        )

    @staticmethod
    def _get_visual_result(
        criterion_id,
        visual_results,
    ):

        for result in visual_results:

            if criterion_id in result[
                "criterion_ids"
            ]:

                return result

        return None

    @staticmethod
    def _get_visual_failure(
        criterion_id,
        failures,
    ):

        for failure in failures:

            if criterion_id in failure[
                "criterion_ids"
            ]:

                return failure

        return None

    def _depth_observation(self, result):

        observation = result["observation"]

        hip = observation[
            "hip_crease_visibility"
        ]

        knee = observation[
            "knee_top_visibility"
        ]

        relation = observation[
            "depth_relation"
        ]

        uncertainties = []

        if hip == "clear" and knee == "clear":

            assessability = "clear"

        elif "out_of_frame" in (hip, knee):

            assessability = "unavailable"

        elif "occluded" in (hip, knee):

            assessability = "occluded"

        else:

            assessability = "partial"

        text = (
            f"Local VLM reports hip crease "
            f"visibility as {hip} and kneecap "
            f"visibility as {knee}."
        )

        if (
            assessability == "clear"
            and relation != "uncertain"
        ):

            text += (
                " Estimated hip crease relation "
                f"to the kneecap: {relation}."
            )

        else:

            uncertainties.append(
                "Exact anatomical depth cannot "
                "be established from the selected "
                "image."
            )

        uncertainties.append(
            "Local VLM observations are not "
            "independently verified anatomical "
            "measurements."
        )

        return {
            "visual_assessability": assessability,
            "visual_observation": text,
            "uncertainties": uncertainties,
        }

    def _foot_observation(self, result):

        observation = result["observation"]

        visibility = observation[
            "foot_visibility"
        ]

        contact = observation[
            "heel_contact"
        ]

        visibility_map = {
            "clear": "clear",
            "partial": "partial",
            "occluded": "occluded",
            "out_of_frame": "unavailable",
            "uncertain": "partial",
        }

        assessability = visibility_map[
            visibility
        ]

        text = (
            "Local VLM reports foot visibility "
            f"as {visibility}."
        )

        uncertainties = [
            "A single selected frame cannot "
            "establish continuous foot contact "
            "throughout the repetition."
        ]

        if (
            visibility == "clear"
            and contact != "uncertain"
        ):

            text += (
                " Heel contact: "
                f"{contact.replace('_', ' ')}."
            )

        else:

            uncertainties.append(
                "Heel-to-floor contact is not "
                "clearly established."
            )

        uncertainties.append(
            "Visual heel-contact observations "
            "are not independently verified."
        )

        return {
            "visual_assessability": assessability,
            "visual_observation": text,
            "uncertainties": uncertainties,
        }

    def build_finding(
        self,
        criterion,
        visual_results,
        failures,
        include_images,
    ):

        criterion_id = criterion[
            "criterion_id"
        ]

        deterministic = criterion[
            "deterministic_assessment"
        ]

        observations = deterministic.get(
            "observations",
            [],
        )

        measurement_names = self._unique([
            item["name"]
            for item in observations
        ])

        chunk_ids = self._get_document_ids(
            criterion
        )

        uncertainties = list(
            deterministic.get(
                "limitations",
                [],
            )
        )

        limitation = criterion.get(
            "limitation"
        )

        if limitation:

            uncertainties.append(limitation)

        reason = deterministic.get(
            "reason",
            "Insufficient evidence.",
        )

        explanation = reason

        numerical_description = (
            self._format_observations(
                observations
            )
        )

        if numerical_description:

            explanation += (
                "\n\nMeasured evidence: "
                + numerical_description
                + "."
            )

        feedback = (
            deterministic.get("feedback")
            or criterion.get("reference_feedback")
            or "Review the reference standard."
        )

        finding = {
            "criterion_id": criterion_id,

            # Preserve conservative deterministic
            # verdicts. Do not promote a VLM
            # observation into a definitive verdict.

            "verdict": deterministic.get(
                "verdict",
                "cannot_assess",
            ),

            "visual_assessability": "unavailable",

            "evidence_basis": (
                "numerical"
                if measurement_names
                else "insufficient"
            ),

            "confidence": "low",

            "visual_observation": (
                "No automated visual observation "
                "was performed for this criterion."
            ),

            "explanation": explanation,

            "feedback": feedback,

            "evidence": {
                "measurement_names": measurement_names,
                "frame_ids": [],
                "chunk_ids": chunk_ids,
            },

            "uncertainties": uncertainties,
        }

        if not include_images:

            finding["visual_observation"] = (
                "Visual inference was disabled."
            )

        elif criterion_id in self.visual_criteria:

            visual_result = self._get_visual_result(
                criterion_id,
                visual_results,
            )

            failure = self._get_visual_failure(
                criterion_id,
                failures,
            )

            if visual_result:

                allowed_frames = set(
                    criterion["visual_evidence"][
                        "frame_ids"
                    ]
                )

                frame_id = visual_result[
                    "frame_id"
                ]

                if frame_id not in allowed_frames:

                    raise ValueError(
                        f"Invalid visual frame "
                        f"{frame_id} for "
                        f"{criterion_id}"
                    )

                if criterion_id == "squat_depth":

                    visual = self._depth_observation(
                        visual_result
                    )

                else:

                    visual = self._foot_observation(
                        visual_result
                    )

                finding[
                    "visual_assessability"
                ] = visual[
                    "visual_assessability"
                ]

                finding[
                    "visual_observation"
                ] = visual[
                    "visual_observation"
                ]

                finding[
                    "uncertainties"
                ].extend(
                    visual["uncertainties"]
                )

                finding["evidence"][
                    "frame_ids"
                ] = [frame_id]

                finding["evidence_basis"] = (
                    "combined"
                    if measurement_names
                    else "visual"
                )

                finding["explanation"] += (
                    "\n\nVisual evidence: "
                    + visual["visual_observation"]
                )

                # Visual feedback supplements the
                # skill-derived feedback.

                if criterion_id == "squat_depth":

                    if visual[
                        "visual_assessability"
                    ] != "clear":

                        finding["feedback"] += (
                            " Record from a clear "
                            "side view where the "
                            "hip crease and knee "
                            "are visible."
                        )

                elif criterion_id == "foot_contact":

                    if visual[
                        "visual_assessability"
                    ] != "clear":

                        finding["feedback"] += (
                            " Keep the heel and "
                            "floor contact point "
                            "visible in the recording."
                        )

            elif failure:

                finding["visual_observation"] = (
                    "Local visual inference failed. "
                    "Deterministic evidence was retained."
                )

                finding["uncertainties"].append(
                    "Visual model output was unavailable."
                )

            else:

                finding["visual_observation"] = (
                    "No suitable visual evidence "
                    "frame was selected."
                )

        finding["uncertainties"] = self._unique(
            finding["uncertainties"]
        )

        return finding

    def build(
        self,
        context,
        visual_output=None,
        include_images=True,
    ):

        visual_output = visual_output or {}

        visual_results = visual_output.get(
            "observations",
            [],
        )

        failures = visual_output.get(
            "failures",
            [],
        )

        findings = []

        for criterion in context["criteria"]:

            finding = self.build_finding(
                criterion=criterion,
                visual_results=visual_results,
                failures=failures,
                include_images=include_images,
            )

            findings.append(finding)

        verdict_counts = {
            "meets": 0,
            "does_not_meet": 0,
            "cannot_assess": 0,
        }

        for finding in findings:

            verdict_counts[
                finding["verdict"]
            ] += 1

        numerical_count = sum(
            bool(
                item["evidence"][
                    "measurement_names"
                ]
            )
            for item in findings
        )

        visual_count = sum(
            bool(
                item["evidence"]["frame_ids"]
            )
            for item in findings
        )

        summary = (
            f"Repetition {context['rep_id']} "
            f"was evaluated against "
            f"{len(findings)} criteria. "
            f"Numerical evidence was available "
            f"for {numerical_count} criteria. "
            f"Automated visual observations were "
            f"available for {visual_count} criteria. "
            f"{verdict_counts['cannot_assess']} "
            f"criteria could not be conclusively "
            f"assessed."
        )

        strengths = [
            item["criterion_id"]
            for item in findings
            if item["verdict"] == "meets"
        ]

        improvement_priorities = [
            item["feedback"]
            for item in findings
            if item["verdict"] == "does_not_meet"
        ]

        limitations = list(
            context.get("limitations", [])
        )

        limitations.extend([
            "Numerical proxies do not establish "
            "exact anatomical compliance.",

            "Visual observations are generated "
            "from selected still frames.",

            "Local VLM observations are not "
            "independently verified.",

            "Retrieved passages are associated "
            "with criteria; citation validity "
            "does not establish claim entailment.",
        ])

        if failures:

            limitations.append(
                "One or more visual inference "
                "requests failed. Deterministic "
                "fallback was used."
            )

        assessment = RepetitionAssessment(
            rep_id=context["rep_id"],
            findings=findings,
            summary=summary,
            strengths=self._unique(strengths),
            improvement_priorities=self._unique(
                improvement_priorities
            ),
            limitations=self._unique(
                limitations
            ),
        )

        return assessment.model_dump(
            mode="json"
        )
