
import math

from copy import deepcopy


class RepetitionQualityEvaluator:

    # Provisional engineering heuristics.
    # These are NOT document-derived squat standards.

    MAX_RETURN_FRACTION = 2.0
    MIN_KNEE_COVERAGE = 0.8
    WEAK_KNEE_EXCURSION = 30.0

    @staticmethod
    def finite(value):

        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )

    def evaluate(self, repetition):

        segmentation = repetition.get(
            "segmentation", {}
        )

        knee = segmentation.get(
            "knee_evidence", {}
        )

        warnings = list(
            segmentation.get("warnings", [])
        )

        return_fraction = segmentation.get(
            "return_fraction"
        )

        knee_coverage = knee.get("coverage")
        knee_excursion = knee.get("excursion_deg")

        excessive_return = (
            self.finite(return_fraction)
            and return_fraction > self.MAX_RETURN_FRACTION
        )

        incomplete_knee = (
            not self.finite(knee_coverage)
            or knee_coverage < self.MIN_KNEE_COVERAGE
        )

        weak_knee = (
            not self.finite(knee_excursion)
            or knee_excursion < self.WEAK_KNEE_EXCURSION
        )

        if excessive_return:
            warnings.append(
                "Estimated ascent is disproportionately "
                "large relative to the preceding descent."
            )

        if weak_knee:
            warnings.append(
                "Limited knee excursion provides weak "
                "corroboration of an independent movement cycle."
            )

        suspicious = (
            excessive_return
            and incomplete_knee
            and weak_knee
        )

        if suspicious:
            status = "suspicious"

        elif warnings or (
            segmentation.get("quality") != "supported"
        ):
            status = "uncertain"

        else:
            status = "supported"

        return {
            "status": status,
            "eligible_for_assessment": not suspicious,

            "flags": {
                "excessive_return": excessive_return,
                "incomplete_knee_evidence": incomplete_knee,
                "weak_knee_excursion": weak_knee,
            },

            "warnings": list(dict.fromkeys(warnings)),

            "policy": {
                "maximum_return_fraction":
                    self.MAX_RETURN_FRACTION,

                "minimum_knee_coverage":
                    self.MIN_KNEE_COVERAGE,

                "weak_knee_excursion_deg":
                    self.WEAK_KNEE_EXCURSION,

                "purpose": (
                    "Movement segmentation quality only; "
                    "not squat technique compliance."
                ),
            },
        }

    def evaluate_all(self, repetitions):

        accepted = []
        excluded = []

        for candidate in repetitions:

            candidate = deepcopy(candidate)

            candidate["candidate_id"] = candidate["rep_id"]

            quality = self.evaluate(candidate)

            candidate["segmentation_validation"] = quality

            if quality["eligible_for_assessment"]:

                candidate["rep_id"] = len(accepted) + 1

                accepted.append(candidate)

            else:

                excluded.append(candidate)

        return {
            "candidate_count": len(repetitions),
            "accepted_count": len(accepted),
            "excluded_count": len(excluded),
            "repetitions": accepted,
            "excluded_candidates": excluded,
        }
