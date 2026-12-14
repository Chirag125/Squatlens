import math

from agent.skill_loader import SkillLoader


class RulesEngine:

    def __init__(self, skill_loader=None):

        self.skill_loader = (
            skill_loader or SkillLoader()
        )

       
        self.handlers = {
    "squat_depth": self._assess_depth,
    "vertical_bar_path": self._assess_bar_path,
    "midfoot_alignment": self._assess_midfoot,
    "back_angle": self._assess_back_angle,
    "hip_drive": self._assess_hip_drive,
    "foot_contact": self._assess_foot_contact,
                        }

    @staticmethod
    def _valid_number(value):

        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )

    @staticmethod
    def _observation(
        name,
        value,
        unit,
        interpretation,
    ):

        return {
            "name": name,
            "value": value,
            "unit": unit,
            "interpretation": interpretation,
        }

    @staticmethod
    def _valid_coverage(value):

        return (
            RulesEngine._valid_number(value)
            and 0 < value <= 1
        )

    def _base_result(self, evidence):

        criterion = self.skill_loader.get_criterion(
            evidence["criterion_id"]
        )

        return {
            "rep_id": evidence["rep_id"],
            "criterion_id": criterion["id"],
            "criterion_name": criterion["name"],
            "standard": criterion["standard"],
            "assessment_mode": criterion[
                "assessment_mode"
            ],
            "assessability": "unavailable",
            "verdict": "cannot_assess",
            "timing": evidence["timing"],
            "measurements": evidence["measurements"],
            "observations": [],
            "reason": "",
            "limitations": [
                criterion["limitation"],
                *evidence.get("limitations", []),
            ],
            "feedback": criterion["feedback"],
            "citations": self.skill_loader.get_citations(
                criterion["id"]
            ),
        }

    @staticmethod
    def _insufficient(result, reason):

        result["assessability"] = "insufficient"
        result["verdict"] = "cannot_assess"
        result["reason"] = reason

        return result

    @staticmethod
    def _proxy_result(result, reason):

        result["assessability"] = "proxy_only"
        result["verdict"] = "cannot_assess"
        result["reason"] = reason

        return result

    def assess(self, evidence):

        result = self._base_result(evidence)

        mode = evidence["assessment_mode"]

        if mode == "unavailable":

            result["reason"] = (
                "The current video analysis pipeline "
                "does not provide sufficient measurements "
                "for this criterion."
            )

            return result

        if not evidence["all_paths_available"]:

            return self._insufficient(
                result,
                "Required evidence fields are missing "
                "or unavailable.",
            )

        handler = self.handlers.get(
            evidence["criterion_id"]
        )

        if handler is None:

            return self._insufficient(
                result,
                "No validated assessment rule exists "
                "for this criterion.",
            )

        return handler(evidence, result)

    def assess_all(self, evidence_list):

        return [
            self.assess(evidence)
            for evidence in evidence_list
        ]

    def _assess_hip_drive(self, evidence, result):

        measurements = evidence["measurements"]

        hip = measurements.get(
            "temporal.hip_drive.hip_rise_px"
        )

        shoulder = measurements.get(
            "temporal.hip_drive.shoulder_rise_px"
        )

        relative = measurements.get(
            "temporal.hip_drive.relative_rise_px"
        )

        horizontal = measurements.get(
            "temporal.hip_drive.hip_horizontal_delta_px"
        )

        coverage = measurements.get(
            "temporal.hip_drive.paired_coverage"
        )

        bottom_frame = measurements.get(
            "temporal.hip_drive.bottom_frame"
        )

        early_frame = measurements.get(
            "temporal.hip_drive.early_ascent_frame"
        )

        early_time = measurements.get(
            "temporal.hip_drive.early_ascent_time"
        )

        if not all(
            self._valid_number(value)
            for value in [
                hip,
                shoulder,
                relative,
                horizontal,
                early_time,
            ]
        ):

            return self._insufficient(
                result,
                "Invalid temporal hip drive measurements.",
            )

        if not self._valid_coverage(coverage):

            return self._insufficient(
                result,
                "Invalid hip and shoulder landmark coverage.",
            )

        # Verify the derived measurement is consistent.

        if not math.isclose(
            relative,
            hip - shoulder,
            abs_tol=1e-5,
        ):

            return self._insufficient(
                result,
                "Relative hip and shoulder rise is inconsistent.",
            )

        if not (
            type(bottom_frame) is int
            and type(early_frame) is int
            and bottom_frame == evidence["timing"]["bottom_frame"]
            and bottom_frame < early_frame
            <= evidence["timing"]["end_frame"]
            and evidence["timing"]["bottom_time"]
            <= early_time
            <= evidence["timing"]["end_time"]
        ):

            return self._insufficient(
                result,
                "Invalid early ascent interval.",
            )

        if relative > 0:

            interpretation = (
                "The estimated hip centre has greater "
                "upward displacement than the shoulder."
            )

        elif relative < 0:

            interpretation = (
                "The estimated shoulder has greater "
                "upward displacement than the hip centre."
            )

        else:

            interpretation = (
                "The estimated hip and shoulder have "
                "equal vertical displacement."
            )

        result["observations"].extend([

            self._observation(
                "hip_rise",
                hip,
                "px",
                "Projected upward displacement of the hip "
                "during early ascent. Negative values "
                "indicate downward displacement.",
            ),

            self._observation(
                "shoulder_rise",
                shoulder,
                "px",
                "Projected upward displacement of the shoulder.",
            ),

            self._observation(
                "relative_hip_shoulder_rise",
                relative,
                "px",
                interpretation,
            ),

            self._observation(
                "hip_horizontal_displacement",
                horizontal,
                "px",
                "Signed horizontal displacement of the hip "
                "in image coordinates.",
            ),

            self._observation(
                "landmark_pair_coverage",
                coverage * 100,
                "%",
                "Percentage of early ascent frames with "
                "usable hip and shoulder landmarks.",
            ),
        ])

        result["evidence_window"] = {
            "start_frame": bottom_frame,
            "end_frame": early_frame,
            "start_time": evidence["timing"]["bottom_time"],
            "end_time": early_time,
        }

        return self._proxy_result(
            result,
            "Projected hip and shoulder displacement "
            "describes early ascent coordination but does "
            "not independently establish correct hip drive.",
        )

    def _assess_depth(self, evidence, result):

        measurements = evidence["measurements"]

        depth = measurements.get(
            "biomechanics.bottom_metrics.depth_proxy_px"
        )

        hip = measurements.get(
            "quality.bottom_landmarks.hip"
        )

        knee = measurements.get(
            "quality.bottom_landmarks.knee"
        )

        if not self._valid_number(depth):

            return self._insufficient(
                result,
                "Invalid depth measurement.",
            )

        if not (
            isinstance(hip, dict)
            and isinstance(knee, dict)
            and hip.get("usable") is True
            and knee.get("usable") is True
        ):

            return self._insufficient(
                result,
                "Hip or knee landmark failed "
                "the landmark quality checks.",
            )

        if depth < 0:

            interpretation = (
                "The estimated hip joint centre is "
                "above the estimated knee joint centre."
            )

        elif depth > 0:

            interpretation = (
                "The estimated hip joint centre is "
                "below the estimated knee joint centre."
            )

        else:

            interpretation = (
                "The estimated joint centres "
                "are horizontally aligned."
            )

        result["observations"].append(
            self._observation(
                "depth_proxy",
                depth,
                "px",
                interpretation,
            )
        )

        return self._proxy_result(
            result,
            "Joint-centre measurements do not directly "
            "identify the hip crease and top of the patella.",
        )

    def _assess_bar_path(self, evidence, result):

        measurements = evidence["measurements"]

        horizontal = measurements.get(
            "barbell.horizontal_range_px"
        )

        vertical = measurements.get(
            "barbell.descent_vertical_px"
        )

        coverage = measurements.get(
            "barbell.coverage"
        )

        if not all(
            self._valid_number(value)
            for value in [
                horizontal,
                vertical,
                coverage,
            ]
        ):

            return self._insufficient(
                result,
                "Invalid barbell trajectory measurements.",
            )

        if (
            horizontal < 0
            or vertical <= 0
            or not 0 < coverage <= 1
        ):

            return self._insufficient(
                result,
                "Invalid trajectory range or coverage.",
            )

        result["observations"].extend([
            self._observation(
                "horizontal_range",
                horizontal,
                "px",
                "Horizontal range of the tracked "
                "plate centre during the repetition.",
            ),
            self._observation(
                "vertical_descent",
                vertical,
                "px",
                "Vertical descent of the tracked "
                "plate centre.",
            ),
            self._observation(
                "tracking_coverage",
                coverage * 100,
                "%",
                "Percentage of repetition frames "
                "with available plate tracking.",
            ),
            self._observation(
                "horizontal_to_descent_ratio",
                horizontal / vertical * 100,
                "%",
                "Full-repetition horizontal range "
                "relative to vertical descent distance.",
            ),
        ])

        return self._proxy_result(
            result,
            "The trajectory is projected into 2D, "
            "the plate centre approximates the bar axis, "
            "and the reference does not establish a "
            "numerical deviation tolerance.",
        )

    def _assess_midfoot(self, evidence, result):

        measurements = evidence["measurements"]

        rmse = measurements.get(
            "barbell.midfoot_rmse_px"
        )

        maximum = measurements.get(
            "barbell.max_abs_midfoot_offset_px"
        )

        coverage = measurements.get(
            "barbell.midfoot_coverage"
        )

        if not all(
            self._valid_number(value)
            for value in [
                rmse,
                maximum,
                coverage,
            ]
        ):

            return self._insufficient(
                result,
                "Invalid midfoot alignment measurements.",
            )

        if (
            rmse < 0
            or maximum < rmse
            or not 0 < coverage <= 1
        ):

            return self._insufficient(
                result,
                "Invalid midfoot offsets or coverage.",
            )

        result["observations"].extend([
            self._observation(
                "midfoot_rmse",
                rmse,
                "px",
                "Root mean square horizontal offset "
                "between the plate centre and midfoot.",
            ),
            self._observation(
                "maximum_midfoot_offset",
                maximum,
                "px",
                "Largest absolute projected "
                "horizontal midfoot offset.",
            ),
            self._observation(
                "midfoot_coverage",
                coverage * 100,
                "%",
                "Percentage of repetition frames "
                "with available alignment measurements.",
            ),
        ])

        return self._proxy_result(
            result,
            "Barbell load, camera perspective and "
            "combined centre of mass are unknown. "
            "Projected offset alone cannot establish "
            "whether balance is appropriate.",
        )

    def _assess_back_angle(self, evidence, result):

        measurements = evidence["measurements"]

        minimum = measurements.get(
            "biomechanics.min_back_angle"
        )

        bottom = measurements.get(
            "biomechanics.bottom_metrics.back_angle"
        )

        ascent_min = measurements.get(
            "temporal.torso.minimum"
        )

        ascent_max = measurements.get(
            "temporal.torso.maximum"
        )

        ascent_std = measurements.get(
            "temporal.torso.std"
        )

        early_change = measurements.get(
            "temporal.torso.early_ascent_change_deg"
        )

        coverage = measurements.get(
            "temporal.torso.coverage"
        )

        if not all(
            self._valid_number(value)
            for value in [
                minimum,
                bottom,
                ascent_min,
                ascent_max,
                ascent_std,
                early_change,
            ]
        ):

            return self._insufficient(
                result,
                "Invalid torso angle measurements.",
            )

        if not (
            0 <= minimum <= bottom <= 90
            and 0 <= ascent_min <= ascent_max <= 90
            and 0 <= ascent_std <= 45
            and -90 <= early_change <= 90
        ):

            return self._insufficient(
                result,
                "Torso measurements outside expected ranges.",
            )

        if not self._valid_coverage(coverage):

            return self._insufficient(
                result,
                "Invalid torso measurement coverage.",
            )

        if early_change > 0:

            interpretation = (
                "The estimated torso becomes more upright "
                "between the bottom and early ascent frames."
            )

        elif early_change < 0:

            interpretation = (
                "The estimated torso becomes more horizontal "
                "between the bottom and early ascent frames."
            )

        else:

            interpretation = (
                "No estimated torso angle change between "
                "the bottom and early ascent frames."
            )

        result["observations"].extend([

            self._observation(
                "minimum_back_angle",
                minimum,
                "degrees",
                "Minimum smoothed torso angle "
                "during the repetition.",
            ),

            self._observation(
                "bottom_back_angle",
                bottom,
                "degrees",
                "Smoothed torso angle at squat bottom.",
            ),

            self._observation(
                "minimum_ascent_angle",
                ascent_min,
                "degrees",
                "Minimum raw estimated torso angle "
                "during ascent.",
            ),

            self._observation(
                "maximum_ascent_angle",
                ascent_max,
                "degrees",
                "Maximum raw estimated torso angle "
                "during ascent.",
            ),

            self._observation(
                "ascent_angle_range",
                ascent_max - ascent_min,
                "degrees",
                "Range of estimated torso inclination "
                "during ascent.",
            ),

            self._observation(
                "ascent_angle_std",
                ascent_std,
                "degrees",
                "Overall variation in torso angle during "
                "ascent, not a direct instability measure.",
            ),

            self._observation(
                "early_ascent_angle_change",
                early_change,
                "degrees",
                interpretation,
            ),

            self._observation(
                "torso_measurement_coverage",
                coverage * 100,
                "%",
                "Percentage of ascent frames with "
                "available torso angle measurements.",
            ),
        ])

        return self._proxy_result(
            result,
            "Torso inclination depends on body proportions, "
            "bar placement and movement phase. Temporal "
            "angle variation does not independently establish "
            "incorrect technique.",
        )

    def _assess_foot_contact(self, evidence, result):

        measurements = evidence["measurements"]

        baseline = measurements.get(
            "temporal.foot.baseline_relative_heel_px"
        )

        peak = measurements.get(
            "temporal.foot.peak_relative_heel_change_px"
        )

        peak_frame = measurements.get(
            "temporal.foot.peak_frame"
        )

        peak_time = measurements.get(
            "temporal.foot.peak_time"
        )

        coverage = measurements.get(
            "temporal.foot.heel_coverage"
        )

        min_angle = measurements.get(
            "temporal.foot.inclination_deg.minimum"
        )

        max_angle = measurements.get(
            "temporal.foot.inclination_deg.maximum"
        )

        if not all(
            self._valid_number(value)
            for value in [
                baseline,
                peak,
                peak_time,
                min_angle,
                max_angle,
            ]
        ):

            return self._insufficient(
                result,
                "Invalid relative heel elevation measurements.",
            )

        if not self._valid_coverage(coverage):

            return self._insufficient(
                result,
                "Invalid heel landmark coverage.",
            )

        if not -90 <= min_angle <= max_angle <= 90:

            return self._insufficient(
                result,
                "Invalid projected foot inclination.",
            )

        if not (
            type(peak_frame) is int
            and evidence["timing"]["start_frame"]
            <= peak_frame
            <= evidence["timing"]["end_frame"]
            and evidence["timing"]["start_time"]
            <= peak_time
            <= evidence["timing"]["end_time"]
        ):

            return self._insufficient(
                result,
                "Peak heel elevation falls outside the repetition.",
            )

        result["observations"].extend([

            self._observation(
                "baseline_relative_heel_elevation",
                baseline,
                "px",
                "Median relative heel elevation near the "
                "start of the repetition.",
            ),

            self._observation(
                "peak_relative_heel_change",
                peak,
                "px",
                "Maximum change in relative heel elevation "
                "compared with the initial baseline.",
            ),

            self._observation(
                "minimum_foot_inclination",
                min_angle,
                "degrees",
                "Minimum projected heel-to-toe inclination.",
            ),

            self._observation(
                "maximum_foot_inclination",
                max_angle,
                "degrees",
                "Maximum projected heel-to-toe inclination.",
            ),

            self._observation(
                "heel_landmark_coverage",
                coverage * 100,
                "%",
                "Percentage of repetition frames with "
                "usable heel and toe landmarks.",
            ),
        ])

        result["evidence_location"] = {
            "frame_id": peak_frame,
            "timestamp": peak_time,
        }

        return self._proxy_result(
            result,
            "Relative heel elevation indicates changes "
            "in estimated foot geometry but does not "
            "directly establish loss of floor contact.",
        )