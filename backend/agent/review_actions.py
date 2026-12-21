
REVIEW_ACTIONS = {
    "squat_depth": {
        "review_bottom": (
            "Review the detected bottom position and "
            "compare the hip crease with the top of "
            "the patella."
        ),
        "improve_depth_visibility": (
            "Use a stationary side-view recording "
            "with the hip crease and knee clearly "
            "visible."
        ),
    },

    "vertical_bar_path": {
        "review_trajectory": (
            "Review the annotated plate trajectory "
            "during descent and ascent for horizontal "
            "movement relative to the vertical direction."
        ),
        "verify_plate_tracking": (
            "Inspect the plate-centre annotations "
            "and verify that tracking remains consistent "
            "throughout the repetition."
        ),
    },

    "midfoot_alignment": {
        "review_midfoot_offset": (
            "Compare the projected bar path with the "
            "estimated midfoot position throughout "
            "the repetition."
        ),
        "verify_balance_context": (
            "Review the recording with the full foot "
            "visible and consider barbell load and "
            "camera perspective before judging balance."
        ),
    },

    "back_angle": {
        "review_torso_change": (
            "Review changes in torso inclination "
            "between the bottom position and early ascent."
        ),
        "review_torso_context": (
            "Consider body proportions, bar placement "
            "and movement phase when reviewing torso "
            "inclination rather than targeting a fixed angle."
        ),
    },

    "hip_drive": {
        "review_hip_coordination": (
            "Review the coordination of hip and shoulder "
            "movement during early ascent using the "
            "annotated recording."
        ),
        "review_hip_trajectory": (
            "Inspect the estimated hip trajectory around "
            "the bottom and early ascent, accounting for "
            "camera perspective and landmark uncertainty."
        ),
    },

    "foot_contact": {
        "review_peak_heel_frame": (
            "Inspect the frame with the maximum estimated "
            "relative heel elevation change and check "
            "whether the heel visibly separates from "
            "the floor."
        ),
        "improve_floor_visibility": (
            "Use a recording that clearly shows the "
            "entire shoe and its contact with the floor "
            "throughout the repetition."
        ),
    },
}


def get_review_actions(criterion_id):

    actions = REVIEW_ACTIONS.get(
        criterion_id,
        {},
    )

    return [
        {
            "action_id": action_id,
            "text": text,
        }
        for action_id, text in actions.items()
    ]


def resolve_review_action(
    criterion_id,
    action_id,
):

    actions = REVIEW_ACTIONS.get(
        criterion_id,
        {},
    )

    if action_id not in actions:

        raise ValueError(
            f"Unsupported review action "
            f"{action_id} for {criterion_id}"
        )

    return actions[action_id]
