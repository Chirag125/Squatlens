from copy import deepcopy


CRITERION_GROUPS = {
    "anatomical": [
        "squat_depth",
        "foot_contact",
    ],

    "barbell": [
        "vertical_bar_path",
        "midfoot_alignment",
    ],

    "temporal": [
        "hip_drive",
        "back_angle",
    ],

    "alignment": [
        "knee_alignment",
        "stance",
    ],

    "upper_body": [
        "eye_gaze",
        "bar_placement",
    ],

    "setup": [
        "rack_height",
    ],
}


class ContextSplitter:

    def __init__(self, groups=None):

        self.groups = groups or CRITERION_GROUPS

    def _validate_groups(self, context):

        expected = {
            criterion["criterion_id"]
            for criterion in context["criteria"]
        }

        assigned = [
            criterion_id
            for group in self.groups.values()
            for criterion_id in group
        ]

        if len(assigned) != len(set(assigned)):
            raise ValueError(
                "Duplicate criterion assignments"
            )

        missing = expected - set(assigned)
        unknown = set(assigned) - expected

        if missing or unknown:
            raise ValueError(
                f"Missing criteria: {missing}; "
                f"Unknown criteria: {unknown}"
            )

    def build_group(
        self,
        context,
        group_name,
        criterion_ids,
    ):

        criteria = [
            deepcopy(criterion)

            for criterion in context["criteria"]

            if criterion["criterion_id"]
            in criterion_ids
        ]

        frame_ids = set()
        chunk_ids = set()

        for criterion in criteria:

            frame_ids.update(
                criterion["visual_evidence"][
                    "frame_ids"
                ]
            )

            chunk_ids.update(
                reference["chunk_id"]

                for reference in criterion[
                    "document_evidence"
                ]["chunk_references"]
            )

        images = [
            deepcopy(image)

            for image in context["image_registry"]

            if image["frame_id"] in frame_ids
        ]

        documents = [
            deepcopy(document)

            for document in context[
                "document_registry"
            ]

            if document["chunk_id"] in chunk_ids
        ]

        if frame_ids != {
            image["frame_id"] for image in images
        }:
            raise ValueError(
                f"Missing images in {group_name}"
            )

        if chunk_ids != {
            document["chunk_id"]
            for document in documents
        }:
            raise ValueError(
                f"Missing chunks in {group_name}"
            )

        group_context = {
            **deepcopy(context),

            "group_name": group_name,

            "criteria": criteria,

            "image_registry": images,

            "document_registry": documents,

            "context_statistics": {
                "criteria_count": len(criteria),

                "unique_images": len(images),

                "unique_document_chunks": len(
                    documents
                ),

                "document_references": sum(
                    len(
                        criterion[
                            "document_evidence"
                        ]["chunk_references"]
                    )
                    for criterion in criteria
                ),

                "image_references": sum(
                    len(
                        criterion[
                            "visual_evidence"
                        ]["frame_ids"]
                    )
                    for criterion in criteria
                ),
            },
        }

        return group_context

    def split(self, context):

        self._validate_groups(context)

        return [
            self.build_group(
                context=context,
                group_name=group_name,
                criterion_ids=criterion_ids,
            )

            for group_name, criterion_ids
            in self.groups.items()
        ]