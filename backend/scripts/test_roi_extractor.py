
import numpy as np

from analysis.roi_extractor import ROIExtractor


def main():

    extractor = ROIExtractor()

    image = np.zeros(
        (1080, 608, 3),
        dtype=np.uint8,
    )

    cases = {
        "squat_depth": [
            (250, 500),
            (390, 530),
        ],
        "foot_contact": [
            (310, 800),
            (290, 840),
            (370, 845),
        ],
    }

    for criterion_id, points in cases.items():

        crop, metadata = extractor.extract(
            image=image,
            points=points,
            criterion_id=criterion_id,
        )

        x1, y1, x2, y2 = metadata[
            "bbox_xyxy"
        ]

        assert crop.size > 0

        assert crop.shape[0] == y2 - y1
        assert crop.shape[1] == x2 - x1

        assert 0 <= x1 < x2 <= 608
        assert 0 <= y1 < y2 <= 1080

        for x, y in metadata["crop_points"]:

            assert 0 <= x < crop.shape[1]
            assert 0 <= y < crop.shape[0]

        encoded = extractor.encode_jpeg(crop)

        assert len(encoded) > 0

        print("\nCriterion:", criterion_id)
        print("Crop shape:", crop.shape)
        print("Bounding box:", [x1, y1, x2, y2])
        print("JPEG bytes:", len(encoded))
        print("Validation: PASSED")

    print("\nROI EXTRACTOR TEST PASSED")


if __name__ == "__main__":
    main()
