import cv2
import mediapipe as mp

from config import (
    POSE_MODEL_PATH,
    MIN_POSE_DETECTION_CONFIDENCE,
    MIN_POSE_PRESENCE_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE
)


LANDMARK_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index"
]


class PoseEstimator:

    def __init__(self, model_path=POSE_MODEL_PATH):

        options = mp.tasks.vision.PoseLandmarkerOptions(

            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),

            running_mode=(
                mp.tasks.vision.RunningMode.VIDEO
            ),

            num_poses=1,

            min_pose_detection_confidence=(
                MIN_POSE_DETECTION_CONFIDENCE
            ),

            min_pose_presence_confidence=(
                MIN_POSE_PRESENCE_CONFIDENCE
            ),

            min_tracking_confidence=(
                MIN_TRACKING_CONFIDENCE
            )
        )

        self.detector = (
            mp.tasks.vision.PoseLandmarker
            .create_from_options(options)
        )

        self.last_timestamp = -1

    def detect(self, frame, timestamp_ms):

        height, width = frame.shape[:2]

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = max(
            timestamp_ms,
            self.last_timestamp + 1
        )

        self.last_timestamp = timestamp_ms

        result = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        if not result.pose_landmarks:
            return None

        landmarks = result.pose_landmarks[0]

        output = {}

        for name, landmark in zip(
            LANDMARK_NAMES,
            landmarks
        ):

            output[name] = {
                "x": float(landmark.x * width),
                "y": float(landmark.y * height),
                "normalized_x": float(landmark.x),
                "normalized_y": float(landmark.y),
                "relative_z": float(landmark.z),
                "visibility": float(
                    landmark.visibility
                ),
                "presence": float(
                    landmark.presence
                ),
                "in_frame": (
                    0 <= landmark.x <= 1
                    and 0 <= landmark.y <= 1
                )
            }

        return output

    def close(self):
        self.detector.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()