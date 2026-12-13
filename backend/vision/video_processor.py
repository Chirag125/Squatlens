import cv2
from pathlib import Path

from config import MAX_VIDEO_DURATION


class VideoProcessor:

    def __init__(self, video_path):

        self.video_path = Path(video_path)

        if not self.video_path.exists():
            raise FileNotFoundError(
                f"Video not found: {self.video_path}"
            )

        self.cap = cv2.VideoCapture(
            str(self.video_path)
        )

        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError("Unable to open video")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)

        self.frame_count = int(
            self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        self.width = int(
            self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        self.height = int(
            self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if self.fps <= 0 or self.frame_count <= 0:
            self.close()
            raise ValueError("Invalid video metadata")

        self.duration = self.frame_count / self.fps

        if self.duration > MAX_VIDEO_DURATION:
            self.close()
            raise ValueError(
                "Video exceeds maximum duration"
            )

    def get_metadata(self):

        return {
            "fps": self.fps,
            "frame_count": self.frame_count,
            "width": self.width,
            "height": self.height,
            "duration": self.duration
        }

    def read_frames(self):

        frame_index = 0

        while True:

            success, frame = self.cap.read()

            if not success:
                break

            timestamp_ms = round(
                frame_index * 1000 / self.fps
            )

            yield frame_index, timestamp_ms, frame

            frame_index += 1

    def close(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()