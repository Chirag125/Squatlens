from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

POSE_MODEL_PATH = (
    MODEL_DIR / "pose_landmarker_full.task"
)

SAMPLE_VIDEO_PATH = DATA_DIR / "squat.mp4"
# Temporal smoothing configuration
MEDIAN_WINDOW_SECONDS = 5 / 30
SAVGOL_WINDOW_SECONDS = 11 / 30
SAVGOL_POLYORDER = 2

# Repetition detection configuration
STANDING_ANGLE = 160.0
DESCENT_ANGLE = 150.0
MIN_REP_EXCURSION = 30.0
BOTTOM_REVERSAL = 15.0

MIN_REP_DURATION = 0.6
MAX_REP_DURATION = 30.0

# MediaPipe configuration
MIN_POSE_DETECTION_CONFIDENCE = 0.5
MIN_POSE_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# Landmark quality thresholds
MIN_LANDMARK_VISIBILITY = 0.6
MIN_LANDMARK_PRESENCE = 0.6

# Initial video constraints
MAX_VIDEO_DURATION = 60

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)