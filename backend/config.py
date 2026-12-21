
import os

from pathlib import Path
from dotenv import load_dotenv



# ==========================================
# TEMPORAL SMOOTHING CONFIGURATION
# ==========================================

MEDIAN_WINDOW_SECONDS = 5 / 30

SAVGOL_WINDOW_SECONDS = 11 / 30

SAVGOL_POLYORDER = 2


# ==========================================
# REPETITION DETECTION CONFIGURATION
# ==========================================

STANDING_ANGLE = 160.0

DESCENT_ANGLE = 150.0

MIN_REP_EXCURSION = 30.0

BOTTOM_REVERSAL = 15.0

MIN_REP_DURATION = 0.6

MAX_REP_DURATION = 30.0


# ==================================================
# PROJECT PATHS
# ==================================================

BACKEND_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = BACKEND_DIR.parent

ROOT_DIR = PROJECT_ROOT
BASE_DIR = PROJECT_ROOT

load_dotenv(BACKEND_DIR / ".env")


# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

APP_NAME = "SquatLens AI"
APP_VERSION = "1.0.0"

API_HOST = "127.0.0.1"
API_PORT = 8000

CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


# ==================================================
# STORAGE CONFIGURATION
# ==================================================

DATA_DIR = PROJECT_ROOT / "data"

MODELS_DIR = PROJECT_ROOT / "models"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"

JOBS_DIR = OUTPUTS_DIR / "jobs"

DOCUMENTS_DIR = DATA_DIR / "documents"

SKILLS_DIR = BACKEND_DIR / "skills"

KEYFRAMES_DIR = OUTPUTS_DIR / "keyframes"

CONTEXTS_DIR = OUTPUTS_DIR / "contexts"

ASSESSMENTS_DIR = OUTPUTS_DIR / "assessments"

RETRIEVAL_INDEX_DIR = OUTPUTS_DIR / "retrieval"


# Backward-compatible directory names

OUTPUT_DIR = OUTPUTS_DIR

MODEL_DIR = MODELS_DIR

SAMPLE_VIDEO_PATH = DATA_DIR / "squat.mp4"

VIDEO_PATH = SAMPLE_VIDEO_PATH


# ==================================================
# MODEL CONFIGURATION
# ==================================================

POSE_MODEL_PATH = (
    MODELS_DIR / "pose_landmarker_full.task"
)

# Backward-compatible model path

MODEL_PATH = POSE_MODEL_PATH

POSE_LANDMARKER_MODEL_PATH = POSE_MODEL_PATH

NUM_POSES = 1

MIN_POSE_DETECTION_CONFIDENCE = 0.5

MIN_POSE_PRESENCE_CONFIDENCE = 0.5

MIN_TRACKING_CONFIDENCE = 0.5


# ==================================================
# LANDMARK QUALITY CONFIGURATION
# ==================================================

MIN_VISIBILITY = 0.6
MIN_PRESENCE = 0.6

VISIBILITY_THRESHOLD = MIN_VISIBILITY
PRESENCE_THRESHOLD = MIN_PRESENCE

LANDMARK_VISIBILITY_THRESHOLD = MIN_VISIBILITY
LANDMARK_PRESENCE_THRESHOLD = MIN_PRESENCE

# Backward compatibility with quality_validator.py

MIN_LANDMARK_VISIBILITY = MIN_VISIBILITY
MIN_LANDMARK_PRESENCE = MIN_PRESENCE

# ==================================================
# VIDEO CONFIGURATION
# ==================================================

SUPPORTED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".webm",
}

MAX_VIDEO_SIZE_MB = int(
    os.getenv("MAX_VIDEO_SIZE_MB", "100")
)

MAX_VIDEO_SIZE_BYTES = (
    MAX_VIDEO_SIZE_MB * 1024 * 1024
)

MAX_VIDEO_DURATION_SECONDS = float(
    os.getenv("MAX_VIDEO_DURATION_SECONDS", "60")
)

# Backward-compatible duration names

MAX_VIDEO_DURATION = MAX_VIDEO_DURATION_SECONDS

MAX_DURATION_SECONDS = MAX_VIDEO_DURATION_SECONDS


# ==================================================
# BARBELL TRACKING CONFIGURATION
# ==================================================

DEFAULT_TRACKING_MODE = "hybrid"

TRACKING_DETECTION_INTERVAL = 10


# ==================================================
# DOCUMENT AND SKILL CONFIGURATION
# ==================================================

DOCUMENT_PATH = (
    DOCUMENTS_DIR
    / "AI_Engineer_Hiring_Assignment.pdf"
)

SKILL_PATH = (
    SKILLS_DIR / "squat_standards.yaml"
)

REFERENCE_PAGE_OFFSET = 3


# ==================================================
# RETRIEVAL CONFIGURATION
# ==================================================

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

EMBEDDING_DEVICE = "cpu"

CHUNK_SIZE = 350

CHUNK_OVERLAP = 50

DEFAULT_RETRIEVAL_MODE = "hybrid"

DEFAULT_RETRIEVAL_TOP_K = 3


# ==================================================
# LLM CONFIGURATION
# ==================================================

LLM_PROVIDER = os.getenv(
    "LLM_PROVIDER", "ollama"
)

OLLAMA_HOST = os.getenv(
    "OLLAMA_HOST",
    "http://localhost:11434",
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen3-vl:2b",
)

OLLAMA_NUM_CTX = int(
    os.getenv("OLLAMA_NUM_CTX", "8192")
)

OLLAMA_NUM_PREDICT = int(
    os.getenv("OLLAMA_NUM_PREDICT", "4096")
)

OLLAMA_TEMPERATURE = float(
    os.getenv("OLLAMA_TEMPERATURE", "0")
)

OLLAMA_TIMEOUT = float(
    os.getenv("OLLAMA_TIMEOUT", "600")
)


# ==================================================
# SELECTIVE VISUAL INFERENCE
# ==================================================

VISUAL_ENABLED = (
    os.getenv("VISUAL_ENABLED", "true")
    .lower()
    in {"true", "1", "yes"}
)

VISUAL_NUM_CTX = int(
    os.getenv("VISUAL_NUM_CTX", "4096")
)

VISUAL_NUM_PREDICT = int(
    os.getenv("VISUAL_NUM_PREDICT", "2048")
)


# ==================================================
# JOB PROCESSING CONFIGURATION
# ==================================================

MAX_CONCURRENT_JOBS = 1


# ==================================================
# DIRECTORY INITIALIZATION
# ==================================================

def initialize_directories():

    directories = [
        DATA_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        JOBS_DIR,
        DOCUMENTS_DIR,
        KEYFRAMES_DIR,
        CONTEXTS_DIR,
        ASSESSMENTS_DIR,
        RETRIEVAL_INDEX_DIR,
    ]

    for directory in directories:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


initialize_directories()
