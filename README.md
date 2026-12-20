# SquatLens AI

A local-first computer vision application for reviewing side-view barbell squats. SquatLens transforms a short exercise recording into an annotated video, repetition-level measurements, structured feedback against a supplied reference, and optional follow-up guidance.

**Status:** Time-boxed hiring-assignment MVP. This is a movement-review tool, not a validated coaching, injury-risk, or competition-judging system.

**Build notes:** [BUILD_NOTES.md](BUILD_NOTES.md) — decisions, challenges, experiments, test evidence, latency, costs, AI usage, and improvement opportunities.

## 1. Problem and scope

A lifter may know the principles of a low-bar back squat but find it difficult to inspect their own movement from a video. SquatLens makes the visible evidence easier to examine: it detects repetitions, estimates body landmarks and barbell trajectories, highlights relevant moments, and explains what can and cannot be assessed.

The project is based on the supplied `AI_Engineer_Hiring_Assignment.pdf`. The original reference remains unchanged. Its extracted criteria are stored in a separate, inspectable YAML skill with source page mappings and explicit evidence limitations. Generic model-generated squat advice is not treated as the reference.

The MVP prioritizes a working upload → analysis → annotation → feedback flow over production-level measurement accuracy, hosting, user accounts, live inference, and exhaustive technique classification.

## 2. What the application does

- Accepts a short video through a React interface; reports upload, processing progress, completion, and failure.
- Detects body landmarks with MediaPipe and identifies multiple repetitions, including estimated bottom positions.
- Tracks the visible weight plate using hybrid detection/tracking and produces playable video annotations.
- Extracts temporal evidence: joint angles, torso variation, early-ascent coordination, foot orientation, projected bar displacement, and midfoot alignment.
- Exposes a document-grounded assessment path with structured per-repetition findings, original reference pages, evidence frames, explanations, and uncertainties.
- Offers a fast, clearly separate provisional movement score and plain-English review suggestions.
- Provides an optional coach that answers follow-up questions from saved evidence without rerunning the video pipeline.
- Saves artifacts per analysis job for inspection, debugging, and reproducibility.

## 3. Analysis modes

| Mode | What runs | Purpose |
|---|---|---|
| **Fast score** (default; API `quick`) | Pose, repetition detection, plate tracking, evidence, temporal measurements, deterministic movement score | Responsive consumer screening; no generative inference or per-repetition document retrieval |
| **Visual review** (API `detailed`) | Original reference-grounded pipeline, selected keyframes, optional local visual observation, structured rules and validation | **Use this mode for the assignment's document-based assessment demonstration** |
| **Full AI review** (API `full`) | Visual review plus optional grounded model reasoning on eligible evidence | Additional interpretation; slowest mode |

The Fast score mode reads the original skill metadata but **does not execute the full reference assessment**. A passing movement score is not an assertion that the original reference criteria were met. Original-reference verdicts remain separate. In Visual and Full review, environment settings control whether the optional visual and reasoning steps actually execute; deterministic assessment remains available if inference fails.

## 4. Architecture

```mermaid
flowchart TD
    A[React + TypeScript UI] --> B[FastAPI upload and job status]
    B --> C[Video validation]
    C --> D[MediaPipe pose landmarks]
    D --> E[Smoothing and repetition segmentation]
    E --> F[Hybrid plate tracking and annotation]
    F --> G[Evidence construction and temporal analysis]
    G --> H{Analysis mode}
    H -->|Fast score| I[Provisional deterministic score]
    H -->|Visual or Full review| J[Keyframes and document-grounded context]
    K[Original PDF] --> L[YAML skill and passage index]
    L --> J
    J --> M[Rules and optional local Qwen observations]
    M --> N[Assessment validator]
    N --> O[Validated reference findings]
    I --> P[Consumer report]
    O --> P
    G --> Q[FFmpeg playable annotated video]
    P --> R[Job result JSON]
    Q --> R
    R --> A
    R --> S[On-demand saved-evidence coach]
    S --> A
```

### Critical path

1. Validate extension, file size, media metadata, and duration.
2. Estimate pose landmarks; record landmark visibility and presence where available.
3. Smooth movement signals, identify candidate repetitions, and check temporal completeness and corroborating motion.
4. Initialize and track the visible plate; distinguish detected, tracked, and unavailable observations. Render pose and plate overlays.
5. Build per-repetition evidence and temporal features, with quality metadata and timestamp references.
6. Either score the supported movement proxies directly or assemble document-grounded contexts and assess the original reference criteria.
7. Validate formal findings, write JSON artifacts, and encode browser-compatible annotated playback with FFmpeg.
8. Present the report and allow the user to inspect evidence or ask a follow-up question.

### Technology stack

| Layer | Choice |
|---|---|
| Frontend | React, TypeScript, Vite |
| API | Python, FastAPI, Uvicorn, Pydantic |
| Pose estimation | MediaPipe Pose Landmarker Full |
| Computer vision | OpenCV; hybrid plate detection/tracking |
| Signal processing | NumPy, SciPy; median/Savitzky–Golay smoothing and peak-based segmentation |
| Reference processing | PyMuPDF, YAML skill, page-aware text chunks |
| Retrieval | Sentence Transformers, BAAI/bge-small-en-v1.5, NumPy similarity search |
| Optional local AI | Ollama, `qwen3-vl:2b-instruct` |
| Video encoding | FFmpeg, H.264/MP4 output |
| Storage | Local per-job directories and JSON; single-worker queue |

No custom pose or language model is trained in this MVP. It combines pretrained ML with conventional computer vision, numerical signals, deterministic rules, and optional local inference.

## 5. Reference-grounded assessment

The reusable skill is located at `backend/skills/squat_standards.yaml` (v1.1 in the inspected source). Each criterion carries a stable ID, a standard, source pages, expected evidence, assessment mode, limitations, and feedback. The skill's printed reference page numbers are offset by three PDF pages to account for the assignment introduction.

| Criterion | Printed reference page(s) | Side-view support |
|---|---|---|
| Squat depth | 2, 15 | Joint-centre depth proxy; exact hip crease/patella not guaranteed |
| Vertical bar path | 6, 7 | Projected plate trajectory; identity and perspective checks |
| Midfoot alignment | 8–11 | Projected plate/midfoot offset; not combined centre of mass |
| Back angle | 9, 22, 35 | Estimated torso inclination and early-ascent variation |
| Hip drive | 22, 23, 35 | Relative hip/shoulder displacement |
| Foot contact | 22 | Estimated heel/toe geometry; not direct floor contact |
| Knee alignment | 19, 20, 35 | Not reliably assessable from side view |
| Stance | 14, 19, 20 | Width and toe orientation unavailable from this view |
| Eye gaze | 23–26 | Actual gaze direction not established |
| Bar placement | 13, 29, 30 | Required scapular landmarks not available |
| Rack height | 26, 27 | Setup and unracking not assessed |

Formal outcomes are `meets`, `does_not_meet`, and `cannot_assess`. An unassessable finding is not a failed squat. A valid JSON response is not proof that a visual observation is factually correct.

The detailed pipeline combines structured skill criteria and relevant PDF passages with trusted measurement evidence. Selective visual observations may supplement depth and foot-contact review. The validator checks structure, criterion and evidence references, verdict eligibility, and the connection to supporting evidence rather than relying on an unconstrained language-model conclusion.

## 6. Provisional movement score

The fast scoring engine resides in `backend/agent/movement_score.py`. Its thresholds are deliberately separate from the supplied reference:

| Proxy check | MVP target |
|---|---|
| Estimated knee flexion | At least 110 degrees |
| Additional forward torso lean during early ascent | At most 10 degrees |
| Hip and shoulder movement during early ascent | Both move upwards |
| Projected heel-to-toe inclination range | At most 10 degrees |
| Verified plate lateral span relative to vertical descent | At most 10% |

Relevant measurement coverage is required to be at least 90%. Unsupported, missing, or estimated-only measurements do not count in the denominator.

```text
movement score = 100 × checks within target / eligible checks
```

A repetition passes the movement screen only if:

- its segmentation is supported;
- at least three checks are eligible, including the knee-bend and torso checks;
- the knee-bend target is met and the score is at least **75/100**;
- no validated original-reference finding for that repetition contradicts the pass.

Every accepted repetition must pass for a session pass; uncertain or excluded candidates prevent an unqualified session pass. Plate tracking remains active, but an unverified plate identity cannot earn score credit. Session-level status and the mean of eligible repetition scores are separate.

**These are provisional product heuristics, not document requirements or validated correctness thresholds.** The 110-degree target is motivated by descriptive knee-flexion categories in [Straub & Powers (2024)](https://doi.org/10.26603/001c.94600), not a universal pass/fail definition. The original reference's hip-crease/patella depth criterion is not replaced by a knee angle. Other numeric cutoffs are engineering starting points for calibration.

## 7. Repository layout

The following is a logical map of the principal implemented files and folders, not an exhaustive filesystem listing.

```text
Squatlens/
├── backend/
│   ├── main.py                       # FastAPI endpoints and job execution
│   ├── config.py                     # Paths, limits, model settings
│   ├── services/
│   │   ├── pipeline.py               # Original reference-based pipeline
│   │   ├── fast_pipeline.py          # Fast CV + measurement score
│   │   ├── pose_service.py
│   │   ├── rep_service.py
│   │   ├── tracking_service.py
│   │   └── storage.py
│   ├── biomechanics/                 # Motion signals, smoothing, rep quality
│   ├── analysis/                     # Evidence, temporal features, keyframes
│   ├── retrieval/                    # Document embedding and retrieval
│   ├── agent/
│   │   ├── skill_loader.py
│   │   ├── context_builder.py
│   │   ├── rules_engine.py
│   │   ├── visual_observer.py
│   │   ├── grounded_reasoner.py
│   │   ├── assessor.py
│   │   ├── validator.py
│   │   ├── movement_score.py
│   │   ├── consumer_report.py
│   │   └── consumer_coach.py
│   ├── skills/squat_standards.yaml
│   └── scripts/                      # Pipeline and regression tests
├── frontend/
│   ├── package.json
│   └── src/App.tsx, App.css
├── data/
│   └── documents/AI_Engineer_Hiring_Assignment.pdf
├── models/pose_landmarker_full.task
├── outputs/
│   ├── retrieval/                    # Document index
│   └── jobs/<job_id>/                # Inputs and generated artifacts
├── README.md
└── BUILD_NOTES.md
```

## 8. Local setup

### Prerequisites

- Python 3.11 (the development environment used Windows and a Python virtual environment).
- Node.js 20 / npm 10 (tested development versions).
- FFmpeg available on PATH.
- MediaPipe Pose Landmarker Full model file, downloaded from the [official model page](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker).
- The original reference PDF and corresponding YAML skill at the configured paths.
- For Visual/Full review: the generated document index and local Ollama model (optional AI observations can otherwise fall back).

### Backend

From the repository root, on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
cd backend
```

Install the repository's pinned dependency list if present:

```powershell
python -m pip install -r requirements.txt
```

If the current repository does not yet include a dependency manifest, the known principal Python packages are `mediapipe`, `opencv-contrib-python` (or the compatible OpenCV package from the working environment), `numpy`, `scipy`, `fastapi`, `uvicorn[standard]`, `python-multipart`, `pydantic`, `python-dotenv`, `PyYAML`, `sentence-transformers`, `PyMuPDF`, and `ollama`. Install from the working environment's exact lock file for reproducibility; avoid installing multiple competing OpenCV wheels. `fitz` is imported from PyMuPDF, not the unrelated package named fitz.

Before publishing, export the known-working environment's versions from the active project venv:

```powershell
python -m pip freeze > requirements-lock.txt
```

Use that lock for a fresh install if a complete requirements list is not present. It was not possible to verify the entire local Windows dependency manifest from the shared code snapshots.

Ensure these assets are present relative to the root:

```text
models/pose_landmarker_full.task
data/documents/AI_Engineer_Hiring_Assignment.pdf
backend/skills/squat_standards.yaml
outputs/retrieval/chunks.json
outputs/retrieval/embeddings.npy
outputs/retrieval/index_metadata.json
```

The three retrieval artifacts are required for the original reference review, not fast scoring. Rebuild them together with the repository's document-index generation script if the original PDF/chunks/index change; the retriever verifies index consistency. Include the existing index (if redistribution is authorized) or the exact ingestion command in the final repository so reviewers can reproduce it. The index generator's filename/CLI was not available in the inspected source snapshot; do not guess the command.

For optional local inference:

```powershell
ollama pull qwen3-vl:2b-instruct
ollama list
```

Create `backend/.env` with environment variable names and non-secret local settings if needed:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen3-vl:2b-instruct
VISUAL_ENABLED=true
REASONING_ENABLED=true
REASONING_MODEL=qwen3-vl:2b-instruct
COACH_MODEL=qwen3-vl:2b-instruct
OLLAMA_TIMEOUT=600
VISUAL_NUM_CTX=4096
VISUAL_NUM_PREDICT=2048
COACH_TIMEOUT=25
MAX_VIDEO_SIZE_MB=100
MAX_VIDEO_DURATION_SECONDS=60
```

The fast scoring path does not require Ollama. Ensure Ollama is running for optional inference. Do not commit credentials or private `.env` files.

From `backend/`:

```powershell
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health) or the [Swagger UI](http://127.0.0.1:8000/docs). Check `pose_model_available`, `skill_available`, `ffmpeg_available`, and (for formal reviews) `retrieval_index_available`.

### Frontend

Open another terminal at the repository root:

```powershell
cd frontend
npm ci
npm run build
npm run dev
```

If the repository has not committed a package lock file, use `npm install` rather than `npm ci`. Open [http://localhost:5173](http://localhost:5173). The API base defaults to `http://127.0.0.1:8000`; if required, set `VITE_API_URL` in the frontend environment.

### Recording requirements

The default limits are 100 MB and 60 seconds; supported extensions are MP4, MOV, AVI, and WEBM (actual codec decoding still depends on the runtime). For the most useful result, choose a stationary near-side view, good lighting, one person, visible shoulders/hips/knees/ankles/feet and near-side plate, and complete standing-to-standing repetitions. Keep the camera, framing, and orientation constant during baseline tests.

## 9. API reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Runtime/model/skill/index/FFmpeg availability and upload limits |
| POST | `/api/analyze` | Multipart file + `analysis_mode=quick\|detailed\|full`; returns job ID / HTTP 202 |
| GET | `/api/jobs/{job_id}` | Job status, progress, message, elapsed time, warnings/errors |
| GET | `/api/results/{job_id}` | Completed structured analysis and consumer report |
| GET | `/api/videos/{job_id}` | Browser-playable annotated MP4 |
| GET | `/api/skills` | Inspect reusable original-reference skill |
| GET | `/api/reference` | View original PDF |
| POST | `/api/jobs/{job_id}/chat` | Ask the saved-evidence coach; JSON question, optional AI and follow-up context |

Example request after starting the backend:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/analyze" `
    -F "file=@E:\Squatlens\data\squat.mp4" `
    -F "analysis_mode=detailed"
```

Poll `/api/jobs/<returned-job-id>` until completed, then open the result and video endpoints. For the quick MVP screen use `analysis_mode=quick`.

`include_visual` is a legacy upload option; the current interface uses `analysis_mode`. The coach accepts a JSON `question` (1–500 characters), `use_ai` (default false), and optional `previous_topic` / `previous_rep`.

## 10. Evidence and diagnostics

Completed jobs store their input, status, results, and artifacts under `outputs/jobs/<job_id>/`. Typical artifacts include:

- `status.json`, `result.json`
- `pose_data.json`, `rep_analysis.json`
- `barbell_tracking.json`, `barbell_annotated.mp4`, `annotated.mp4`
- `evidence.json`, `evidence_enriched.json`
- Detailed/full mode: keyframe manifest, contexts, and assessment artifacts where generated

Inspect the saved evidence rather than judging the tracker from a coverage percentage alone. Track coverage measures availability, not whether the correct object was tracked. Results expose stage timings and tracking/segmentation warnings. The Fast mode intentionally does not generate detailed-mode keyframes or formal assessment records.

## 11. Testing and demonstration

Run the available regression scripts from `backend/`:

```powershell
python -m scripts.test_plate_initializer
python -m scripts.test_tracking_quality
python -m scripts.test_evidence_quality_integration
python -m scripts.test_downstream_quality
python -m scripts.test_rep_quality
python -m scripts.test_consumer_update
python -m scripts.test_movement_score
python -m scripts.test_fast_pipeline
```

The earlier end-to-end script is `python -m scripts.test_pipeline`. Use the current local script's configured input and mode; the upload-based app demonstration is the primary acceptance test.

**Assignment demonstration:** run the common sample from page 1 of the assignment and at least one additional challenging video in **Visual review**, show the actual annotated output, check a few landmark/plate positions manually, inspect source-linked per-repetition findings, and explain why some are inconclusive. Then show Fast score on the same video with its separate meaning.

| Recording | Intended validation |
|---|---|
| Assignment's common sample | Repetition count, bottom frames, landmark placement, plate identity, timestamps, reference citations |
| Second clear side-view recording | Generalization beyond the original recording |
| Frontal/rear/oblique, occluded, or cropped recording | Uncertain tracking, unusable landmarks, rejected/uncertain repetitions, unavailable findings |
| Optional partial/incomplete movement | Do not inflate repetition count or score unsupported cycles |

Candidate download sources (not pre-labelled ground truth; inspect the clips before use):

- [Pexels — side-view barbell squats, Tima Miroshnichenko (21 s)](https://www.pexels.com/video/side-view-of-a-man-doing-barbell-squats-5319759/)
- [Wikimedia Commons — barbell back squat demonstration, Your Move (14 s, CC BY-SA 4.0)](https://commons.wikimedia.org/wiki/File:Barbell_back_squat_exercise_demonstration.webm)
- [Pixabay — man performing barbell squats](https://pixabay.com/videos/man-barbell-squat-weightlifting-44005/)
- [Pexels — back-view gym squat candidate (14 s)](https://www.pexels.com/video/man-performing-squats-in-gym-with-equipment-35585574/) — deliberately use only as a viewpoint/assessability challenge, not a claim about the person's form.

Respect each media license and privacy; attribute sources where required, do not present stock footage as your own, and do not portray identifiable lifters negatively or imply their endorsement. See the [Pexels license](https://www.pexels.com/license/), [Pixabay license summary](https://pixabay.com/service/license-summary/), and Commons file license details. Keep only complete repetitions when trimming a video.

See [BUILD_NOTES.md](BUILD_NOTES.md) for observed regression outputs, measured latency, limitations, and evidence to attach before submission.

## 12. Limitations and deployment

- Single-camera 2D estimates cannot establish 3D joint kinematics, actual forces, exact anatomical depth, balance, or ground contact.
- Plate detection can confuse equipment/background circles; stable or high-coverage tracking is not identity proof. The current scoring path deliberately excludes unverified plate identity.
- The current numeric movement thresholds lack labelled-video calibration; no accuracy, injury-prevention, or universal correctness claim is made.
- Inconclusive reference assessments are expected when video evidence is insufficient. The system should prefer uncertainty to fabricated precision.
- Initial model loading, frame decoding, pose inference, tracking, optional inference, and video encoding contribute to processing latency. Fast mode eliminates retrieval and generative inference from the critical path, not the computer vision cost.
- Local job storage has no authentication, multi-tenant isolation, retention service, or production-grade queue. Do not expose the service publicly without access control, file validation, cleanup, privacy safeguards, resource limits, and threat modelling.
- The design uses pretrained models and an inspectable rule-based workflow with optional model-assisted routing/reasoning. It is not an autonomous general-purpose agent.

The reproducible local launch is the intended MVP deployment. Local inference avoids metered model calls and hosting infrastructure at the expense of hardware-dependent latency. Public cloud deployment was intentionally left out of the time-boxed scope.

## 13. References

1. Supplied `AI_Engineer_Hiring_Assignment.pdf` — authoritative requirements and squat technique reference. Do not substitute or publish the supplied material without permission.
2. [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker).
3. [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5).
4. [Straub RK, Powers CM. A Biomechanical Review of the Squat Exercise: Implications for Clinical Practice. IJSPT, 2024. DOI: 10.26603/001c.94600](https://doi.org/10.26603/001c.94600) — supplementary descriptive context, not the formal reference or validation of the MVP thresholds.

## 14. Project ownership

SquatLens was built as a time-boxed AI engineering assignment with AI-assisted implementation, debugging, and testing. The developer reviewed implementation decisions and actual outputs, prioritized transparent evidence, and corrected failure modes rather than treating successful execution as proof of correctness.

See [BUILD_NOTES.md](BUILD_NOTES.md) for the detailed retrospective and submission checklist.
