SQUATLENS - FAST SCORE MVP
=========================

Install this update on top of the previous consumer report / coach update.
The archive contains complete files, not partial snippets. Extract to the
SquatLens project root (E:\Squatlens), NOT the backend directory.

Stop the backend and frontend first. Back up any existing files with the
same names. None of the original reference PDF, skill YAML, document index,
original pipeline, pose/tracking services, or storage.py is overwritten.

Added:
  backend/agent/movement_score.py
  backend/services/fast_pipeline.py
  backend/scripts/test_movement_score.py
  backend/scripts/test_fast_pipeline.py
Replaced:
  backend/main.py
  backend/agent/consumer_report.py
  backend/agent/consumer_coach.py
  frontend/src/App.tsx
  frontend/src/App.css

Run tests (from backend with your existing environment active):
  python -m scripts.test_movement_score
  python -m scripts.test_fast_pipeline
  python -m scripts.test_consumer_update
Start backend:
  python -m uvicorn main:app --host 127.0.0.1 --port 8000
Start frontend in another window:
  cd E:\Squatlens\frontend
  npm run build
  npm run dev

The Fast score mode is the default. It uses pose estimation, repetition
segmentation, barbell tracking and the existing evidence/temporal metrics,
then immediately computes a provisional movement score. It skips keyframe
extraction, embedding retrieval, multimodal reasoning and formal assessment.
Optional Visual and Full AI modes still call the original pipeline.
The on-demand coach reads saved results and defaults to deterministic answers.

MVP SCORING RULE (configurable constants in agent/movement_score.py):
  Equal credit for each eligible check; score = 100 * passed / eligible.
  A rep needs at least three eligible checks including knee bend and torso.
  Pass requires score >= 75, the knee-bend target, supported segmentation,
  and no validated reference failure. Every accepted rep must pass for a
  session pass; excluded candidates prevent a session pass.
  Unavailable/estimated-only checks are not failures and are not scored.
  The original reference verdicts are displayed separately and not modified.
  All movement cutoffs are provisional MVP targets, not validated squat
  correctness, injury risk, or reference compliance thresholds.

Check                                  Target
Estimated knee flexion                 >= 110 degrees
Additional early-ascent forward lean   <= 10 degrees
Early ascent movement                  Hip and shoulder both rise
Projected heel-to-toe angle range      <= 10 degrees
Verified bar lateral span/descent      <= 10 percent

Coverage guard: >=90% for the relevant landmark measurements. Current bar
identity is not independently verified, so typical plate estimates appear as
"Estimate only"; the tracking and overlay are still computed. The bar check
will count only when existing quality and identity metadata support it.
Midfoot, knee alignment, stance, and other criteria remain part of the original
reference assessment, not invented score inputs.

The depth target is motivated by descriptive knee-flexion categories in
Straub & Powers (2024), A Biomechanical Review of the Squat Exercise:
Implications for Clinical Practice: https://doi.org/10.26603/001c.94600
Knee flexion is NOT reference depth (hip crease below top of knee).
The other cutoffs were selected as engineering starting points, not reported
as literature-validated limits. The supplied PDF/YAML remain the source for
the reference criteria; no external paper or new standard replaces them.

BENCHMARK:
Analyze the same 7-second video using Fast score, then view Details -> Stage
timings. Compare total_seconds and the stage timings to your old run. The old
saved run had approximately 5.5s pose, 18.5s tracking, 2.2s retrieval, and
40.2s assessment. Fast mode eliminates the last two and keyframe extraction;
tracking and annotated video encoding still take real time. No speed claim
is guaranteed without a new local benchmark. Do not downsample or skip tracking
until verifying its effect on accuracy.

Validated here: nine score tests; one fast pipeline contract test using
mocked CV stages; eleven preexisting report tests; API route smoke test and
TypeScript/Vite build. The actual local video/MediaPipe/Ollama pipeline
and Windows filesystem cannot be exercised in this environment.
