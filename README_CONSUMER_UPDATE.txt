SQUATLENS AI - CONSUMER EXPERIENCE UPDATE
========================================

Install into the existing project, NOT into a new project.
The archive contains complete replacement/new files with backend/ and frontend/
directories. It was prepared from your uploaded squatlens_consumer_source.zip.

1. Stop both the backend and frontend dev servers (Ctrl+C).

2. Back up your existing files, e.g. in PowerShell:

   cd E:\Squatlens
   $backup = "E:\Squatlens\consumer_backup_" + (Get-Date -Format yyyyMMdd_HHmmss)
   New-Item -ItemType Directory -Path $backup | Out-Null
   Copy-Item backend\main.py "$backup\main.py"
   Copy-Item frontend\src\App.tsx "$backup\App.tsx"
   Copy-Item frontend\src\App.css "$backup\App.css"

3. Save squatlens_consumer_update.zip to a real folder on your PC.
   If downloaded to Downloads, verify the path first:

   $zip = "$HOME\Downloads\squatlens_consumer_update.zip"
   Test-Path $zip

   Only if True:

   Expand-Archive -Path $zip -DestinationPath "E:\Squatlens" -Force

   If False, locate the actual downloaded file in File Explorer, then set
   $zip to its actual path, or choose it interactively:

   Add-Type -AssemblyName System.Windows.Forms
   $picker = New-Object System.Windows.Forms.OpenFileDialog
   $picker.Filter = "ZIP archives (*.zip)|*.zip"
   if ($picker.ShowDialog() -eq "OK") {
       Expand-Archive -Path $picker.FileName -DestinationPath "E:\Squatlens" -Force
   }

4. From the project root, activate the existing virtual environment and
   restart the backend:

   cd E:\Squatlens
   .\.venv\Scripts\Activate.ps1
   cd backend
   python -m scripts.test_consumer_update
   ollama list
   $env:COACH_MODEL = "qwen3-vl:2b-instruct"
   python -m uvicorn main:app --host 127.0.0.1 --port 8000

   Use the model tag that actually appears in ollama list. If you don't have
   qwen3-vl:2b-instruct yet, select another compatible installed model (or
   turn off local AI in Coach options). Ollama must be running for AI routing.
   The coach can fall back to saved-evidence answers. The default timeout
   for a local coach model call is 25 seconds; COACH_TIMEOUT can override it.
   No paid API key is required.

5. In a separate PowerShell terminal:

   cd E:\Squatlens\frontend
   npm run build
   npm run dev

   Open the local URL printed by Vite (usually http://localhost:5173).
   No new frontend packages are required. The supplied App.tsx uses ES2020
   compatible syntax and the existing Vite/React dependencies.

6. Demo checklist:
   - Open an existing analysis using the job ID from your earlier run
     (e.g., 8a2a18ab26854b23a4683896f24c3c5f if it still exists).
     Expand "Open an existing analysis", paste ID, select Open.
   - Otherwise upload a video with Quick selected in Analysis options.
   - Look for the overall conclusion and the What went well, What to work on,
     and Focus for your next set sections.
   - Click a rep moment to seek the annotated video. Existing plate tracking
     and pose overlays are preserved.
   - Ask "How was my squat depth?" or "How was my squat depth in rep 2?"
     and follow up "Why?" in the AI Coach tab.
   - Confirm that cited PDF page links and rep moment buttons work.
   - Turn off local AI in Coach options to compare the fast saved-evidence
     response, which does not call Ollama.
   - Use Details to inspect raw evidence, timings, skill and warnings.

FILES
-----
backend/main.py                          replacement (from your supplied main)
backend/agent/consumer_report.py         NEW
backend/agent/consumer_coach.py          NEW
backend/scripts/test_consumer_update.py  NEW
frontend/src/App.tsx                    replacement
frontend/src/App.css                    replacement

No changes to pipeline.py, rules_engine.py, validator.py, pose models,
tracking service, retrieval index, skills YAML, package.json or data.
The original coaching_summary and validated findings remain in result.json.
GET /api/results/{job_id} adds consumer_report dynamically, without rewriting
the stored result. Old completed jobs can therefore use the new interface.
New endpoint: POST /api/jobs/{job_id}/chat.
The chat takes a question, optional previous topic/rep and use_ai flag.
The local LLM classifies the question into a bounded topic; the answer is
assembled from validated findings, reference standards, and approved cues.
It cannot directly rewrite or fabricate technique verdicts.

MVP INTERPRETATION POLICY
-------------------------
- The reference is low-bar back squat. The document-based technique rules
  and validation remain authoritative.
- Only supported rep segments and validated findings with resolved evidence
  contribute to confirmed technique checks. Unknown is neither pass nor fail.
- The overall positive form headline requires at least 60% of the full
  criterion-by-rep grid to be confirmed, 80% pass rate among confirmed checks,
  at least three distinct confirmed criteria, supported segments throughout,
  and no confirmed failed checks. These are provisional product rules,
  not reference-defined or externally validated clinical thresholds.
  The current validator restricts definitive criteria, so this headline may
  be unreachable until more reliable evidence/criteria are implemented.
- Positive movement consistency: at least two supported reps, timing spread
  (max-min)/mean <= 15%; bottom knee/torso angle spread <= 10 degrees with
  applicable landmark/measurement quality requirements. Torso coverage >=90%.
  These metrics assess repeatability, NOT correct form.
- Plate tracking remains estimated and identity may be unverified. No
  trajectory compliance claim is inferred just from tracking coverage.
- The coach is intentionally a constrained, evidence-grounded MVP, not an
  unrestricted conversational trainer. It does not diagnose pain or injuries.
- The app is intended for local development. Public product deployment would
  need authentication, job ownership, rate limiting, video retention/deletion,
  privacy review and further accuracy testing.

VERIFICATION
------------
11 Python regression tests passed, including unknown results, uncertain reps,
unverified plate, low coverage, missing quality, rep follow-up and mocked
local AI routing/fallback. The original saved 2-rep result was replayed:
8.27% timing spread, 1.84 degree knee angle spread and 2.18 degree torso
angle spread, 22 not-confirmed form checks. Consumer headline:
"Nice work keeping your reps consistent."
TypeScript check and Vite production build passed using the supplied package
manifest and a temporary Vite entry point. API route smoke test passed using
real JobStorage, saved synthetic evidence, and stubbed pipeline/model imports.
Browser smoke test passed in headless Chromium with mocked API responses:
upload, reopen original saved result, overview, coach, details, and mobile
layout. The video endpoint was mocked, so live playback was not tested here.
A complete live Windows pipeline and live Ollama chat must still be verified
on your PC. The test suite does not validate biomechanical accuracy.
