# SquatLens AI — Build Notes and Engineering Retrospective

**Developer:** Chirag Hegde  
**Scope:** Time-boxed AI engineering hiring assignment  
**Deliverable:** Working local-first prototype for reviewing side-view barbell squats

This document records the decisions, failures, tests, and limitations of the MVP. It intentionally distinguishes implemented functionality, observed results, and unverified plans.

## 1. Objective, scope, time and cost

The assignment asks for an application which accepts a side-view squat video, annotates the movement, and delivers repetition-level feedback against the supplied reference document. It values traceable evidence, handling of uncertainty, a working application, and sensible engineering trade-offs more than exhaustive feature coverage.

I aimed to demonstrate the complete flow on local hardware and build a reusable, document-derived assessment skill. I kept pose estimation, tracking, evidence construction, reference interpretation and consumer presentation separate enough to inspect incorrect outputs, but stopped adding layers once the core experience was working.

| Item | Actual / planned |
|---|---|
| Assignment time box | Approximately 4–6 hours, as stated in the brief |
| Actual active build time | **TO COMPLETE: enter the honest approximate number of active hours, including debugging, testing and revisions.** Do not report the target as the actual time. |
| Deployment | Local Windows workstation, FastAPI backend and Vite/React frontend |
| Build cost | **TO COMPLETE: confirm any paid API/cloud services used during development.** Local model inference has no metered external API fee. |
| Marginal per-video API cost | Approximately zero external inference/API cost for the final local path; hardware, electricity, model downloads and storage are not free. No measured electricity-cost estimate. |
| Hosting | No paid server required for the local demo. |
| Unfinished work | Ground-truth accuracy evaluation, independent plate identity verification, final fast-path performance benchmark, and production hardening |

The final local path uses pretrained models, existing hardware and no paid hosted inference dependency. No claim is made that the whole development process cost zero without confirming the actual expenses.

## 2. Architecture and key decisions

The implementation went through four broad stages: computer vision and segmentation, evidence and tracking reliability, document-grounded assessment, then application/presentation and performance simplification.

| Decision | Why I chose it | Trade-off / consequence |
|---|---|---|
| Python + MediaPipe Pose Landmarker Full | Pretrained pose model allowed rapid extraction of body landmarks without collecting or labelling training data | Inferred landmarks can be wrong or occluded; general-purpose joint centres do not precisely represent reference anatomy |
| OpenCV-based hybrid plate detection and tracking | A weight plate is often visually identifiable in a side view; periodic detection + tracking avoids requiring a custom trained detector for the MVP | Circular objects and equipment can produce false candidates. Drift and object identity remain critical limitations |
| Multi-signal repetition detection | A single knee-angle threshold is brittle under video noise, perspective and differing movement patterns. Hip/shoulder motion plus knee evidence can corroborate cycles | Poor pose estimates or partial movements still cause uncertainty; segmentation quality needs to be reported |
| Temporal smoothing | Reduces frame-level jitter before detecting the movement phases and calculating measurements | Oversmoothing can shift bottom frames or obscure brief movement; preserve original data, check timing |
| Separate evidence construction and quality metadata | Prevent unreliable measurements from becoming factual inputs to decision logic or the model | Extra code and artifacts, but debugging and auditing are substantially easier |
| YAML skill derived from the fixed PDF | Makes standards, page references, evidence requirements, and limitations inspectable and editable independently of model prompts | An explicit rule change may require implementing new evidence extraction; YAML alone cannot create unavailable measurements |
| Page-filtered semantic retrieval | Restrict passages to criterion-specific source pages, then use embeddings to choose relevant context | Retrieval cannot supply missing visual evidence; index generation/loading adds overhead |
| Small local Qwen vision-language model | Reduce dependence on paid APIs and accommodate local inference on limited hardware | Output validity and observation accuracy differ; small local inference can still dominate runtime |
| Rules before generative inference | Compute geometry and thresholds deterministically; use model only when appropriate for selected visual observations or grounded interpretation | Less flexible than a free-form agent, but more predictable and easier to validate |
| Explicit validator and deterministic fallback | Reject invalid schema, unsupported verdicts or fabricated evidence references and retain conservative results | Many criteria can remain inconclusive even when the video looks plausible |
| FastAPI + asynchronous job API | Video analysis is longer than a normal HTTP request. Job IDs and status polling make the UI responsive and debuggable | Single-worker in-process queue is not robust to crashes, multiple workers or heavy concurrent load |
| React + consumer-oriented results | Users need a clear conclusion, specific evidence moments and one or two useful next actions, not simply engineering diagnostics | More interface work than a notebook, but delivers the required product experience |
| Fast score separate from original-reference review | Expensive retrieval/LLM calls were not necessary for basic numeric proxy measurements. A provisional screen provides quick feedback | Fast score is not a formal document assessment; use Visual/Full review when demonstrating the assignment requirement |
| Coach reads saved evidence | Avoid running pose, tracking or retrieval again for each user follow-up; optional model selects a safe topic | Narrow scope: cannot answer arbitrary medical/personal training questions or independently establish new findings |

**The two different meanings of “pass” are important.** The original three-way reference verdict is determined by document-grounded evidence and validation. The final UI also exposes a provisional 75/100 movement-score target, with a minimum evidence gate and the original-reference findings kept separate. The source PDF was not changed and the engineering thresholds are not represented as the PDF's requirements.

### Simplification lesson

I initially treated document retrieval, multimodal reasoning and assessment as part of every analysis. Stage-level timing made clear that some of those operations provided little benefit for direct geometric checks. I moved the basic measurement score onto a fast path and retained the complete reference assessment as an explicit mode. This is a deliberate scope/latency decision, not a removal of the assignment's reference capability.

The hybrid retriever is specifically a **criterion-page filter followed by semantic ranking**, not a claim that a BM25/vector fusion algorithm was implemented. The AI component is a constrained workflow/tool-based reasoning layer, not an autonomous agent with unrestricted decision-making.

## 3. Problems encountered and how they were addressed

| Problem / observed symptom | Investigation and decision | Remaining limitation |
|---|---|---|
| Model output reached generation limit | Early `qwen3-vl:2b` visual requests failed with length termination. Inspected diagnostics, benchmarked the instruct variant with structured JSON and disabled thinking; retained fallback behavior. | Schema-valid output can still be wrong or uncertain; small model capacity and latency |
| All criteria returned `cannot_assess` despite pipeline success | Separated technical execution success from technique assessment. Validated inputs and preserved proxy measurements instead of forcing a positive verdict. Added a separate provisional score and user-friendly review cues. | Reference coverage remains limited; the score is not ground-truth technique accuracy |
| Hip/knee landmarks not equivalent to anatomical depth | Compared the exact supplied depth standard to available MediaPipe points. Kept joint-centre relation and knee flexion as proxies rather than claiming hip-crease visibility. | More suitable camera/anatomical landmark model or human review required |
| Poor/inconsistent weight plate tracking | Iterated detection/tracking, added stable candidate initialization, rejected ambiguous/expired hypotheses, and measured coverage, radius consistency, jumps and gaps. | Correct object identity is not independently guaranteed; an unverified trajectory is not a valid score input |
| Tracking quality existed but was not propagated | Verified actual imported modules and searched for missing quality metadata in rules/retrieval. Integrated tracking reliability into evidence and downstream gating; tested suppression of unreliable values. | Quality flags are engineering checks rather than ground-truth accuracy |
| A negative displacement was described as upward movement | Integration test failed on signed interpretation. Corrected the wording for downward movement and relative hip/shoulder displacement, then reran the test. | 2D pixels describe projected movement; not direct forces or lifting mechanics |
| Difficult recording produced suspicious extra repetition | Compared segmentation outputs on original and difficult recordings. Changed candidate validation to accept supported cycles, mark uncertain ones, and exclude weakly corroborated candidates. | Segmentation regression covers a small sample, not a diverse labelled benchmark |
| Reported video count differed from decoded frames | Logged reported vs decoded frame count and processed available frames instead of hiding the discrepancy. | Root cause of the three missing records in the original clip was not established |
| Seven-second clips took much longer than expected | Instrumented individual stages; pose and plate tracking were significant, but model calls dominated. Added a fast CV-only scoring path, lazy-loaded the expensive original assessment path and used saved evidence for coaching. | Fresh end-to-end benchmark of the latest fast mode still required; tracking and encode remain |
| Windows `WinError 5` replacing `status.json` | A status update collided with polling around an atomic file replacement. Earlier storage code used temporary files; the latest API serializes status-file reads and writes with a process-local lock. | This does not provide multi-process/distributed locking; verify repeated Windows upload/poll cycles locally |
| API startup failed on missing imports | Traced `sentence_transformers`, `fitz` and `ollama` missing dependencies in the active venv; installed the relevant Python libraries and verified health. | Pin the final working dependency manifest for clean installs |
| Frontend encoding and TypeScript build failures | Repaired corrupted Unicode, diagnosed unsupported `replaceAll` target, used compatible replacements, verified the frontend build. | Keep UTF-8 files and test production build on clean checkout |
| Technical UI not useful to a nontechnical lifter | Moved diagnostics into details, added summary, what went well, what to review, score and a separate follow-up coach. | Needs user testing with a coach/lifter for clarity and trust |

## 4. What I verified

The following are development observations from logged pipeline runs and regression tests. They are **not an accuracy study**.

### Original recording

- A saved original result processed a portrait recording with metadata duration 7.97 s (30 FPS, 239 reported frames, 236 decoded frame records). Two repetitions were detected.
- In an early end-to-end run the annotated video, pose data, repetition analysis, tracking, evidence, enriched evidence, and keyframe manifest all passed artifact validation. Formal result: 22 `cannot_assess` findings across 2 repetitions × 11 criteria. A successful pipeline does not mean technique was judged correct.
- One saved later run contained 23 detected, 205 tracked, and 8 unavailable plate observations out of 236 records. Availability is not plate-identity accuracy.
- Repetition-quality regression accepted both original candidates as supported, without quality warnings.
- Re-scoring a saved two-repetition result with the latest provisional engine produced 75/100 on both repetitions: three of four eligible movement checks met their targets. Foot inclination variation was approximately 13.8° and 16.3°; the unverified plate path was visible as an estimate and did not count. This was an **offline test of saved evidence**, not a freshly executed fast video-analysis benchmark.

### Difficult recording

- A prior deterministic end-to-end run reported three candidates, 33 inconclusive formal findings, 174 unavailable plate frames, 8 detected and 113 tracked frames; total time 15.3237 s. Visual inference and grounded reasoning were disabled.
- The repetition-quality regression subsequently accepted two uncertain candidates and excluded the suspicious candidate (excessive return plus weak knee excursion/incomplete knee evidence).
- The evidence-quality regression classified plate tracking as unreliable/unavailable in difficult candidates, withheld those bar-path/midfoot measurements from technique conclusions, and retained supported pose-derived observations where possible.
- Downstream regression verified that unavailable/unreliable tracking did not leak into reasoning payloads or invalid evidence references.

The earlier logs represent different versions of the pipeline. Do not present the earlier three-candidate full run as if it were the later two-candidate regression, or claim final-video results before rerunning the current version.

### Regression and smoke tests

| Test / validation | Observed result |
|---|---|
| Plate initializer: transient, stable, ambiguous, expired, missing candidates | Passed |
| Tracking quality: stable/verified, low coverage, radius inconsistency, jumps, gaps, unavailable, partial, invalid coordinates | Passed |
| Evidence integration: partial information, missing metadata, low paired midfoot coverage, signed displacement | Passed after correcting the signed-displacement interpretation |
| Downstream quality: suppress unreliable evidence, reject invalid references, preserve eligible measurements, isolate reasoning payload | Passed |
| Repetition quality: original 2/2 accepted; difficult 2/3 accepted (uncertain), 1 excluded | Passed |
| Existing consumer report / coach tests | 11 passed in the inspected code environment |
| Provisional movement-score tests | 9 passed (boundary, missing/invalid evidence, weak segmentation, bar identity, reference failure) |
| Fast-pipeline contract test | Passed with mocked CV stages; tests that original retrieval/LLM stages are skipped and reference skill is not modified |
| API route smoke test | Passed with mocked pipeline/saved results; not proof of actual model inference |
| Frontend TypeScript/Vite production build | Passed in the inspected build environment |

The actual newly uploaded video → latest fast processor → Windows storage → annotated browser playback flow still needs a final local smoke run. Prior versions completed this flow. Mocked tests are isolated component/contract tests, not the shipped application path.

### Manual evidence checklist for submission

For the common sample and difficult recording, attach:

1. Source URL, permission/license note, video filename, duration, and mode.
2. Expected and detected repetition counts and bottom-frame timestamps.
3. Annotated playback or a few screenshots at start, bottom, and ascent; inspect whether landmarks are on the correct person and the tracked point actually follows the plate.
4. At least one reference-linked finding with its criterion, cited page, evidence frame/timestamp/measurement, verdict, and uncertainty.
5. An explanation of any missing, estimated-only or rejected evidence and corresponding UI guidance.
6. Stage timings and observed end-to-end latency.

**Common sample:** TO COMPLETE — confirm whether the original `data/squat.mp4` is the PDF's provided YouTube sample; enter its source URL from page 1 of the supplied assignment. If not, run the common sample or disclose that it was inaccessible and identify the actual substitute.

**Additional difficult recording:** the earlier difficult-video regression is documented above; enter its filename/source and attach the actual final-build outputs. Candidate clips are linked in the README for another voluntary test. Avoid calling any stock-footage lifter's technique incorrect without validated evidence.

## 5. Performance and cost trade-off

### Measured earlier timings

| Stage | Original initial AI-enabled run | Later saved original run |
|---|---:|---:|
| Video validation | 0.058 s | 0.157 s |
| Pose estimation | 5.901 s | 5.527 s |
| Repetition detection | 0.182 s | 0.194 s |
| Barbell tracking/annotation | 15.887 s | 18.506 s |
| Evidence construction | 0.001 s | 0.002 s |
| Temporal analysis | 0.003 s | 0.005 s |
| Keyframes | 0.465 s | 0.459 s |
| Retrieval | 2.342 s | 2.228 s |
| Assessment | 102.002 s | 40.199 s |
| **Total (reported)** | **126.884 s** | **69.141 s** |

Initial assessment had zero successful visual requests and used deterministic fallback after generation-limit errors. The separate instruct-model benchmark completed three requests in 10.711 s, 3.174 s and 2.887 s; all passed JSON validation, but all reported uncertain visual landmarks/contact. The first request was slower than the others, consistent with startup/warmup overhead, although no isolated warmup experiment was performed.

The later 69.141 s run spent approximately 58% of its elapsed time in assessment and 27% in tracking. Eliminating keyframe extraction, document retrieval, and generative assessment from the fast path removes approximately 42.9 s of work in that recorded profile. This suggests roughly 26 s of remaining work **in that prior profile**, before considering new encode overhead and run-to-run variability. It is a projection, not a measured new latency guarantee.

The 15.3237 s difficult deterministic run used a different input and disabled both AI stages, so it is not directly comparable as a speed-up experiment.

### Final benchmark to complete

Use the same input, resolution and frame rate for each mode. Capture cold and warm runs rather than mixing them. Record the total reported duration including video encoding (the updated API adds it to stage timings).

| Mode | Input | Actual seconds | Notes |
|---|---|---:|---|
| Fast score | Original video | TO MEASURE | CV + score + encode |
| Visual review | Same original video | TO MEASURE | Source assessment, optional visual observation |
| Full AI review | Same original video | Optional | Grounded reasoning overhead |

A practical follow-up target would be a reassuringly responsive review for a short video (eventually near 10 s on the development hardware), but validation of tracking and frame timing should precede aggressive speed optimizations.

## 6. How I used AI and retained ownership

I used AI extensively for the task, consistent with the assignment's premise. It helped break an unfamiliar biomechanics/computer-vision problem into implementable stages, draft Python/React modules, propose tests, interpret tracebacks, reason about tracking uncertainty, and iterate on the consumer experience.

I inspected actual command output, repeated tests, compared annotated recordings and evidence, checked which modules were imported, and challenged the apparent validity of model-generated assessments rather than accepting successful JSON or pipeline completion as evidence of correctness.

Two concrete examples of failures corrected:

1. **Generation-limit failure:** an apparently available vision-language model spent substantial time and returned unusable generation. Instead of hiding that failure, I surfaced diagnostics, switched to an instruct-model benchmark and kept deterministic fallback. The instruct model's successful schema validation still yielded uncertain observations, motivating conservative evidence handling and optional inference.
2. **Missing reliability propagation:** tracking-quality tests passed in isolation, yet the rules and retriever initially lacked the corresponding integration. Checking imported file paths and searching the implementation revealed the discrepancy. I integrated the quality metadata through the rules, evidence retrieval and downstream validator, then tested that unreliable tracks cannot support bar-dependent claims.

The most important AI-engineering judgment was recognizing the distinction between generating plausible feedback and delivering evidence-supported feedback. I used tests to challenge generated code, and I narrowed the feature scope when runtime profiling showed that extra AI calls were not justified on the critical path.

This is AI-assisted work, not a claim that every line was independently hand-written. The latest fast path was validated through saved evidence, mocked contracts and a frontend build in the shared environment; the final local video smoke test remains to be completed.

## 7. What I would do differently with more time

### Highest impact: reliability before more features

1. **Build a tiny labelled baseline first.** Select 10–20 diverse side-view clips with permission and manually annotate repetition boundaries, bottom frames, hip/knee points, plate centers and assessability. Have a qualified reviewer label the original document's criteria. Report per-criterion precision/recall/abstention, repetition-count error, bottom-frame error, and plate-centre error normalized by plate size. Keep a held-out test set.
2. **Verify plate identity explicitly.** Incorporate detector re-identification, temporal association, a confidence calibration set and tests against background equipment; consider a small plate-specific detector only if simple methods fail. Confirm identity before scoring drift. Use a visually checked overlay as a separate manual verification, never a shortcut to automatically setting identity true.
3. **Detect recording suitability early.** Camera orientation, occlusion, body/plate visibility, multiple people and camera movement should produce immediate warnings or an unassessable result. Add a frame-quality check instead of expensive processing of unusable input.
4. **Calibrate movement thresholds instead of guessing.** Evaluate the 75/100 gate, knee-flexion target, torso/foot angle changes and drift ratio against the labelled baseline. Tune confidence/coverage and false-pass rates; make criteria-specific guardrails more important than an arbitrary aggregate score. Preserve the original document and its verdict rules separately.
5. **Reduce computational work after measuring accuracy.** Profile resolution and frame sampling, restrict plate detection to a justified tracking ROI, reuse warm model instances and retrieval embeddings, and tune detection intervals. Avoid dropping frames blindly; compare segmentation and trajectory errors before adopting a faster setting. Consider overlapping independent processing only after measuring contention.
6. **Improve reference coverage with appropriate evidence.** Multi-view or calibrated geometry for frontal-plane checks; clearer anatomical keyframes or human-assisted verification for depth/foot contact; validation by a domain expert. Do not manufacture thresholds for every source statement.
7. **Make the deployment reproducible and safe.** Pin dependency/model versions and index checksums, document ingestion commands, add automated end-to-end CI, test Windows polling, use a durable job queue and access-controlled storage, enforce deletion/retention policies, and monitor latency/error rates.

### What I would not add before submitting the MVP

A custom-trained large pose model, a complex multi-agent framework, live-stream inference, an elaborate database, multiple cloud services, or dozens of new metrics without labelled evidence. These add complexity without resolving the core issue: whether the annotations and reference-linked feedback are reliable.

## 8. Suggested 15-minute walkthrough

**Five minutes — product:** explain the problem, upload a video, show progress, the annotated playback, score vs reference verdict, concrete suggestions and follow-up coach. Explain that a passing movement screen is not a safety certification.

**Ten minutes — engineering:** show the pipeline and fixed-reference YAML mapping, original sample and difficult-recording evidence, an uncertain plate/rep or proxy-only criterion, test outputs, actual runtime breakdown, fast/visual mode differences, and one corrected AI-generated failure. If asked to change a rule, demonstrate an inspectable skill change on a temporary copy and explain what measurements/rules must support it. Restore the original reference and skill after the demo.

**Submission gate:** commit the source and skill, confirm the exact launch/index-generation instructions from a clean environment or clearly document the remaining manual setup, fill in actual time/cost/sample provenance above, rerun one uploaded common and one difficult video through the final formal path, and retain the results/screenshots. Disclose any incomplete final benchmark rather than substituting an estimate.

---

The MVP's value is a working, inspectable movement-review experience and an honest evidence chain. Its success should be judged by reliable annotations, useful reference-grounded feedback and explicit uncertainty—not merely by whether it returns a high squat score.
