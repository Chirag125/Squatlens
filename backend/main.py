from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict
import subprocess
import shutil
import logging
import time
from threading import RLock
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from config import (APP_NAME, APP_VERSION, CORS_ORIGINS, MAX_VIDEO_SIZE_BYTES,
                    MAX_VIDEO_DURATION_SECONDS, SUPPORTED_VIDEO_EXTENSIONS,
                    POSE_MODEL_PATH, RETRIEVAL_INDEX_DIR, SKILL_PATH, DOCUMENT_PATH)
from services.storage import JobStorage
from agent.skill_loader import SkillLoader
from agent.consumer_report import build_consumer_report
from agent.consumer_coach import answer_question

app = FastAPI(title=APP_NAME, version=APP_VERSION)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS,
                   allow_methods=["*"], allow_headers=["*"])
storage = JobStorage()
executor = ThreadPoolExecutor(max_workers=1)
status_lock = RLock()  # Serialize status reads/writes on Windows in this process.

def now():
    return datetime.now(timezone.utc).isoformat()

def locate(job_id):
    try:
        return storage.get_job(job_id)
    except (ValueError, FileNotFoundError):
        raise HTTPException(404, "Job not found")

def status(paths):
    with status_lock:
        if not paths.status.exists():
            raise HTTPException(404, "Job status not found")
        return storage.read_json(paths.status)

def run_job(paths, video, mode):
    state = status(paths)
    started = time.monotonic()
    def update(stage, progress, message, **extra):
        state.update(stage=stage, progress=progress, message=message,
                     updated_at=now(), elapsed_seconds=round(time.monotonic()-started,2), **extra)
        with status_lock:
            storage.write_json(paths.status, state)
    def callback(stage, progress, message):
        update(stage if stage != "completed" else "saving_results", min(progress,95), message, status="processing")
    try:
        update("validating_video", 1, "Starting analysis", status="processing")
        if mode == "quick":
            from services.fast_pipeline import FastAnalysisPipeline
            result = FastAnalysisPipeline(progress_callback=callback).run(video, paths)
        else:
            # Load the original retrieval and model assessment pipeline only
            # when the user explicitly requests it.
            from services.pipeline import AnalysisPipeline
            result = AnalysisPipeline(include_visual=True, include_reasoning=mode == "full", progress_callback=callback).run(video, paths)
        update("encoding_video", 97, "Preparing browser-compatible annotated video")
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("FFmpeg not installed or not on PATH")
        encoding_start = time.perf_counter()
        subprocess.run([ffmpeg,"-y","-i",str(paths.barbell_video),"-an","-c:v","libx264",
                        "-preset","veryfast","-pix_fmt","yuv420p","-vf","pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-movflags","+faststart",str(paths.annotated_video)],
                       check=True, capture_output=True, timeout=180)
        result["configuration"]["analysis_mode"] = mode
        result["statistics"]["stage_timings"]["video_encoding"] = round(time.perf_counter()-encoding_start, 4)
        result["artifacts"]["annotated_video"] = "annotated.mp4"
        result["video_url"] = f"/api/videos/{paths.job_id}"
        result["statistics"]["total_seconds"] = round(time.monotonic()-started, 3)
        storage.write_json(paths.result,result)
        update("completed",100,"Analysis completed",status="completed",result_url=f"/api/results/{paths.job_id}",warnings=result.get("warnings",[]))
    except Exception as exc:
        logging.exception("Analysis failed")
        message = str(exc) if isinstance(exc, (ValueError, RuntimeError)) else "Analysis failed; see backend terminal for details."
        update("failed",state["progress"],message,status="failed",error=message)

@app.get("/api/health")
def health():
    return {"status":"ok","application":APP_NAME,"version":APP_VERSION,
            "pose_model_available":POSE_MODEL_PATH.is_file(),
            "retrieval_index_available":(RETRIEVAL_INDEX_DIR/"embeddings.npy").is_file(),
            "skill_available":SKILL_PATH.is_file(),"ffmpeg_available":bool(shutil.which("ffmpeg")),
            "max_size_bytes":MAX_VIDEO_SIZE_BYTES,"max_duration_seconds":MAX_VIDEO_DURATION_SECONDS,
            "extensions":sorted(SUPPORTED_VIDEO_EXTENSIONS)}

@app.post("/api/analyze", status_code=202)
async def analyze(file: UploadFile = File(...), include_visual: bool | None = Form(None),
                  analysis_mode: Literal["quick", "detailed", "full"] | None = Form(None)):
    mode = analysis_mode or ("full" if include_visual else "quick")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        await file.close()
        raise HTTPException(415,"Unsupported video format")
    paths = storage.create_job()
    video = paths.root / ("input"+suffix)
    size = 0
    try:
        with video.open("wb") as out:
            while chunk := await file.read(1024*1024):
                size += len(chunk)
                if size > MAX_VIDEO_SIZE_BYTES:
                    raise HTTPException(413,"Video exceeds upload limit")
                out.write(chunk)
        if not size:
            raise HTTPException(400,"Empty video")
    except Exception:
        shutil.rmtree(paths.root,ignore_errors=True)
        raise
    finally:
        await file.close()
    state = {"job_id":paths.job_id,"status":"queued","stage":"queued","progress":0,
             "message":"Waiting for analysis","created_at":now(),"updated_at":now(),
             "elapsed_seconds":0,"error":None,"warnings":[],"result_url":None}
    with status_lock:
        storage.write_json(paths.status,state)
    executor.submit(run_job,paths,video,mode)
    return {"job_id":paths.job_id,"status":"queued","status_url":f"/api/jobs/{paths.job_id}"}

@app.get("/api/jobs/{job_id}")
def job(job_id:str):
    return status(locate(job_id))

@app.get("/api/results/{job_id}")
def results(job_id:str):
    paths=locate(job_id)
    if status(paths)["status"] != "completed":
        raise HTTPException(409,"Analysis not completed")
    result = storage.read_json(paths.result)
    # Computed on read, so previously completed jobs also get the friendly view.
    result["consumer_report"] = build_consumer_report(result)
    return result

class CoachRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=500)
    use_ai: bool = False
    previous_topic: str | None = Field(default=None, max_length=40)
    previous_rep: int | None = Field(default=None, ge=1)

@app.post("/api/jobs/{job_id}/chat")
def coach(job_id: str, request: CoachRequest):
    paths = locate(job_id)
    if status(paths)["status"] != "completed":
        raise HTTPException(409, "Analysis not completed")
    question = request.question.strip()
    if not question:
        raise HTTPException(422, "Question cannot be blank")
    result = storage.read_json(paths.result)
    return answer_question(result, question, request.use_ai,
                           request.previous_topic, request.previous_rep)

@app.get("/api/videos/{job_id}")
def video(job_id:str):
    paths=locate(job_id)
    if status(paths)["status"] != "completed" or not paths.annotated_video.is_file():
        raise HTTPException(409,"Annotated video not ready")
    return FileResponse(paths.annotated_video,media_type="video/mp4")

@app.get("/api/skills")
def skills():
    loader=SkillLoader()
    return {"metadata":loader.get_metadata(),"criteria":loader.get_all_criteria()}

@app.get("/api/reference")
def reference():
    if not DOCUMENT_PATH.is_file():
        raise HTTPException(404,"Reference unavailable")
    return FileResponse(DOCUMENT_PATH,media_type="application/pdf")
