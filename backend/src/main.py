import uuid
import shutil
import os
from fastapi import FastAPI, UploadFile, File
from pathlib import Path

from src.extract_pose import run_extraction
from src.analyze_beats import run_analysis
from src.worker import analyze_video_task

app = FastAPI(title="Groovesync AI")

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

@app.get("/health")
def health_check():
    return {"status": "ok", "service": "groovesync-ai"}

@app.post("/analyze-sync")
async def analyze_video(file: UploadFile = File(...)):
    job_id = str(uuid.uuid4())
    video_path = str(UPLOAD_DIR / f"{job_id}.mp4")
    landmarks_path = str(UPLOAD_DIR / f"{job_id}_landmarks.json")

    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    run_extraction(video_path, landmarks_path)
    results = run_analysis(video_path, landmarks_path)

    return {"job_id": job_id, "status": "complete", "results": results}

@app.post("/analyze")
async def analyze_video_sync(file: UploadFile = File(...)):
    job_id = str(uuid.uuid4())
    video_path = str(UPLOAD_DIR / f"{job_id}.mp4")
    landmarks_path = str(UPLOAD_DIR / f"{job_id}_landmarks.json")

    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    task = analyze_video_task.delay(video_path, landmarks_path)

    return {"job_id": job_id, "task_id": task.id, "status": "processing"}

@app.get("/results/{task_id}")
def get_results(task_id: str):
    task = analyze_video_task.AsyncResult(task_id)
    if task.state == "PENDING":
        return {"status": "processing", "progress": None}
    elif task.state == "PROGRESS":
        return {"status": "processing", "progress": task.info}
    elif task.state == "SUCCESS":
        return {"status": "complete", "results": task.result}
    elif task.state in ("FAILURE", "REVOKED"):
        return {"status": "failed", "error": str(task.result)}
    else:
        return {"status": "processing", "progress": None}
