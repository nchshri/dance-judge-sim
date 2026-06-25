from celery import Celery

celery_app = Celery(
    "groovesync",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/0"
)

@celery_app.task
def analyze_video_task(video_path: str, landmarks_path: str):
    from src.extract_pose import run_extraction
    from src.analyze_beats import run_analysis

    run_extraction(video_path, landmarks_path)
    results = run_analysis(video_path, landmarks_path)
    return results