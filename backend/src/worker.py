from celery import Celery

celery_app = Celery(
    "groovesync",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/0"
)

@celery_app.task(bind=True)
def analyze_video_task(self, video_path: str, landmarks_path: str):
    from src.extract_pose import run_extraction
    from src.analyze_beats import run_analysis

    def report(stage, **details):
        self.update_state(state="PROGRESS", meta={"stage": stage, **details})

    found, total = run_extraction(
        video_path, landmarks_path, on_progress=lambda p: report("pose", **p))
    report("score")
    results = run_analysis(video_path, landmarks_path)
    return {**results, "frames_found": found, "frames_total": total}
