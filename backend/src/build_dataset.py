import os
import csv
from extract_pose import run_extraction
from analyze_beats import run_analysis

RAW_DIR = "data/raw"
LANDMARKS_DIR = "data/landmarks"
OUTPUT_CSV = "data/labels.csv"

os.makedirs(LANDMARKS_DIR, exist_ok=True)

videos = [f for f in os.listdir(RAW_DIR) if f.endswith(".mp4")]
print(f"Found {len(videos)} videos to process")

fieldnames = ["filename", "tempo_bpm", "bounce_score", "lock_score", "bounce_std", "beats_analyzed", "overall_score"]

with open(OUTPUT_CSV, "w", newline="") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()

    for i, filename in enumerate(videos):
        video_path = os.path.join(RAW_DIR, filename)
        landmarks_path = os.path.join(LANDMARKS_DIR, filename.replace(".mp4", ".json"))

        print(f"\n[{i+1}/{len(videos)}] Processing: {filename}")

        try:
            run_extraction(video_path, landmarks_path)
            results = run_analysis(video_path, landmarks_path)

            overall = round((results["bounce_score"] * 0.7) + (results["lock_score"] * 0.3), 1)

            writer.writerow({
                "filename": filename,
                "tempo_bpm": results["tempo_bpm"],
                "bounce_score": results["bounce_score"],
                "lock_score": results["lock_score"],
                "bounce_std": results["bounce_std"],
                "beats_analyzed": results["beats_analyzed"],
                "overall_score": overall,
            })
            csvfile.flush()
            print(f"  bounce: {results['bounce_score']} | lock: {results['lock_score']} | overall: {overall}")

        except Exception as e:
            print(f"  Failed: {e}")

print(f"\nDataset saved to {OUTPUT_CSV}")