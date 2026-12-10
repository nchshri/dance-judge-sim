import os
import sys
import csv
from extract_pose import run_extraction
from analyze_beats import run_analysis

RAW_DIR = "data/raw"
LANDMARKS_DIR = "data/landmarks"
OUTPUT_CSV = "data/labels.csv"

# Pass --reextract to re-run pose extraction even when a landmarks file exists.
REEXTRACT = "--reextract" in sys.argv

os.makedirs(LANDMARKS_DIR, exist_ok=True)

# Keep hand-entered human scores across rebuilds.
human_scores = {}
if os.path.exists(OUTPUT_CSV):
    with open(OUTPUT_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("human_score"):
                human_scores[row["filename"]] = row["human_score"]
print(f"Keeping {len(human_scores)} existing human scores")

videos = sorted(f for f in os.listdir(RAW_DIR) if f.endswith(".mp4"))
print(f"Found {len(videos)} videos to process")

fieldnames = [
    "filename", "tempo_bpm", "bounce_score", "lock_score",
    "bounce_std", "freeze_ratio", "beat_alignment",
    "beats_analyzed", "alignment_windows", "fps",
    "overall_score", "human_score",
]

rows = []
for i, filename in enumerate(videos):
    video_path = os.path.join(RAW_DIR, filename)
    landmarks_path = os.path.join(LANDMARKS_DIR, filename.replace(".mp4", ".json"))

    print(f"\n[{i+1}/{len(videos)}] Processing: {filename}")

    try:
        if REEXTRACT or not os.path.exists(landmarks_path):
            run_extraction(video_path, landmarks_path)
        results = run_analysis(video_path, landmarks_path)

        # Rule-based score, so the column doesn't depend on whichever model
        # happens to be saved.
        results["overall_score"] = round(
            (results["bounce_score"] * 0.7) + (results["lock_score"] * 0.3), 1)
        row = {k: results[k] for k in fieldnames if k in results}
        row["filename"] = filename
        row["human_score"] = human_scores.get(filename, "")
        rows.append(row)
        print(f"  bounce_std: {results['bounce_std']} | freeze_ratio: {results['freeze_ratio']} "
              f"| beat_alignment: {results['beat_alignment']}")

    except Exception as e:
        print(f"  Failed: {e}")

missing = set(human_scores) - {r["filename"] for r in rows}
if missing:
    print(f"\nNot writing {OUTPUT_CSV}: {len(missing)} labeled videos failed or are "
          f"missing, and their human scores would be lost: {sorted(missing)}")
    sys.exit(1)

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"\nDataset saved to {OUTPUT_CSV}")
