import librosa
import json
import numpy as np

y, sr = librosa.load("assets/sample_audio.wav", sr=None)

tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, start_bpm=90, tightness=80)
beat_times = librosa.frames_to_time(beat_frames, sr=sr)
hip_y_values = []

print(f"Tempo: {tempo} BPM")
print(f"Beat timestamps (seconds): {beat_times}")

with open("output/landmarks.json") as f:
    landmarks = json.load(f)

fps = 30  # replace with your actual FPS

for beat_time in beat_times:
    frame_idx = round(beat_time * fps)
    
    # guard against going out of bounds
    if frame_idx < len(landmarks):
        frame_data = landmarks[frame_idx]
        print(f"Beat at {beat_time:.2f}s → frame {frame_idx}")
        print(frame_data["joints"])
        
        left_hip_y = frame_data["joints"]["left_hip"]["y"]
        right_hip_y = frame_data["joints"]["right_hip"]["y"]
        avg_hip_y = (left_hip_y + right_hip_y) / 2
        hip_y_values.append(avg_hip_y)
        print(f"Avg hip Y at beat: {avg_hip_y:.4f}")
        
hip_y_array = np.array(hip_y_values)
bounce_variance = np.std(hip_y_array)
print(f"Bounce score (std dev): {bounce_variance:.4f}")

max_expected_std = 0.06  # tune this threshold later
bounce_score_100 = min(bounce_variance / max_expected_std * 100, 100)
print(f"Bounce score (0-100): {bounce_score_100:.1f}")

results = {
    "tempo_bpm": float(tempo[0]),
    "bounce_score": round(bounce_score_100, 1),
    "bounce_std": round(float(bounce_variance), 4),
    "beats_analyzed": len(beat_times)
}

with open("output/analysis.json", "w") as f:
    json.dump(results, f, indent=2)

print("Analysis saved to output/analysis.json")