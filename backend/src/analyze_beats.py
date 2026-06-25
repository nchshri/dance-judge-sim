import librosa
import json
import numpy as np
import subprocess

def calculate_angle(a, b, c):
    """Returns the angle at point b, formed by points a-b-c, in degrees"""
    a = np.array([a["x"], a["y"]])
    b = np.array([b["x"], b["y"]])
    c = np.array([c["x"], c["y"]])

    ba = a - b
    bc = c - b

    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))

    return np.degrees(angle)

def run_analysis(video_path: str, landmarks_path: str) -> dict:
    audio_path = video_path.replace(".mp4", "_audio.wav")
    subprocess.run([
        "ffmpeg", "-i", video_path, "-q:a", "0", "-map", "a", audio_path, "-y"
    ], capture_output=True)

    y, sr = librosa.load(audio_path, sr=None)

    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, start_bpm=90, tightness=80)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    with open(landmarks_path) as f:
        landmarks = json.load(f)

    hip_angles = []
    for frame_data in landmarks:
        joints = frame_data["joints"]
        left_angle = calculate_angle(joints["left_shoulder"], joints["left_hip"], joints["left_knee"])
        right_angle = calculate_angle(joints["right_shoulder"], joints["right_hip"], joints["right_knee"])
        avg_angle = (left_angle + right_angle) / 2
        hip_angles.append(avg_angle)

    angles_array = np.array(hip_angles)
    angular_velocity = np.diff(angles_array)
    angular_deceleration = np.abs(np.diff(angular_velocity))

    freeze_threshold = 15.0
    freeze_count = np.sum(angular_deceleration > freeze_threshold)
    freeze_ratio = freeze_count / len(angular_deceleration)

    max_expected_freeze_ratio = 0.10
    lock_score_100 = min(freeze_ratio / max_expected_freeze_ratio * 100, 100)

    fps = 30
    hip_y_values = []

    for beat_time in beat_times:
        frame_idx = round(beat_time * fps)

        if frame_idx < len(landmarks):
            frame_data = landmarks[frame_idx]
            left_hip_y = frame_data["joints"]["left_hip"]["y"]
            right_hip_y = frame_data["joints"]["right_hip"]["y"]
            avg_hip_y = (left_hip_y + right_hip_y) / 2
            hip_y_values.append(avg_hip_y)

    hip_y_array = np.array(hip_y_values)
    bounce_variance = np.std(hip_y_array)

    max_expected_std = 0.06
    bounce_score_100 = min(bounce_variance / max_expected_std * 100, 100)

    return {
        "tempo_bpm": float(tempo[0]),
        "bounce_score": round(float(bounce_score_100), 1),
        "bounce_std": round(float(bounce_variance), 4),
        "beats_analyzed": len(beat_times),
        "lock_score": round(float(lock_score_100), 1)
    }

if __name__ == "__main__":
    results = run_analysis("assets/sample.mp4", "output/landmarks.json")
    print(results)