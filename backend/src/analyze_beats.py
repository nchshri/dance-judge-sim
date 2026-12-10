import librosa
import json
import numpy as np
import subprocess
import pickle
import os
import cv2

MODEL_PATH = "models/score_regressor.pkl"

JOINT_NAMES = ["left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_knee", "right_knee"]

# Display-scale calibration. These only map raw features onto the 0-100 bars the
# frontend shows; the model is trained on the raw, uncapped values.
MAX_EXPECTED_BOUNCE_STD = 1.0      # std of hip height at beats, in torso lengths
MAX_EXPECTED_FREEZE_RATIO = 0.10   # fraction of frames with a sharp stop
# A "sharp stop" is a hip-angle deceleration above this, in deg/s^2.
# (15 deg/frame^2 at 30 fps, which was the original per-frame threshold.)
FREEZE_THRESHOLD_DEG_S2 = 15.0 * 30 ** 2
# Detected frames further than this from a beat aren't used for that beat.
MAX_BEAT_FRAME_GAP_S = 0.05
# Beat alignment is measured in windows of this many beats.
ALIGNMENT_WINDOW_BEATS = 8
# Tempo ratios for the "wrong tempo" baseline in beat alignment.
ALIGNMENT_DETUNE = [0.8, 0.85, 0.9, 0.93, 1.07, 1.1, 1.15, 1.2]


def calculate_angle(a, b, c):
    """Returns the angle at point b, formed by points a-b-c, in degrees.
    Points are (x, y) arrays; works element-wise over leading dimensions."""
    ba = a - b
    bc = c - b
    cosine_angle = np.sum(ba * bc, axis=-1) / (
        np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))


def video_properties(video_path: str):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1.0
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1.0
    cap.release()
    return fps, width, height


def load_pose_grid(landmarks, width, height):
    """Places each detected frame at its real frame number, in pixel units.

    Returns (frame_numbers, joints) where joints[name] is an (N, 2) array over
    the full frame range, with NaN rows for frames where no pose was detected.
    Indexing by real frame number keeps beats lined up with the right frame even
    when the pose detector drops frames."""
    if not landmarks:
        raise ValueError("No pose detected in any frame")
    first = landmarks[0]["frame"]
    last = landmarks[-1]["frame"]
    n = last - first + 1
    joints = {name: np.full((n, 2), np.nan) for name in JOINT_NAMES}
    for frame_data in landmarks:
        i = frame_data["frame"] - first
        for name in JOINT_NAMES:
            j = frame_data["joints"][name]
            # Pixel units, so x and y distances are comparable.
            joints[name][i] = (j["x"] * width, j["y"] * height)
    return np.arange(first, last + 1), joints


def torso_length(joints):
    """Median shoulder-to-hip distance in pixels: the body's own scale, so
    features don't change with how far the dancer is from the camera."""
    shoulders = (joints["left_shoulder"] + joints["right_shoulder"]) / 2
    hips = (joints["left_hip"] + joints["right_hip"]) / 2
    return float(np.nanmedian(np.linalg.norm(shoulders - hips, axis=1)))


def nearest_detected(detected_frames, target_frame, max_gap):
    """Position in detected_frames (sorted frame numbers that have a pose) of
    the one nearest target_frame, or None if none is within max_gap frames."""
    i = int(np.searchsorted(detected_frames, target_frame))
    candidates = [k for k in (i - 1, i) if 0 <= k < len(detected_frames)]
    if not candidates:
        return None
    k = min(candidates, key=lambda k: abs(detected_frames[k] - target_frame))
    return k if abs(detected_frames[k] - target_frame) <= max_gap else None


def _beat_power(signal, beat_pos, ratio):
    """Average, over ALIGNMENT_WINDOW_BEATS-beat windows, of the share of the
    signal's variance that repeats once per beat or twice per beat (the "and"),
    with the beat grid's phase sped up by `ratio`. Returns (power, windows)."""
    phase = beat_pos * ratio
    window = (beat_pos // ALIGNMENT_WINDOW_BEATS).astype(int)
    powers = []
    for w in np.unique(window):
        sel = window == w
        if sel.sum() < 20:
            continue
        x = signal[sel] - signal[sel].mean()
        var = np.mean(x ** 2)
        if var <= 0:
            continue
        # Beat and half-beat: half-tempo beat tracking still counts.
        powers.append(max(
            abs(np.mean(x * np.exp(-2j * np.pi * k * phase[sel]))) ** 2 / var
            for k in (1, 2)
        ))
    return (float(np.mean(powers)) if powers else 0.0), len(powers)


def beat_alignment(frame_numbers, joints, scale, fps, beat_times):
    """How much more the dancer's movement follows this song's beat than a
    slightly wrong tempo would, as log2 of that ratio: 0 = no better than
    chance, 1 = twice as much, and so on. Returns (alignment, windows used).

    Uses whole-body speed as a continuous signal and measures, in short
    windows, how much of it repeats with the beat or half-beat. Short windows
    keep camera cuts, breaks in the dancing and slow drift in the beat grid
    from cancelling everything out. The same measure on grids detuned by
    7-20% is the baseline, so steady movement that ignores the music, clip
    length and frame-to-frame noise all come out near 0."""
    if len(beat_times) < 2 * ALIGNMENT_WINDOW_BEATS:
        return 0.0, 0

    # Per-frame speed of each joint, in torso lengths per second, summed.
    # Index k is the motion between frames k and k+1; NaN where pose is missing.
    speed = np.zeros(len(frame_numbers) - 1)
    for name in JOINT_NAMES:
        speed += np.linalg.norm(np.diff(joints[name], axis=0), axis=1)
    speed = speed / scale * fps
    times = (frame_numbers[:-1] + 0.5) / fps

    keep = ~np.isnan(speed) & (times > beat_times[0]) & (times < beat_times[-1])
    if keep.sum() < 50:
        return 0.0, 0
    times, speed = times[keep], speed[keep]
    # Position in beats (fractional), following the beat grid's own spacing.
    beat_pos = np.interp(times, beat_times, np.arange(len(beat_times)))

    power, windows = _beat_power(speed, beat_pos, 1.0)
    null = np.median([_beat_power(speed, beat_pos, r)[0] for r in ALIGNMENT_DETUNE])
    if windows == 0 or power <= 0 or null <= 0:
        return 0.0, windows
    return float(np.log2(power / null)), windows


def predict_overall_score(results: dict) -> float:
    fallback = round((results["bounce_score"] * 0.7) + (results["lock_score"] * 0.3), 1)
    if not os.path.exists(MODEL_PATH):
        return fallback

    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)

    features = bundle["features"]
    if any(f not in results for f in features):
        # Model was trained on an older feature set; retrain with train_model.py.
        return fallback
    if bundle.get("cv_mae", float("inf")) >= bundle.get("baseline_mae", float("-inf")):
        # Model doesn't beat always guessing the mean in cross-validation (or
        # has no recorded metrics), so its scores aren't trustworthy yet.
        return fallback

    X = [[results[f] for f in features]]
    if "pipeline" in bundle:
        score = bundle["pipeline"].predict(X)[0]
    else:
        score = bundle["model"].predict(bundle["scaler"].transform(X))[0]
    return round(float(np.clip(score, 0, 100)), 1)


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

    fps, width, height = video_properties(video_path)
    frame_numbers, joints = load_pose_grid(landmarks, width, height)
    detected = ~np.isnan(joints["left_hip"][:, 0])
    scale = torso_length(joints)

    # --- Lock: sharp stops in the hip angle -------------------------------
    hip_angles = (
        calculate_angle(joints["left_shoulder"], joints["left_hip"], joints["left_knee"]) +
        calculate_angle(joints["right_shoulder"], joints["right_hip"], joints["right_knee"])
    ) / 2
    # Over the full frame grid, so differences never span a dropped frame
    # (those come out NaN and are skipped). Scaled to per-second units so the
    # threshold means the same thing at any frame rate.
    angular_velocity = np.diff(hip_angles) * fps
    angular_deceleration = np.abs(np.diff(angular_velocity)) * fps
    valid = ~np.isnan(angular_deceleration)
    freeze_ratio = (
        float(np.sum(angular_deceleration[valid] > FREEZE_THRESHOLD_DEG_S2) / valid.sum())
        if valid.any() else 0.0
    )

    # --- Bounce: hip height at each beat, in torso lengths ------------------
    max_gap = MAX_BEAT_FRAME_GAP_S * fps
    hip_y = (joints["left_hip"][:, 1] + joints["right_hip"][:, 1]) / 2
    detected_frames = frame_numbers[detected]
    detected_hip_y = hip_y[detected]
    hip_y_values = []
    for beat_time in beat_times:
        k = nearest_detected(detected_frames, beat_time * fps, max_gap)
        if k is not None:
            hip_y_values.append(detected_hip_y[k])
    bounce_std = float(np.std(hip_y_values) / scale) if hip_y_values else 0.0

    # --- Beat alignment -----------------------------------------------------
    alignment, alignment_windows = beat_alignment(frame_numbers, joints, scale, fps, beat_times)

    scores = {
        # Display scores (0-100, capped) for the frontend.
        "bounce_score": round(min(bounce_std / MAX_EXPECTED_BOUNCE_STD * 100, 100), 1),
        "lock_score": round(min(freeze_ratio / MAX_EXPECTED_FREEZE_RATIO * 100, 100), 1),
        # Raw, uncapped features for the model.
        "bounce_std": round(bounce_std, 4),
        "freeze_ratio": round(freeze_ratio, 4),
        "beat_alignment": round(alignment, 4),
        # Context.
        "tempo_bpm": float(np.atleast_1d(tempo)[0]),
        "beats_analyzed": len(hip_y_values),
        "alignment_windows": alignment_windows,
        "fps": round(float(fps), 3),
    }

    return {
        **scores,
        "overall_score": predict_overall_score(scores),
    }


if __name__ == "__main__":
    results = run_analysis("assets/sample.mp4", "output/landmarks.json")
    print(results)
