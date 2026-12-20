import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import json
import os
import time

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

JOINTS = {"left_shoulder": 11, "right_shoulder": 12,
          "left_hip": 23, "right_hip": 24,
          "left_knee": 25, "right_knee": 26}

# Seconds between progress reports, so reporting never slows extraction down.
PROGRESS_INTERVAL_S = 0.4


def run_extraction(video_path: str, output_path: str, on_progress=None):
    """Writes the pose in each frame to output_path.

    on_progress, if given, is called every PROGRESS_INTERVAL_S with a dict
    describing the frame being looked at. Returns (frames with a pose, frames)."""
    model_path = "models/pose_landmarker_full.task"
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO)

    with PoseLandmarker.create_from_options(options) as landmarker:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_duration_ms = 1000 / fps
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        all_frames = []
        started = time.monotonic()
        last_report = float("-inf")

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(frame_idx * frame_duration_ms)
            pose_landmarker_result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if pose_landmarker_result.pose_landmarks:
                landmarks = pose_landmarker_result.pose_landmarks[0]
                frame_data = {"frame": frame_idx, "joints": {}}

                for name, idx in JOINTS.items():
                    landmark = landmarks[idx]
                    frame_data["joints"][name] = {
                        "x": landmark.x,
                        "y": landmark.y,
                        "z": landmark.z,
                        "visibility": landmark.visibility
                    }

                all_frames.append(frame_data)
            else:
                print(f"No pose landmarks detected for frame {frame_idx}")
            frame_idx += 1

            now = time.monotonic()
            if on_progress and now - last_report >= PROGRESS_INTERVAL_S:
                last_report = now
                poses = pose_landmarker_result.pose_landmarks
                on_progress({
                    "frame": frame_idx,
                    "total": max(total_frames, frame_idx),
                    "found": len(all_frames),
                    "fps": fps,
                    "width": frame.shape[1],
                    "height": frame.shape[0],
                    "elapsed": round(now - started, 1),
                    # Every landmark as [x, y, visibility], for drawing.
                    "pose": [[round(p.x, 4), round(p.y, 4), round(p.visibility, 2)]
                             for p in poses[0]] if poses else None,
                })

        cap.release()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_frames, f, indent=2)

    return len(all_frames), frame_idx
