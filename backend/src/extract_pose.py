import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import json
import os

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

JOINTS = {"left_shoulder": 11, "right_shoulder": 12,
          "left_hip": 23, "right_hip": 24,
          "left_knee": 25, "right_knee": 26}

def run_extraction(video_path: str, output_path: str):
    model_path = "models/pose_landmarker_full.task"
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO)

    with PoseLandmarker.create_from_options(options) as landmarker:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_duration_ms = 1000 / fps
        all_frames = []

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

        cap.release()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_frames, f, indent=2)