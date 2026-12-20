"""Finds every dancer on stage in every frame of a team video.

Usage (from backend/, in an environment with requirements-team.txt):
    python src/track_team.py VIDEO OUT.npz --stage STAGE.json [--start S] [--seconds S]

STAGE.json is {"width": W, "height": H, "floor": [[x, y], ...]}: the outline of
the dance floor, in pixels of a W x H picture. Someone counts as a dancer when
their feet are inside it, which leaves the audience out.
"""
import argparse
import json
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

MODEL = "yolo11m-pose"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
FPS = 30000 / 1001
MIN_CONFIDENCE = 0.1     # weak detections still help to bridge a track
LEFT_ANKLE, RIGHT_ANKLE = 15, 16


def load_model(height, width):
    """The model converted for Intel graphics at this picture size."""
    from ultralytics import YOLO
    target = MODEL_DIR / f"{MODEL}_{height}x{width}_openvino_model"
    if not target.exists():
        exported = YOLO(str(MODEL_DIR / f"{MODEL}.pt")).export(
            format="openvino", imgsz=(height, width), half=True, verbose=False)
        shutil.move(exported, target)
    return YOLO(str(target), task="pose")


def read_frames(video, start, seconds, width, height, top, bottom, out):
    """Decodes on its own thread so reading and detection overlap."""
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-i", video]
    if seconds:
        cmd += ["-t", str(seconds)]
    cmd += ["-vf", f"fps=30000/1001,scale={width}:{height},crop={width}:{bottom - top}:0:{top}",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    size = width * (bottom - top) * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=size) as p:
        while len(data := p.stdout.read(size)) == size:
            out.put(np.frombuffer(data, np.uint8).reshape(bottom - top, width, 3))
    out.put(None)


def feet(box, kp):
    seen = [kp[i] for i in (LEFT_ANKLE, RIGHT_ANKLE) if kp[i][2] > 0.3]
    if not seen:
        return float((box[0] + box[2]) / 2), float(box[3])
    return float(np.mean([p[0] for p in seen])), float(max(p[1] for p in seen))


def detect(video, stage, start=0.0, seconds=None, on_progress=None):
    width, height = stage["width"], stage["height"]
    floor = np.array(stage["floor"], np.float32)
    # Skip the ceiling: dancers reach at most ~300 px of 1080 above the floor's back edge.
    top = max(0, int(floor[:, 1].min() - 0.28 * height)) // 2 * 2
    bottom = min(height, int(floor[:, 1].max() + 0.05 * height)) // 2 * 2
    out_w = 1920 if (bottom - top) < 0.45 * height else 1280
    out_h = int(np.ceil((bottom - top) * out_w / width / 32) * 32)
    model = load_model(out_h, out_w)

    frames = queue.Queue(maxsize=16)
    threading.Thread(target=read_frames, daemon=True,
                     args=(video, start, seconds, width, height, top, bottom, frames)).start()
    F, B, C, K = [], [], [], []
    n = 0
    while (im := frames.get()) is not None:
        r = model.predict(im, imgsz=(out_h, out_w), conf=MIN_CONFIDENCE, classes=[0],
                          verbose=False, device="intel:gpu")[0]
        box = r.boxes.xyxy.cpu().numpy() + [0, top, 0, top]
        kps = r.keypoints.data.cpu().numpy() + [0, top, 0] if len(box) else []
        for b, c, k in zip(box, r.boxes.conf.cpu().numpy(), kps):
            if cv2.pointPolygonTest(floor, feet(b, k), False) >= 0:
                F.append(n), B.append(b), C.append(c), K.append(k)
        n += 1
        if on_progress and n % 150 == 0:
            on_progress(n)
    return dict(frame=np.array(F, np.int32), box=np.array(B, np.float32), conf=np.array(C, np.float32),
                kp=np.array(K, np.float32), frames=n, fps=FPS, start=start)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("video"), a.add_argument("out")
    a.add_argument("--stage", required=True)
    a.add_argument("--start", type=float, default=0.0)
    a.add_argument("--seconds", type=float)
    a = a.parse_args()
    t = time.perf_counter()
    result = detect(a.video, json.loads(Path(a.stage).read_text()), a.start, a.seconds,
                    lambda n: print(f"{n} frames, {(time.perf_counter() - t) / n * 1000:.0f} ms each", flush=True))
    if not result["frames"]:
        raise SystemExit("No frames could be read from the video")
    np.savez_compressed(a.out, **result)
    print(f"done: {result['frames']} frames, {len(result['frame'])} dancer sightings")
