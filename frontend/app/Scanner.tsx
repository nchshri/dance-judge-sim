"use client";

import { useEffect, useRef, useState, type CSSProperties } from "react";

type PoseProgress = {
  stage: "pose";
  frame: number;
  total: number;
  found: number;
  fps: number;
  width: number;
  height: number;
  elapsed: number;
  pose: [number, number, number][] | null;
};

export type Progress = PoseProgress | { stage: "score" };

// MediaPipe landmark numbers, joined into limbs.
const BONES = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [27, 31], [24, 26], [26, 28], [28, 32],
];
const MIN_VISIBILITY = 0.3;

function Skeleton({ at }: { at: PoseProgress }) {
  if (!at.pose) return null;
  const { pose, width: w, height: h } = at;
  const seen = (i: number) => pose[i][2] >= MIN_VISIBILITY;
  const d = BONES.filter(([a, b]) => seen(a) && seen(b))
    .map(([a, b]) => `M${pose[a][0] * w} ${pose[a][1] * h}L${pose[b][0] * w} ${pose[b][1] * h}`)
    .join("");
  // Nose to the middle of the shoulders, as a guide to head size.
  const neck = Math.hypot(
    (pose[0][0] - (pose[11][0] + pose[12][0]) / 2) * w,
    (pose[0][1] - (pose[11][1] + pose[12][1]) / 2) * h
  );
  return (
    <svg viewBox={`0 0 ${w} ${h}`} aria-hidden="true">
      {["bones bones-edge", "bones"].map((c) => (
        <g key={c} className={c}>
          <path d={d} />
          {seen(0) && <circle cx={pose[0][0] * w} cy={pose[0][1] * h} r={neck * 0.55} />}
        </g>
      ))}
    </svg>
  );
}

// Plays along with the worker: jumps the local copy of the video to the frame
// being analyzed and draws the pose that was found in it.
function Screen({ src, progress }: { src: string; progress: PoseProgress }) {
  const video = useRef<HTMLVideoElement>(null);
  const seekingTo = useRef(progress);
  const [shown, setShown] = useState(progress);
  const [playable, setPlayable] = useState(true);

  useEffect(() => {
    const v = video.current;
    if (!v || v.readyState < 1 || v.seeking) return;
    seekingTo.current = progress;
    v.currentTime = Math.max(0, progress.frame - 0.5) / progress.fps;
  }, [progress]);

  // Draw the pose for the picture on screen. If the browser can't play this
  // video format, the skeleton alone still follows the analysis.
  const at = playable ? shown : progress;

  return (
    <div
      className="screen"
      style={{ aspectRatio: `${progress.width} / ${progress.height}` }}
    >
      {playable && (
        <video
          ref={video}
          src={src}
          muted
          playsInline
          preload="auto"
          onSeeked={() => setShown(seekingTo.current)}
          onError={() => setPlayable(false)}
        />
      )}
      <Skeleton at={at} />
      {!at.pose && <span className="no-dancer">No dancer found in this frame</span>}
    </div>
  );
}

function timeLeft(p: PoseProgress) {
  if (p.elapsed < 3) return "Estimating time";
  const s = ((p.total - p.frame) * p.elapsed) / p.frame;
  if (s < 10) return "A few seconds left";
  if (s < 55) return `About ${Math.ceil(s / 10) * 10} seconds left`;
  const m = Math.max(1, Math.round(s / 60));
  return `About ${m} minute${m === 1 ? "" : "s"} left`;
}

export default function Scanner({
  name,
  src,
  progress,
  uploading,
}: {
  name: string;
  src: string;
  progress: Progress | null;
  uploading: boolean;
}) {
  const win = useRef<HTMLDivElement>(null);
  const pose = progress?.stage === "pose" ? progress : null;

  // On phones the splash is above the button, so bring the window into view.
  useEffect(() => {
    win.current?.scrollIntoView({ block: "nearest" });
  }, []);

  // Finding the dancer is nearly all of the work; scoring gets the last 5%.
  const percent = pose ? Math.round((pose.frame / pose.total) * 95) : progress ? 95 : 0;

  let label = "Waiting for the worker to start";
  if (uploading) label = "Uploading your video";
  else if (pose) label = `Frame ${pose.frame.toLocaleString()} of ${pose.total.toLocaleString()}`;
  else if (progress) label = "Finding the beat and scoring";

  return (
    <div
      ref={win}
      className="window"
      style={{ "--ratio": pose ? pose.width / pose.height : 16 / 9 } as CSSProperties}
    >
      <p className="window-name">{name}</p>
      {pose && src && <Screen src={src} progress={pose} />}
      <div
        className="track"
        role="progressbar"
        aria-label="Analysis progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
      >
        {percent > 0 && <div style={{ width: `${percent}%` }} />}
      </div>
      <p className="scan-text">
        <span>{label}</span>
        {pose && <span>{timeLeft(pose)}</span>}
      </p>
    </div>
  );
}
