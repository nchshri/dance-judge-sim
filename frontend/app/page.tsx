"use client";

import { useState } from "react";
import Image from "next/image";
import Scanner, { type Progress } from "./Scanner";
import splash from "../public/dancers.svg";

const API = "http://127.0.0.1:8000";

type Results = {
  tempo_bpm: number;
  bounce_score: number;
  lock_score: number;
  beats_analyzed: number;
  overall_score: number;
  frames_found?: number;
  frames_total?: number;
};

type Status = "idle" | "uploading" | "processing" | "complete" | "error";

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [results, setResults] = useState<Results | null>(null);
  const [errorMsg, setErrorMsg] = useState("");
  const [progress, setProgress] = useState<Progress | null>(null);
  const [videoUrl, setVideoUrl] = useState("");

  function handleFile(f: File) {
    if (f.type === "video/mp4") setFile(f);
  }

  async function analyze() {
    if (!file) return;
    setStatus("uploading");
    setResults(null);
    setErrorMsg("");
    setProgress(null);

    const url = URL.createObjectURL(file);
    setVideoUrl(url);

    try {
      const form = new FormData();
      form.append("file", file);

      const res = await fetch(`${API}/analyze`, { method: "POST", body: form });
      if (!res.ok) throw new Error(`upload returned ${res.status}`);
      const { task_id } = await res.json();

      setStatus("processing");

      let misses = 0;
      while (true) {
        await new Promise((r) => setTimeout(r, 500));
        let data;
        try {
          const poll = await fetch(`${API}/results/${task_id}`);
          if (!poll.ok) throw new Error(`results returned ${poll.status}`);
          data = await poll.json();
          misses = 0;
        } catch (e) {
          // Ride out a brief hiccup; a long analysis shouldn't be lost to one.
          if (++misses >= 10) throw e;
          continue;
        }

        if (data.status === "complete") {
          setResults(data.results);
          setStatus("complete");
          return;
        }
        if (data.status === "failed") {
          setStatus("error");
          setErrorMsg(
            data.error?.includes("No pose detected")
              ? "No dancer found in this video. Try a clip where the whole body is visible."
              : "The analysis failed. The worker terminal shows what went wrong."
          );
          return;
        }
        if (data.progress) setProgress(data.progress);
      }
    } catch {
      setStatus("error");
      setErrorMsg("Lost contact with the backend. Check that the API is running, then try again.");
    } finally {
      URL.revokeObjectURL(url);
      setVideoUrl("");
    }
  }

  const overall = results ? results.overall_score : null;

  const busy = status === "uploading" || status === "processing";

  function getTag(score: number) {
    if (score >= 70) return { label: "fire 🔥", color: "var(--pink)" };
    if (score >= 40) return { label: "mid range", color: "var(--orange)" };
    return { label: "keep practicing", color: "var(--blue)" };
  }

  return (
    <main className={`page ${busy ? "busy" : ""}`}>
      <div className="stage">
        <Image src={splash} alt="" fill preload sizes="(max-width: 860px) 100vw, 65vw" />
        {busy && (
          <Scanner
            name={file?.name ?? ""}
            src={videoUrl}
            progress={progress}
            uploading={status === "uploading"}
          />
        )}
      </div>

      <div className="booth">
        <h1 className="title">Dance Judge Sim</h1>
        <p className="tagline">Get instant scores on dance videos!</p>
        <svg className="waves" viewBox="0 -5 512 54" fill="none" strokeWidth="2" aria-hidden="true">
          {["pink", "orange", "lime", "blue", "purple"].map((c, i) => (
            <path
              key={c}
              d={`M0 ${12 + i * 5} C64 ${-8 + i * 5} 64 ${-8 + i * 5} 128 ${12 + i * 5} S192 ${32 + i * 5} 256 ${12 + i * 5} S320 ${-8 + i * 5} 384 ${12 + i * 5} S448 ${32 + i * 5} 512 ${12 + i * 5}`}
              stroke={`var(--${c})`}
            />
          ))}
        </svg>

        <label
          className={`drop ${file ? "has-file" : ""}`}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const f = e.dataTransfer.files[0];
            if (f) handleFile(f);
          }}
        >
          <svg viewBox="0 0 100 100" aria-hidden="true">
            <path
              d="M12 92 C42 88 54 72 56 46 L36 50 L62 8 L92 44 L74 44 C74 76 50 96 12 92 Z"
              fill="var(--purple)"
              stroke="var(--ink)"
              strokeWidth="2.5"
              strokeLinejoin="round"
            />
          </svg>
          <span>
            <span className="drop-name">{file ? file.name : "Drag a video here or click to choose one"}</span>
            <br />
            MP4, best for old-school hip-hop
          </span>
          <input
            type="file"
            accept="video/mp4"
            className="sr-only"
            onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
          />
        </label>

        <button className="go" onClick={analyze} disabled={!file || busy}>
          {status === "uploading" ? "Uploading..." : status === "processing" ? "Analyzing..." : "Analyze performance"}
        </button>

        <div role="status">
          {status === "error" && <p className="status error">{errorMsg}</p>}
        </div>

        {results && overall !== null && (
          <>
            <div className="verdict">
              <div className="star">
                <svg viewBox="-36 -36 72 70" aria-hidden="true">
                  <path
                    d="M0 -32 L10 -12 L32 -9 L16 7 L20 29 L0 19 L-20 29 L-16 7 L-32 -9 L-10 -12 Z"
                    fill={getTag(overall).color}
                    stroke="var(--ink)"
                    strokeWidth="0.8"
                    strokeLinejoin="round"
                  />
                  <path
                    d="M0 -32 L10 -12 L32 -9 L16 7 L20 29 L0 19 L-20 29 L-16 7 L-32 -9 L-10 -12 Z"
                    transform="scale(0.86)"
                    fill="none"
                    stroke="var(--paper)"
                    strokeWidth="0.8"
                    strokeLinejoin="round"
                  />
                </svg>
                <div className="star-score">{overall}</div>
              </div>
              <div>
                <p>Overall score</p>
                <p className="verdict-tag">{getTag(overall).label}</p>
              </div>
            </div>

            <dl className="stats">
              {[
                { label: "Bounce", value: results.bounce_score.toFixed(1), unit: "/ 100", color: "var(--pink)", bar: true },
                { label: "Lock", value: results.lock_score.toFixed(1), unit: "/ 100", color: "var(--blue)", bar: true },
                { label: "Tempo", value: Math.round(results.tempo_bpm).toString(), unit: "BPM", color: "var(--orange)", bar: false },
                { label: "Beats analyzed", value: results.beats_analyzed.toString(), unit: "total", color: "var(--paper)", bar: false },
              ].map((s) => (
                <div key={s.label} className="stat" style={{ background: s.color }}>
                  <dt>{s.label}</dt>
                  <dd>
                    {s.value} <small>{s.unit}</small>
                    {s.bar && (
                      <div className="meter">
                        <div style={{ width: `${s.value}%` }} />
                      </div>
                    )}
                  </dd>
                </div>
              ))}
            </dl>

            {results.frames_total ? (
              <p className="coverage">
                Found a dancer in {results.frames_found?.toLocaleString()} of {results.frames_total.toLocaleString()} frames.
              </p>
            ) : null}
          </>
        )}
      </div>
    </main>
  );
}
