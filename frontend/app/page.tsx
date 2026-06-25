"use client";

import { useState, useRef } from "react";

type Results = {
  tempo_bpm: number;
  bounce_score: number;
  lock_score: number;
  beats_analyzed: number;
};

type Status = "idle" | "uploading" | "processing" | "complete" | "error";

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [results, setResults] = useState<Results | null>(null);
  const [errorMsg, setErrorMsg] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);

  function handleFile(f: File) {
    if (f.type === "video/mp4") setFile(f);
  }

  async function analyze() {
    if (!file) return;
    setStatus("uploading");
    setResults(null);
    setErrorMsg("");

    try {
      const form = new FormData();
      form.append("file", file);

      const res = await fetch("http://127.0.0.1:8000/analyze", {
        method: "POST",
        body: form,
      });
      const data = await res.json();
      const taskId = data.task_id;

      setStatus("processing");

      const interval = setInterval(async () => {
        const poll = await fetch(`http://127.0.0.1:8000/results/${taskId}`);
        const pollData = await poll.json();

        if (pollData.status === "complete") {
          clearInterval(interval);
          setResults(pollData.results);
          setStatus("complete");
        }
      }, 3000);
    } catch {
      setStatus("error");
      setErrorMsg("Could not reach the backend — is it running?");
    }
  }

  const overall =
    results ? Math.round((results.bounce_score + results.lock_score) / 2) : null;

  function getTag(score: number) {
    if (score >= 70) return { label: "fire 🔥", color: "#ed93b1" };
    if (score >= 40) return { label: "mid range", color: "#fac775" };
    return { label: "keep practicing", color: "#afa9ec" };
  }

  return (
    <main
      style={{
        minHeight: "100vh",
        background: "#0d0d1a",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: "2rem",
        fontFamily: "var(--font-geist-sans, sans-serif)",
      }}
    >
      <div style={{ width: "100%", maxWidth: "480px" }}>

        {/* header */}
        <div style={{ textAlign: "center", marginBottom: "2rem" }}>
          <h1 style={{ fontSize: "2rem", fontWeight: 500, color: "#fff", margin: 0 }}>
            <span style={{ color: "#ed93b1" }}>Dance</span>{" "}
            <span style={{ color: "#5dcaa5" }}>Judge</span>{" "}
            <span style={{ color: "#ef9f27" }}>Sim</span>
          </h1>
          <p style={{ color: "rgba(255,255,255,0.4)", fontSize: "14px", marginTop: "6px" }}>
            drop a video. get a verdict.
          </p>
        </div>

        {/* upload zone */}
        <div
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const f = e.dataTransfer.files[0];
            if (f) handleFile(f);
          }}
          style={{
            border: `1.5px dashed ${file ? "#5dcaa5" : "rgba(255,255,255,0.2)"}`,
            borderStyle: file ? "solid" : "dashed",
            borderRadius: "16px",
            padding: "2.5rem 1.5rem",
            textAlign: "center",
            cursor: "pointer",
            background: file ? "rgba(29,158,117,0.08)" : "rgba(255,255,255,0.04)",
            marginBottom: "1rem",
            transition: "border-color 0.2s",
          }}
        >
          <div style={{ fontSize: "2rem", color: "#5dcaa5", marginBottom: "8px" }}>↑</div>
          <div style={{ color: "rgba(255,255,255,0.7)", fontSize: "15px" }}>
            {file ? file.name : "drag and drop or click to upload"}
          </div>
          <div style={{ color: "rgba(255,255,255,0.3)", fontSize: "12px", marginTop: "4px" }}>
            mp4 · old-school hip-hop only
          </div>
          <input
            ref={inputRef}
            type="file"
            accept="video/mp4"
            style={{ display: "none" }}
            onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
          />
        </div>

        {/* analyze button */}
        <button
          onClick={analyze}
          disabled={!file || status === "uploading" || status === "processing"}
          style={{
            width: "100%",
            padding: "14px",
            borderRadius: "12px",
            border: "none",
            background: "linear-gradient(135deg, #d4538e, #7f77dd)",
            color: "#fff",
            fontSize: "15px",
            fontWeight: 500,
            cursor: !file || status === "uploading" || status === "processing" ? "not-allowed" : "pointer",
            opacity: !file || status === "uploading" || status === "processing" ? 0.4 : 1,
            marginBottom: "1.5rem",
            transition: "opacity 0.2s",
          }}
        >
          {status === "uploading" ? "uploading..." : status === "processing" ? "analyzing..." : "analyze performance ↗"}
        </button>

        {/* status */}
        {(status === "uploading" || status === "processing") && (
          <div style={{
            display: "flex", alignItems: "center", gap: "10px",
            background: "rgba(255,255,255,0.05)", borderRadius: "10px",
            padding: "12px 16px", marginBottom: "1.5rem",
            fontSize: "13px", color: "rgba(255,255,255,0.6)",
          }}>
            <div style={{
              width: "14px", height: "14px",
              border: "2px solid rgba(255,255,255,0.15)",
              borderTopColor: "#5dcaa5", borderRadius: "50%",
              animation: "spin 0.8s linear infinite", flexShrink: 0,
            }} />
            {status === "uploading" ? "uploading video..." : "analyzing movement and beat alignment..."}
          </div>
        )}

        {/* error */}
        {status === "error" && (
          <p style={{ color: "#f09595", fontSize: "13px", marginBottom: "1rem" }}>{errorMsg}</p>
        )}

        {/* results */}
        {results && (
          <>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "12px", marginBottom: "12px" }}>
              {[
                { label: "bounce score", value: results.bounce_score.toFixed(1), unit: "/ 100", color: "#d4538e", labelColor: "#ed93b1", bar: true },
                { label: "lock score", value: results.lock_score.toFixed(1), unit: "/ 100", color: "#7f77dd", labelColor: "#afa9ec", bar: true },
                { label: "tempo", value: Math.round(results.tempo_bpm).toString(), unit: "BPM", color: "#1d9e75", labelColor: "#5dcaa5", bar: false },
                { label: "beats analyzed", value: results.beats_analyzed.toString(), unit: "total", color: "#ef9f27", labelColor: "#fac775", bar: false },
              ].map((card) => (
                <div
                  key={card.label}
                  style={{
                    borderRadius: "14px",
                    padding: "1.25rem",
                    background: `${card.color}22`,
                    border: `1px solid ${card.color}55`,
                  }}
                >
                  <div style={{ fontSize: "11px", textTransform: "uppercase", letterSpacing: "1px", color: card.labelColor, marginBottom: "6px", fontWeight: 500 }}>
                    {card.label}
                  </div>
                  <div style={{ fontSize: "2rem", fontWeight: 500, color: "#fff", lineHeight: 1 }}>{card.value}</div>
                  <div style={{ fontSize: "13px", color: "rgba(255,255,255,0.4)", marginTop: "4px" }}>{card.unit}</div>
                  {card.bar && (
                    <div style={{ marginTop: "10px", height: "4px", background: "rgba(255,255,255,0.08)", borderRadius: "4px", overflow: "hidden" }}>
                      <div style={{ height: "100%", width: `${card.value}%`, background: card.color, borderRadius: "4px", transition: "width 1s ease" }} />
                    </div>
                  )}
                </div>
              ))}
            </div>

            {/* overall */}
            {overall !== null && (
              <div style={{
                borderRadius: "14px", padding: "1.5rem",
                background: "rgba(255,255,255,0.05)",
                border: "1px solid rgba(255,255,255,0.1)",
                textAlign: "center",
              }}>
                <div style={{ fontSize: "11px", textTransform: "uppercase", letterSpacing: "1px", color: "rgba(255,255,255,0.4)", marginBottom: "8px" }}>
                  overall score
                </div>
                <div style={{ fontSize: "3rem", fontWeight: 500, color: "#fff" }}>{overall}</div>
                <div style={{
                  display: "inline-block", marginTop: "8px",
                  padding: "4px 14px", borderRadius: "20px",
                  fontSize: "12px", fontWeight: 500,
                  background: `${getTag(overall).color}33`,
                  color: getTag(overall).color,
                }}>
                  {getTag(overall).label}
                </div>
              </div>
            )}
          </>
        )}
      </div>

      <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
    </main>
  );
}