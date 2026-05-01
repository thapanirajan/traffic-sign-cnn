"use client";

import { useEffect, useRef, useState } from "react";

type Prediction = {
  label: string;
  message: string;
  confidence: number;
  index: number;
  alert: string;
};

export default function Home() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState<string | null>(null);

  const apiBaseUrl =
    process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

  const isSpeedLimit =
    prediction?.label &&
    ["00001", "00002", "00003", "00004", "00005", "00007"].includes(
      prediction.label,
    );

  const stopCamera = () => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraActive(false);
  };

  const resetResult = () => {
    setPrediction(null);
    setPredictError(null);
  };

  const startCamera = async () => {
    setCameraError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false,
      });

      streamRef.current = stream;
      setCameraActive(true);
    } catch (err) {
      stopCamera();
      const message =
        err instanceof Error ? err.message : "Camera permission denied.";
      setCameraError(message);
    }
  };

  const onCameraClick = async () => {
    if (cameraActive) {
      stopCamera();
      return;
    }
    await startCamera();
  };

  const predictWithBlob = async (blob: Blob, filename = "image.jpg") => {
    resetResult();
    setPredicting(true);
    try {
      const form = new FormData();
      form.append("file", blob, filename);

      const res = await fetch(`${apiBaseUrl}/api/predict?model=improved`, {
        method: "POST",
        body: form,
      });

      if (!res.ok) {
        const text = await res.text();
        throw new Error(text || `Request failed (${res.status})`);
      }

      const json = (await res.json()) as Prediction;
      setPrediction(json);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Prediction request failed.";
      setPredictError(message);
    } finally {
      setPredicting(false);
    }
  };

  const onFileChange = (file: File | null) => {
    setSelectedFile(file);
    resetResult();
    if (!file) {
      setPreviewUrl(null);
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
  };

  const onPredictClick = async () => {
    if (!selectedFile) return;
    await predictWithBlob(selectedFile, selectedFile.name);
  };

  const captureFrame = async () => {
    if (!videoRef.current) return;
    const video = videoRef.current;
    const w = video.videoWidth;
    const h = video.videoHeight;
    if (!w || !h) return;

    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, w, h);

    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob(resolve, "image/jpeg", 0.92),
    );
    if (!blob) return;

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const url = URL.createObjectURL(blob);
    setPreviewUrl(url);
    setSelectedFile(null);
    await predictWithBlob(blob, "camera.jpg");
  };

  useEffect(() => {
    const videoEl = videoRef.current;
    return () => {
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      if (videoEl) videoEl.srcObject = null;
    };
  }, []);

  useEffect(() => {
    if (!cameraActive) return;

    const videoEl = videoRef.current;
    const stream = streamRef.current;
    if (!videoEl || !stream) return;

    videoEl.srcObject = stream;
    void videoEl.play().catch((err) => {
      const message =
        err instanceof Error ? err.message : "Unable to start video playback.";
      setCameraError(message);
    });
  }, [cameraActive]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  return (
    <main className="min-h-screen px-6 pb-14 pt-10">
      <div className="mx-auto w-full max-w-6xl">
        <header className="text-center">
          <div className="pill mx-auto">
            <span className="inline-block h-2 w-2 rounded-full bg-cyan-300 shadow-[0_0_18px_rgba(34,211,238,0.5)]" />
            <span>AI VISION • ONLINE</span>
          </div>

          <h1 className="hero-title mt-6 text-balance text-5xl sm:text-6xl lg:text-7xl">
            Traffic Sign Recognition
          </h1>

          <p className="mx-auto mt-4 max-w-3xl text-pretty text-sm text-white/60 sm:text-base">
            AI-powered traffic sign detection for next-generation autonomous driving
            systems
          </p>

          <div className="mt-8 flex flex-col items-center justify-center gap-4 sm:flex-row">
            <label className="btn-primary cursor-pointer">
              <UploadIcon />
              <span>Upload Image</span>
              <input
                className="hidden"
                type="file"
                accept="image/*"
                onChange={(e) => onFileChange(e.target.files?.[0] ?? null)}
              />
            </label>

            <button type="button" className="btn-ghost" onClick={onCameraClick}>
              <CameraIcon />
              <span>{cameraActive ? "Stop Camera" : "Use Camera"}</span>
            </button>

            <button
              type="button"
              className="btn-ghost"
              onClick={onPredictClick}
              disabled={!selectedFile || predicting}
            >
              <span>{predicting ? "Predicting..." : "Predict"}</span>
            </button>
          </div>
        </header>

        <section className="mt-14">
          <div className="glass glass-border panel-grid mx-auto h-[520px] w-full max-w-5xl rounded-[28px] p-6 sm:h-[600px] sm:p-8">
            <span className="corner-arc tl" />
            <span className="corner-arc tr" />

            <div className="relative z-10 h-full">
              {prediction?.alert ? (
                <div className="absolute left-1/2 top-4 z-20 w-[min(720px,92%)] -translate-x-1/2 sm:top-5">
                  <div
                    className={`glass glass-border flex items-center justify-between gap-3 rounded-2xl px-4 py-3 text-sm font-semibold ${
                      isSpeedLimit
                        ? "bg-white/10"
                        : "bg-white/8"
                    }`}
                  >
                    <span className="text-white/90">{prediction.alert}</span>
                    <button
                      type="button"
                      className="rounded-full border border-white/10 bg-white/5 px-3 py-1 text-xs font-semibold text-white/70 hover:bg-white/10"
                      onClick={() => setPrediction(null)}
                    >
                      Dismiss
                    </button>
                  </div>
                </div>
              ) : null}
              {cameraActive ? (
                <div className="relative h-full">
                  <div className="absolute inset-0 rounded-[22px] border border-white/10 bg-black/20 backdrop-blur-sm" />
                  <div className="absolute inset-2 overflow-hidden rounded-[18px] border border-white/10 bg-black/30 sm:inset-3">
                    <video
                      ref={videoRef}
                      className="h-full w-full object-cover"
                      playsInline
                      muted
                    />
                  </div>
                  <div className="absolute left-1/2 top-5 -translate-x-1/2 rounded-full border border-white/10 bg-black/30 px-3 py-1 text-[11px] font-semibold tracking-wide text-white/70 backdrop-blur sm:top-6">
                    Live Camera Feed
                  </div>
                  <div className="absolute bottom-5 left-1/2 -translate-x-1/2 sm:bottom-6">
                    <button
                      type="button"
                      className="btn-primary"
                      onClick={captureFrame}
                      disabled={predicting}
                    >
                      {predicting ? "Predicting..." : "Capture & Predict"}
                    </button>
                  </div>
                </div>
              ) : (
                <div className="grid h-full place-items-center">
                  {previewUrl ? (
                    <div className="glass glass-border w-full overflow-hidden rounded-2xl bg-black/20">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={previewUrl}
                        alt="Preview"
                        className="h-[420px] w-full object-contain sm:h-[520px]"
                      />
                    </div>
                  ) : (
                    <div className="text-center">
                      <div className="mx-auto grid h-16 w-16 place-items-center rounded-2xl border border-white/10 bg-white/5 backdrop-blur">
                        <ImageIcon />
                      </div>
                      <p className="mt-4 text-sm font-semibold text-white/70">
                        Awaiting input signal
                      </p>
                      <p className="mt-2 text-xs text-white/45">
                        Upload an image or activate camera
                      </p>
                      {cameraError ? (
                        <p className="mt-3 text-xs text-red-200/80">
                          {cameraError}
                        </p>
                      ) : null}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </section>

        <section className="mx-auto mt-8 w-full max-w-5xl">
          <div className="glass glass-border grid gap-4 rounded-2xl p-6 sm:grid-cols-2">
            <div>
              <p className="text-xs font-semibold tracking-wide text-white/60">
                Predicted label
              </p>
              <p className="mt-2 text-2xl font-semibold text-white/90">
                {prediction?.label ?? "—"}
              </p>
              <p className="mt-1 text-sm text-white/60">
                {prediction?.message ?? "Upload/capture an image to predict."}
              </p>
              {prediction?.alert ? (
                <p className="mt-3 text-sm font-semibold text-white/80">
                  Alert: {prediction.alert}
                </p>
              ) : null}
              {predictError ? (
                <p className="mt-3 text-sm text-red-200/80">{predictError}</p>
              ) : null}
            </div>

            <div>
              <p className="text-xs font-semibold tracking-wide text-white/60">
                Confidence
              </p>
              <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-white/10">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-sky-400 to-fuchsia-400"
                  style={{
                    width: `${Math.round((prediction?.confidence ?? 0) * 100)}%`,
                  }}
                />
              </div>
              <p className="mt-2 text-sm text-white/60">
                {prediction
                  ? `${Math.round(prediction.confidence * 100)}%`
                  : "0%"}
              </p>
            </div>
          </div>
        </section>
      </div>
    </main>
  );
}

function UploadIcon() {
  return (
    <svg
      width="18"
      height="18"
      viewBox="0 0 24 24"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <path
        d="M12 16V4m0 0l-4 4m4-4l4 4"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function CameraIcon() {
  return (
    <svg
      width="18"
      height="18"
      viewBox="0 0 24 24"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <path
        d="M9 7l1.2-2h3.6L15 7h3a3 3 0 013 3v8a3 3 0 01-3 3H6a3 3 0 01-3-3v-8a3 3 0 013-3h3z"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinejoin="round"
      />
      <path
        d="M12 17a4 4 0 100-8 4 4 0 000 8z"
        stroke="currentColor"
        strokeWidth="2"
      />
    </svg>
  );
}

function ImageIcon() {
  return (
    <svg
      width="22"
      height="22"
      viewBox="0 0 24 24"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <path
        d="M4 6a2 2 0 012-2h12a2 2 0 012 2v12a2 2 0 01-2 2H6a2 2 0 01-2-2V6z"
        stroke="rgb(34 211 238 / 0.95)"
        strokeWidth="2"
      />
      <path
        d="M8.5 10.5a1.5 1.5 0 110-3 1.5 1.5 0 010 3z"
        fill="rgb(34 211 238 / 0.9)"
      />
      <path
        d="M20 16l-5-5-4 4-2-2-5 5"
        stroke="rgb(34 211 238 / 0.95)"
        strokeWidth="2"
        strokeLinejoin="round"
      />
    </svg>
  );
}
