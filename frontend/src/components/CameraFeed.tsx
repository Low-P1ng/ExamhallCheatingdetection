import { useEffect, useRef } from "react";

interface CameraFeedProps {
  frame: string | null;
  connected: boolean;
  error: string | null;
  hasRedAlert: boolean;
}

/** Live Base64 feed with overlay "Camera 1: Hall A (Live)" and red border flash on malpractice. */
export function CameraFeed({ frame, connected, error, hasRedAlert }: CameraFeedProps) {
  const imgRef = useRef<HTMLImageElement>(null);

  useEffect(() => {
    if (!frame || !imgRef.current) return;
    imgRef.current.src = `data:image/jpeg;base64,${frame}`;
  }, [frame]);

  return (
    <div className="relative h-full w-full">
      <div
        className={`
          relative overflow-hidden bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950
          flex items-center justify-center
          rounded-2xl shadow-[0_0_40px_rgba(15,23,42,0.9)] ring-1 ring-slate-800/80
          border-[3px] transition-all duration-300
          ${hasRedAlert ? "border-red-500/90 shadow-red-900/70 animate-[pulse_1.6s_ease-in-out_infinite]" : "border-slate-700/90"}
        `}
        style={{ aspectRatio: "16/9", minHeight: "360px" }}
      >
        {/* Scanline / glass overlay */}
        <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_top,_rgba(148,163,184,0.18),transparent_55%),repeating-linear-gradient(to_bottom,rgba(15,23,42,0.9),rgba(15,23,42,0.9)_1px,rgba(15,23,42,0.8)_1px,rgba(15,23,42,0.8)_3px)] mix-blend-screen opacity-60" />

        {/* Corner brackets */}
        <div className="pointer-events-none absolute inset-4 border border-slate-700/60 rounded-xl">
          <div className="absolute -top-1 -left-1 h-8 w-8 border-t-2 border-l-2 border-emerald-400/70 rounded-tl-lg" />
          <div className="absolute -top-1 -right-1 h-8 w-8 border-t-2 border-r-2 border-emerald-400/40 rounded-tr-lg" />
          <div className="absolute -bottom-1 -left-1 h-8 w-8 border-b-2 border-l-2 border-emerald-400/40 rounded-bl-lg" />
          <div className="absolute -bottom-1 -right-1 h-8 w-8 border-b-2 border-r-2 border-emerald-400/70 rounded-br-lg" />
        </div>

        {/* Overlay label */}
        <div className="absolute top-4 left-4 z-20 flex items-center gap-2 rounded-full bg-black/70 px-3.5 py-1.5 text-xs font-medium text-slate-200 shadow-lg shadow-black/60 border border-slate-700/80">
          <span
            className={`h-2 w-2 rounded-full ${connected ? "bg-emerald-400" : "bg-red-500"} ${connected ? "animate-pulse" : ""}`}
          />
          <span className="uppercase tracking-[0.18em] text-[10px] text-slate-400">Camera 1</span>
          <span className="text-[11px] text-slate-100">Hall A (Live)</span>
        </div>

        {/* Status pill */}
        <div className="absolute top-4 right-4 z-20 flex items-center gap-2 text-[11px]">
          <span className="rounded-full bg-slate-900/80 border border-slate-700/80 px-2 py-0.5 text-slate-300 font-mono">
            {connected ? "STREAM: ACTIVE" : "STREAM: CONNECTING"}
          </span>
        </div>

        {/* Content */}
        {error && (
          <div className="absolute inset-0 flex items-center justify-center bg-black/90 text-red-400 p-4 text-center text-sm z-10">
            {error}
          </div>
        )}
        {!frame && !error && (
          <div className="absolute inset-0 flex items-center justify-center text-slate-500 text-sm z-10">
            Connecting to feed…
          </div>
        )}
        {frame && (
          <img
            ref={imgRef}
            alt="Hall A live feed"
            className="relative max-w-full max-h-full w-full h-full object-contain z-0"
          />
        )}
      </div>
    </div>
  );
}
