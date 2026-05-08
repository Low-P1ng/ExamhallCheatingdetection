import { useEffect, useRef } from "react";
import type { StreamStatusDetail } from "../types";

interface CameraFeedProps {
  frame: string | null;
  connected: boolean;
  error: string | null;
  hasRedAlert: boolean;
  statusDetail?: StreamStatusDetail;
  paused?: boolean;
  riskLevel?: string;
}

function riskAccent(level: string | undefined): string {
  if (!level) return "text-slate-300";
  if (level === "Critical" || level === "High Risk") return "text-red-300";
  if (level === "Medium Risk") return "text-amber-200";
  if (level === "Low Risk") return "text-sky-200";
  return "text-emerald-200";
}

/** Live Base64 feed with tactical overlay + live AI HUD */
export function CameraFeed({
  frame,
  connected,
  error,
  hasRedAlert,
  statusDetail,
  paused,
  riskLevel,
}: CameraFeedProps) {
  const imgRef = useRef<HTMLImageElement>(null);

  useEffect(() => {
    if (!frame || !imgRef.current) return;
    imgRef.current.src = `data:image/jpeg;base64,${frame}`;
  }, [frame]);

  const behavior = statusDetail?.behavior_label ?? "—";
  const attention = statusDetail?.attention_score ?? null;
  const writingConf = statusDetail?.writing_confidence != null ? Math.round(statusDetail.writing_confidence * 100) : null;
  const pitch = statusDetail?.pitch;
  const yaw = statusDetail?.yaw;
  const peek = statusDetail?.possible_downward_peeking ?? false;

  return (
    <div className="relative h-full w-full flex flex-col min-h-0">
      <div
        className={`
          relative overflow-hidden bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950
          flex items-center justify-center flex-1 min-h-0
          rounded-2xl shadow-[0_0_40px_rgba(15,23,42,0.9)] ring-1 ring-slate-800/80
          border-[3px] transition-all duration-300
          ${hasRedAlert ? "border-red-500/90 shadow-[0_0_35px_rgba(239,68,68,0.35)]" : "border-slate-700/90"}
        `}
        style={{ aspectRatio: "16/9", minHeight: "min(50vh, 360px)" }}
      >
        <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_20%_0%,rgba(52,211,153,0.12),transparent_45%),radial-gradient(circle_at_80%_100%,rgba(56,189,248,0.08),transparent_40%),repeating-linear-gradient(to_bottom,rgba(15,23,42,0.88),rgba(15,23,42,0.88)_1px,rgba(30,41,59,0.35)_1px,rgba(30,41,59,0.35)_2px)] mix-blend-screen opacity-55" />

        <div className="pointer-events-none absolute inset-3 border border-slate-700/50 rounded-xl">
          <div className="absolute -top-1 -left-1 h-10 w-10 border-t-2 border-l-2 border-emerald-400/80 rounded-tl-xl shadow-[0_0_12px_rgba(52,211,153,0.4)]" />
          <div className="absolute -top-1 -right-1 h-10 w-10 border-t-2 border-r-2 border-cyan-400/50 rounded-tr-xl" />
          <div className="absolute -bottom-1 -left-1 h-10 w-10 border-b-2 border-l-2 border-cyan-400/40 rounded-bl-xl" />
          <div className="absolute -bottom-1 -right-1 h-10 w-10 border-b-2 border-r-2 border-emerald-400/70 rounded-br-xl shadow-[0_0_12px_rgba(52,211,153,0.25)]" />
        </div>

        <div className="absolute top-3 left-3 z-20 flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-2 rounded-full bg-black/75 backdrop-blur-sm px-3 py-1.5 text-xs font-medium text-slate-100 shadow-lg border border-slate-600/60">
            <span
              className={`h-2 w-2 rounded-full ${connected ? "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.9)]" : "bg-red-500"} ${connected ? "animate-pulse" : ""}`}
            />
            <span className="uppercase tracking-[0.2em] text-[10px] text-slate-400">Cam 01</span>
            <span className="text-[11px] text-slate-100">Hall A · Live</span>
          </div>
          {paused && (
            <span className="rounded-full border border-amber-500/50 bg-amber-950/80 px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wider text-amber-200">
              Paused
            </span>
          )}
        </div>

        <div className="absolute top-3 right-3 z-20 flex flex-col items-end gap-1.5 text-[10px]">
          <span className="rounded-full bg-slate-950/85 border border-slate-600/70 px-2.5 py-1 text-slate-200 font-mono shadow-md">
            {connected ? "STREAM OK" : "NO STREAM"}
          </span>
          {riskLevel && (
            <span className={`rounded-md border border-slate-700/80 bg-black/60 px-2 py-0.5 font-mono ${riskAccent(riskLevel)}`}>
              RISK · {riskLevel}
            </span>
          )}
        </div>

        {error && (
          <div className="absolute inset-0 flex items-center justify-center bg-black/92 text-red-400 p-4 text-center text-sm z-10 leading-relaxed">
            {error}
          </div>
        )}
        {!frame && !error && (
          <div className="absolute inset-0 flex flex-col items-center justify-center text-slate-500 text-sm z-10 gap-2">
            <span className="h-8 w-8 rounded-full border-2 border-slate-600 border-t-emerald-400 animate-spin" />
            Connecting to live feed…
          </div>
        )}
        {frame && <img ref={imgRef} alt="Hall A live feed" className="relative max-w-full max-h-full w-full h-full object-contain z-0" />}

        {statusDetail && !error && (
          <div className="pointer-events-none absolute bottom-0 inset-x-0 z-20 bg-gradient-to-t from-black/85 via-black/45 to-transparent pt-8 pb-2 px-3">
            <div className="flex flex-wrap items-end justify-between gap-2 text-[10px] sm:text-[11px]">
              <div className="space-y-0.5 max-w-[70%]">
                <p className="text-slate-400 uppercase tracking-[0.15em]">Behavior</p>
                <p className="text-slate-100 font-medium leading-snug line-clamp-2">{behavior}</p>
              </div>
              <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-slate-300 justify-end">
                {attention != null && (
                  <span>
                    ATTN <span className="text-emerald-300">{attention.toFixed(0)}%</span>
                  </span>
                )}
                {writingConf != null && (
                  <span>
                    WRITE <span className="text-cyan-300">{writingConf}%</span>
                  </span>
                )}
                {peek && <span className="text-amber-300 animate-pulse">DOWN-PEEK</span>}
                {pitch != null && yaw != null && (
                  <span className="text-slate-500 hidden sm:inline">
                    P{pitch?.toFixed(0)}° Y{yaw?.toFixed(0)}°
                  </span>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
