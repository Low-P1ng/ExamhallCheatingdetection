import { useMemo, useState, useEffect } from "react";
import type { StreamStatusDetail } from "../types";

interface SuspicionTimelineProps {
  statusDetail: StreamStatusDetail;
}

export function SuspicionTimeline({ statusDetail }: SuspicionTimelineProps) {
  const timeline = statusDetail.suspicion_timeline ?? [];
  const compact = useMemo(() => timeline.slice(-40), [timeline]);
  const [selectedIdx, setSelectedIdx] = useState(0);
  useEffect(() => {
    setSelectedIdx(Math.max(0, compact.length - 1));
  }, [compact.length]);
  const selected = compact[selectedIdx];

  return (
    <div className="mt-1 rounded-xl bg-slate-950/55 border border-slate-800/80 px-3 py-2.5 shadow-inner shadow-black/20">
      <div className="flex items-center justify-between mb-1.5">
        <p className="text-[11px] uppercase tracking-[0.2em] text-slate-500">Suspicion timeline</p>
        <span className="text-[10px] text-slate-600 font-mono">{compact.length} pts</span>
      </div>
      <div className="flex items-center gap-1.5 overflow-x-auto pb-1 custom-scrollbar">
        {compact.length === 0 && <span className="text-[11px] text-slate-600">No timeline data yet.</span>}
        {compact.map((t, idx) => {
          const color = t.color === "red" ? "bg-red-400 shadow-[0_0_8px_rgba(248,113,113,0.7)]" : t.color === "yellow" ? "bg-amber-300" : "bg-emerald-400";
          return (
            <button
              key={`${t.timestamp}-${idx}`}
              type="button"
              className={`h-3 w-3 shrink-0 rounded-full ${color} transition-transform hover:scale-125 ${selectedIdx === idx ? "ring-2 ring-offset-1 ring-offset-slate-950 ring-white/80" : ""}`}
              title={`${t.level} | ${t.reason} | ${t.risk_score}%`}
              onClick={() => setSelectedIdx(idx)}
            />
          );
        })}
      </div>
      {selected && (
        <p className="mt-2 text-[11px] text-slate-400">
          {new Date(selected.timestamp * 1000).toLocaleTimeString()} • {selected.level} • {selected.reason} • conf {Math.round(selected.confidence * 100)}%
        </p>
      )}
    </div>
  );
}
