import type { Alert } from "../types";

interface AlertTimelineProps {
  alerts: Alert[];
  onClear?: () => void;
}

export function AlertTimeline({ alerts, onClear }: AlertTimelineProps) {
  const recent = alerts.slice(0, 16);

  return (
    <div className="rounded-xl bg-slate-950/60 border border-slate-800/85 px-3 py-2.5 shadow-inner shadow-black/30">
      <div className="flex items-center justify-between mb-2 gap-2">
        <p className="text-[11px] uppercase tracking-[0.2em] text-slate-500">Alert ribbon</p>
        <div className="flex items-center gap-2">
          <span className="text-[10px] text-slate-600 font-mono">{recent.length} shown</span>
          {onClear && (
            <button
              type="button"
              onClick={onClear}
              disabled={alerts.length === 0}
              className="text-[10px] text-slate-500 hover:text-slate-300 disabled:opacity-40"
            >
              Clear
            </button>
          )}
        </div>
      </div>
      <div className="flex items-center gap-1.5 overflow-x-auto pb-1 custom-scrollbar">
        {recent.length === 0 && <span className="text-[11px] text-slate-600">No alerts yet — session clean.</span>}
        {recent.map((a) => (
          <div
            key={a.id}
            className="flex-shrink-0 px-2.5 py-1.5 rounded-lg border border-slate-800/90 bg-slate-900/40 text-[10px] font-medium flex items-center gap-2 shadow-sm max-w-[200px]"
            title={a.message}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full flex-shrink-0 ${a.type === "red" ? "bg-red-400 shadow-[0_0_6px_rgba(248,113,113,0.8)]" : "bg-amber-300"}`}
            />
            <span className="truncate text-slate-200">{a.message}</span>
            <span className="text-[9px] text-slate-500 font-mono flex-shrink-0">
              {new Date(a.timestamp * 1000).toLocaleTimeString([], {
                hour: "2-digit",
                minute: "2-digit",
                second: "2-digit",
              })}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
