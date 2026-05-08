import { useMemo, useState } from "react";
import type { Alert } from "../types";
import { getApiBase } from "../config";

interface MalpracticeLogProps {
  alerts: Alert[];
  /** Hide the panel title when wrapped by an outer card */
  hideTitle?: boolean;
}

export function MalpracticeLog({ alerts, hideTitle }: MalpracticeLogProps) {
  const [filter, setFilter] = useState<"all" | "red" | "yellow">("all");

  const filtered = useMemo(() => {
    if (filter === "all") return alerts;
    return alerts.filter((a) => a.type === filter);
  }, [alerts, filter]);

  const redN = alerts.filter((a) => a.type === "red").length;
  const yellowN = alerts.filter((a) => a.type === "yellow").length;

  return (
    <div className="flex flex-col h-full min-h-0">
      {!hideTitle && (
        <h3 className="text-slate-400 text-sm font-semibold uppercase tracking-wider mb-2">Real-time alerts & malpractice log</h3>
      )}

      <div className="flex gap-1.5 mb-2 flex-shrink-0">
        {(["all", "red", "yellow"] as const).map((f) => (
          <button
            key={f}
            type="button"
            onClick={() => setFilter(f)}
            className={`text-[10px] uppercase tracking-wide rounded-md px-2 py-1 border transition-colors ${
              filter === f
                ? f === "red"
                  ? "border-red-500/50 bg-red-950/40 text-red-200"
                  : f === "yellow"
                    ? "border-amber-500/50 bg-amber-950/30 text-amber-200"
                    : "border-slate-500/60 bg-slate-800/80 text-slate-200"
                : "border-slate-800/80 text-slate-500 hover:border-slate-600 hover:text-slate-300"
            }`}
          >
            {f} {f === "all" ? `(${alerts.length})` : f === "red" ? `(${redN})` : `(${yellowN})`}
          </button>
        ))}
      </div>

      <div className="flex-1 overflow-y-auto space-y-2 pr-1 max-h-[320px] lg:max-h-[min(40vh,420px)] custom-scrollbar">
        {filtered.length === 0 && (
          <p className="text-slate-600 text-sm py-6 text-center border border-dashed border-slate-800/80 rounded-lg">
            {alerts.length === 0 ? "No alerts in this session." : "Nothing in this filter."}
          </p>
        )}
        {filtered.map((a) =>
          a.type === "red" ? (
            <div
              key={a.id}
              className="rounded-lg border-2 border-red-500/70 bg-gradient-to-br from-red-950/50 to-slate-950/40 p-3 shadow-[0_0_20px_rgba(239,68,68,0.12)]"
            >
              <p className="text-red-400 font-bold text-xs uppercase tracking-[0.15em]">Malpractice</p>
              <p className="text-slate-100 text-sm mt-1.5 leading-snug">{a.message}</p>
              {(a.confidence !== undefined || a.detection_duration_sec !== undefined || a.hand_side || a.session_ref) && (
                <p className="text-[11px] text-slate-400 mt-2">
                  {a.confidence !== undefined ? `Conf ${Math.round(a.confidence * 100)}%` : ""}
                  {a.detection_duration_sec !== undefined ? ` · ${a.detection_duration_sec.toFixed(1)}s` : ""}
                  {a.hand_side ? ` · ${a.hand_side}` : ""}
                  {a.session_ref ? ` · ${a.session_ref}` : ""}
                </p>
              )}
              {a.proof_url && (
                <a
                  className="text-xs text-sky-300 hover:text-sky-200 underline mt-2 inline-flex items-center gap-1 font-medium"
                  href={`${getApiBase()}${a.proof_url}`}
                  target="_blank"
                  rel="noreferrer"
                >
                  Open proof snapshot ↗
                </a>
              )}
              <time className="text-[10px] text-slate-500 mt-2 block font-mono">
                {new Date(a.timestamp * 1000).toLocaleTimeString()}
              </time>
            </div>
          ) : (
            <div
              key={a.id}
              className="rounded-lg border border-amber-500/45 bg-amber-950/15 p-2.5 hover:bg-amber-950/25 transition-colors"
            >
              <p className="text-amber-200/90 text-sm leading-snug">{a.message}</p>
              {(a.confidence !== undefined || a.detection_duration_sec !== undefined || a.hand_side || a.session_ref) && (
                <p className="text-[11px] text-slate-500 mt-1.5">
                  {a.confidence !== undefined ? `Conf ${Math.round(a.confidence * 100)}%` : ""}
                  {a.detection_duration_sec !== undefined ? ` · ${a.detection_duration_sec.toFixed(1)}s` : ""}
                  {a.hand_side ? ` · ${a.hand_side}` : ""}
                  {a.session_ref ? ` · ${a.session_ref}` : ""}
                </p>
              )}
              <time className="text-[10px] text-slate-500 mt-1 block font-mono">
                {new Date(a.timestamp * 1000).toLocaleTimeString()}
              </time>
            </div>
          )
        )}
      </div>
    </div>
  );
}
