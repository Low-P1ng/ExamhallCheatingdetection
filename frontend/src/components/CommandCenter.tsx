import type { Alert, StreamStatusDetail } from "../types";
import { NeonPanel } from "./NeonPanel";

interface CommandCenterProps {
  statusDetail: StreamStatusDetail;
  alerts: Alert[];
}

export function CommandCenter({ statusDetail, alerts }: CommandCenterProps) {
  const persons = statusDetail.persons ?? [];
  const risk = Math.round(statusDetail.risk_score ?? 0);
  const level = statusDetail.risk_level ?? "Safe";
  const sessionRef = statusDetail.session_ref ?? "—";
  const redCount = alerts.filter((a) => a.type === "red").length;
  const yellowCount = alerts.filter((a) => a.type === "yellow").length;

  const riskCls =
    risk >= 75 ? "text-red-400" : risk >= 45 ? "text-amber-300" : risk >= 25 ? "text-sky-300" : "text-emerald-400";

  return (
    <NeonPanel title="Command center" accent="violet" subtitle={`Session ${sessionRef}`}>
      <div className="rounded-lg border border-slate-800/90 bg-slate-950/60 px-3 py-2 mb-3">
        <p className="text-[10px] uppercase tracking-wider text-slate-500 mb-1">Global session risk</p>
        <div className="flex items-baseline justify-between gap-2">
          <span className={`text-2xl font-bold font-mono ${riskCls}`}>{risk}%</span>
          <span className="text-sm font-medium text-slate-300">{level}</span>
        </div>
      </div>

      <div className="flex flex-wrap gap-3 text-[11px] text-slate-400 mb-3">
        <span>
          Red: <span className="text-red-300 font-mono">{redCount}</span>
        </span>
        <span>
          Yellow: <span className="text-amber-200 font-mono">{yellowCount}</span>
        </span>
        <span>
          Persons in view: <span className="text-slate-200 font-mono">{persons.length}</span>
        </span>
      </div>

      <p className="text-[10px] uppercase tracking-wider text-slate-500 mb-1.5">Tracked IDs (YOLO / IoU)</p>
      <div className="space-y-1.5 max-h-32 overflow-y-auto custom-scrollbar">
        {persons.length === 0 && <p className="text-xs text-slate-600">No individuals boxed this frame.</p>}
        {persons.map((p) => (
          <div
            key={p.id}
            className="rounded-md border border-slate-800/80 bg-slate-900/50 px-2.5 py-1.5 flex items-center justify-between text-xs"
          >
            <span className="text-slate-300 font-mono">ID #{p.id}</span>
            <span className="text-[10px] text-slate-500 font-mono truncate max-w-[100px]" title={p.bbox.join(",")}>
              bbox
            </span>
          </div>
        ))}
      </div>
    </NeonPanel>
  );
}
