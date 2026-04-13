import type { HallStatus } from "../types";

function formatUptime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return `${h}h ${m}m ${r}s`;
  if (m > 0) return `${m}m ${r}s`;
  return `${r}s`;
}

function riskBadgeClass(risk: string): string {
  if (risk === "critical") return "bg-red-500/25 text-red-200 border-red-500/50";
  if (risk === "elevated") return "bg-amber-500/20 text-amber-200 border-amber-500/45";
  return "bg-slate-700/50 text-slate-300 border-slate-600/60";
}

type Props = { hall: HallStatus | null };

export function HallSessionPanel({ hall }: Props) {
  if (!hall) {
    return (
      <div className="rounded-xl border border-slate-800/80 bg-slate-950/50 px-3 py-2.5 text-[11px] text-slate-500">
        Session analytics will appear when the stream connects.
      </div>
    );
  }

  const cap = hall.room_capacity;
  const occ = hall.occupancy;
  const capLabel =
    cap != null && cap > 0 ? `${occ} / ${cap} seats` : `${occ} in frame`;

  return (
    <div className="rounded-xl border border-slate-800/80 bg-slate-950/60 overflow-hidden">
      <div className="px-3 py-2 border-b border-slate-800/70 flex items-center justify-between gap-2">
        <span className="text-[10px] uppercase tracking-[0.16em] text-slate-500">Hall session</span>
        <span className="text-xs font-medium text-slate-200 truncate" title={hall.room_name}>
          {hall.room_name}
        </span>
      </div>
      <div className="p-3 grid grid-cols-2 gap-x-3 gap-y-2 text-[11px]">
        <div>
          <p className="text-slate-500 text-[9px] uppercase tracking-wide">Uptime</p>
          <p className="text-slate-100 font-mono tabular-nums">{formatUptime(hall.session_uptime_sec)}</p>
        </div>
        <div>
          <p className="text-slate-500 text-[9px] uppercase tracking-wide">Pipeline</p>
          <p className="text-slate-100 font-mono tabular-nums">
            ~{hall.approx_fps} fps
            <span className="text-slate-500 ml-1">({hall.frames_processed.toLocaleString()} frames)</span>
          </p>
        </div>
        <div className="col-span-2">
          <p className="text-slate-500 text-[9px] uppercase tracking-wide">Occupancy</p>
          <p
            className={`font-medium ${hall.over_capacity ? "text-rose-300" : "text-emerald-200/90"}`}
          >
            {capLabel}
            {hall.over_capacity ? " — over capacity" : ""}
          </p>
        </div>
        <div>
          <p className="text-slate-500 text-[9px] uppercase tracking-wide">Red (session)</p>
          <p className="text-rose-300 font-mono tabular-nums">{hall.session_totals.red_alerts}</p>
        </div>
        <div>
          <p className="text-slate-500 text-[9px] uppercase tracking-wide">Yellow (session)</p>
          <p className="text-amber-200/90 font-mono tabular-nums">{hall.session_totals.yellow_alerts}</p>
        </div>
      </div>
      {hall.students.length > 0 && (
        <div className="border-t border-slate-800/70 px-3 py-2 max-h-[140px] overflow-y-auto">
          <p className="text-[9px] uppercase tracking-wide text-slate-500 mb-1.5">Students (risk · counts)</p>
          <ul className="space-y-1">
            {hall.students.map((s) => (
              <li
                key={s.id}
                className="flex items-center justify-between gap-2 text-[10px] text-slate-300"
              >
                <span className="font-mono text-slate-400">#{s.id}</span>
                <span
                  className={`text-[9px] px-1.5 py-0.5 rounded border ${riskBadgeClass(s.risk_level)}`}
                >
                  {s.risk_level}
                </span>
                <span className="text-slate-500 tabular-nums">
                  R{s.red_violations} · Y{s.yellow_warnings}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
