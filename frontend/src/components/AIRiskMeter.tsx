import type { StreamStatusDetail } from "../types";
import { getApiBase } from "../config";
import { NeonPanel } from "./NeonPanel";

interface AIRiskMeterProps {
  statusDetail: StreamStatusDetail;
}

export function AIRiskMeter({ statusDetail }: AIRiskMeterProps) {
  const risk = Math.max(0, Math.min(100, statusDetail.risk_score ?? 0));
  const integrity = Math.max(0, Math.min(100, statusDetail.integrity_score ?? 100));
  const level = statusDetail.risk_level ?? "Safe";
  const conf = Math.round((statusDetail.risk_confidence ?? 0) * 100);
  const trend = statusDetail.risk_trend ?? 0;
  const trendLabel = trend > 0.35 ? "Rising" : trend < -0.35 ? "Falling" : "Stable";
  const phoneSnapshotUrl = statusDetail.phone_snapshot_url;

  const riskHue = risk >= 75 ? "red" : risk >= 45 ? "amber" : "emerald";
  const ring = `conic-gradient(${risk >= 75 ? "#ef4444" : risk >= 45 ? "#f59e0b" : "#34d399"} ${risk}%, rgba(30,41,59,0.75) ${risk}% 100%)`;

  return (
    <NeonPanel
      title="AI risk meter"
      accent={risk >= 75 ? "red" : risk >= 45 ? "amber" : "emerald"}
      subtitle="Session behavioral score"
    >
      <div className="flex items-stretch gap-4">
        <div className="relative h-[4.5rem] w-[4.5rem] shrink-0 rounded-full p-[3px] shadow-[0_0_24px_rgba(0,0,0,0.45)]" style={{ background: ring }}>
          <div className="flex h-full w-full flex-col items-center justify-center rounded-full bg-slate-950/95 border border-slate-800/80">
            <span className="text-[9px] uppercase tracking-wider text-slate-500">Risk</span>
            <span className="text-sm font-mono font-bold text-slate-100">{Math.round(risk)}%</span>
          </div>
        </div>
        <div className="flex-1 min-w-0 text-xs space-y-1.5 pt-0.5">
          <p
            className={`text-sm font-semibold tracking-tight ${
              riskHue === "red" ? "text-red-400" : riskHue === "amber" ? "text-amber-300" : "text-emerald-400"
            }`}
          >
            {level}
          </p>
          <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden border border-slate-700/60">
            <div
              className={`h-full rounded-full transition-all duration-500 ${
                integrity >= 70 ? "bg-gradient-to-r from-emerald-500 to-cyan-500" : integrity >= 45 ? "bg-amber-500" : "bg-red-500"
              }`}
              style={{ width: `${integrity}%` }}
            />
          </div>
          <p className="text-slate-400">
            Integrity <span className="text-slate-200 font-mono">{integrity.toFixed(1)}%</span>
          </p>
          <p className="text-slate-500">
            Model confidence <span className="text-slate-300 font-mono">{conf}%</span>
          </p>
          <p className={trendLabel === "Rising" ? "text-red-300" : trendLabel === "Falling" ? "text-emerald-300" : "text-slate-500"}>
            Trend: {trendLabel} ({trend > 0 ? "+" : ""}
            {trend.toFixed(1)})
          </p>
          {phoneSnapshotUrl && (
            <a
              href={`${getApiBase()}${phoneSnapshotUrl}`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-sky-400 hover:text-sky-300 text-[11px] font-medium underline-offset-2 hover:underline"
            >
              Phone capture →
            </a>
          )}
        </div>
      </div>
    </NeonPanel>
  );
}
