import type { StreamStatusDetail } from "../types";
import { NeonPanel } from "./NeonPanel";

interface DetectionSyncPanelProps {
  statusDetail: StreamStatusDetail;
}

const SIGNAL_STYLES: Record<string, string> = {
  phone_detected: "border-red-500/50 bg-red-950/40 text-red-200",
  chitsheet_detected: "border-red-500/50 bg-red-950/40 text-red-200",
  writing_focus_legitimate: "border-emerald-500/45 bg-emerald-950/30 text-emerald-200",
  suspicious_down_peek: "border-amber-500/50 bg-amber-950/35 text-amber-200",
  gaze_downward: "border-slate-500/50 bg-slate-900/60 text-slate-200",
  visual_scanning: "border-violet-500/45 bg-violet-950/30 text-violet-200",
};

function pillClass(signal: string): string {
  if (SIGNAL_STYLES[signal]) return SIGNAL_STYLES[signal];
  if (signal.includes("phone") || signal.includes("chitsheet")) return SIGNAL_STYLES.phone_detected;
  if (signal.includes("writing") || signal.includes("legitimate")) return SIGNAL_STYLES.writing_focus_legitimate;
  if (signal.includes("peek") || signal.includes("suspicious_down")) return SIGNAL_STYLES.suspicious_down_peek;
  return "border-slate-700/70 bg-slate-900/50 text-slate-300";
}

export function DetectionSyncPanel({ statusDetail }: DetectionSyncPanelProps) {
  const sync = statusDetail.detection_sync;
  if (!sync) {
    return (
      <NeonPanel title="Detection sync" accent="sky">
        <p className="text-xs text-slate-600">Waiting for synchronized AI signals…</p>
      </NeonPanel>
    );
  }

  const stageClass =
    sync.stage === "critical"
      ? "text-red-300 border-red-500/45 bg-red-950/30"
      : sync.stage === "warning"
        ? "text-amber-200 border-amber-500/45 bg-amber-950/25"
        : sync.stage === "monitoring"
          ? "text-sky-200 border-sky-500/40 bg-sky-950/25"
          : "text-emerald-200 border-emerald-500/40 bg-emerald-950/20";

  const renderSummary = (text: string) => {
    const tokens = text.split(/(\s+\+\s+|\s+)/);
    return tokens.map((token, idx) => {
      const low = token.toLowerCase();
      let cls = "text-slate-300";
      if (low.includes("phone") || low.includes("chitsheet")) cls = "text-red-300";
      else if (low.includes("hand")) cls = "text-amber-300";
      else if (low.includes("gaze") || low.includes("head") || low.includes("downward")) cls = "text-sky-300";
      else if (low.includes("person")) cls = "text-violet-300";
      else if (low.includes("writing") || low.includes("legitimate")) cls = "text-emerald-300";
      return (
        <span key={`${token}-${idx}`} className={cls}>
          {token}
        </span>
      );
    });
  };

  return (
    <NeonPanel title="Detection sync" accent="violet" subtitle="Fused model signals">
      <div className={`rounded-lg border px-2.5 py-2 text-[11px] font-semibold mb-2 ${stageClass}`}>
        <span className="uppercase tracking-wide text-[10px] opacity-80">Stage</span> {sync.stage} · {sync.signal_count} signals ·{" "}
        <span className="font-mono">{sync.risk_level}</span>
      </div>
      <p className="text-xs leading-relaxed text-slate-300 mb-3">{renderSummary(sync.summary)}</p>
      <div className="grid grid-cols-2 gap-x-2 gap-y-1.5 text-[11px] text-slate-400 mb-3 font-mono">
        <span className={sync.gaze_downward ? "text-amber-300" : ""}>Gaze down: {sync.gaze_downward ? "yes" : "no"}</span>
        <span>
          Head: <span className="text-slate-200">{sync.head_pose}</span>
        </span>
        <span>
          Eye: <span className="text-slate-200">{sync.eye_gaze}</span>
        </span>
        <span>
          Hand: <span className="text-slate-200">{sync.hand_state}</span>
        </span>
        <span className={sync.object_risk ? "text-red-300" : ""}>Object risk: {sync.object_risk ? "yes" : "no"}</span>
        <span className={sync.person_count >= 2 ? "text-amber-300" : ""}>Persons: {sync.person_count}</span>
      </div>
      <p className="text-[10px] uppercase tracking-wider text-slate-500 mb-1.5">Active tags</p>
      <div className="flex flex-wrap gap-1.5">
        {sync.signals.length === 0 ? (
          <span className="text-[11px] text-slate-600 italic">No fused flags — baseline stable.</span>
        ) : (
          sync.signals.map((s) => (
            <span key={s} className={`text-[10px] rounded-md border px-2 py-0.5 ${pillClass(s)}`}>
              {s.replace(/_/g, " ")}
            </span>
          ))
        )}
      </div>
    </NeonPanel>
  );
}
