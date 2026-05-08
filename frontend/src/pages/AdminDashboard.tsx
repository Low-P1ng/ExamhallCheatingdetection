import { useEffect } from "react";
import { CameraFeed } from "../components/CameraFeed";
import { LiveClock } from "../components/LiveClock";
import { MetricsBar } from "../components/MetricsBar";
import { HallSessionPanel } from "../components/HallSessionPanel";
import { MalpracticeLog } from "../components/MalpracticeLog";
import { PauseToggle } from "../components/PauseToggle";
import { AlertTimeline } from "../components/AlertTimeline";
import { AIRiskMeter } from "../components/AIRiskMeter";
import { SuspicionTimeline } from "../components/SuspicionTimeline";
import { ExplainableAIPanel } from "../components/ExplainableAIPanel";
import { CommandCenter } from "../components/CommandCenter";
import { SessionReportPanel } from "../components/SessionReportPanel";
import { DetectionSyncPanel } from "../components/DetectionSyncPanel";
import { NeonPanel } from "../components/NeonPanel";
import { useStream } from "../hooks/useStream";
import { usePause } from "../hooks/usePause";

export function AdminDashboard() {
  const { frame, status, statusDetail, alerts, paused, connected, error, reconnect, clearAlerts } = useStream();
  const { paused: pauseState, setPause, loading, fetchPause } = usePause();

  useEffect(() => {
    fetchPause();
  }, [fetchPause]);

  const displayPaused = pauseState ?? paused;
  const hasRedAlert = alerts.some((a) => a.type === "red");
  const riskLevel = statusDetail.risk_level ?? "Safe";

  return (
    <div className="min-h-screen bg-[radial-gradient(ellipse_120%_80%_at_50%_-20%,rgba(16,185,129,0.08),transparent_50%),radial-gradient(ellipse_80%_50%_at_100%_50%,rgba(56,189,248,0.05),transparent_45%),linear-gradient(to_bottom_right,#020617,#0f172a,#020617)] text-slate-100 flex flex-col">
      <header className="flex-shrink-0 border-b border-slate-800/60 bg-slate-950/70 backdrop-blur-xl supports-[backdrop-filter]:bg-slate-950/50">
        <div className="px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-4 max-w-[1600px] mx-auto">
          <div className="min-w-0">
            <p className="text-[10px] uppercase tracking-[0.2em] text-slate-500 mb-1">Smart Invigilation Suite</p>
            <h1 className="text-lg sm:text-xl font-semibold text-white tracking-tight flex items-center gap-2 flex-wrap">
              <span className="h-6 w-6 rounded-md bg-gradient-to-br from-emerald-400/30 to-cyan-500/20 border border-emerald-400/50 flex items-center justify-center text-[10px] text-emerald-200 font-bold shadow-[0_0_20px_rgba(52,211,153,0.35)]">
                AI
              </span>
              <span>Exam Hall Monitor</span>
              <span className="text-slate-500 font-normal text-sm hidden sm:inline">— Admin Console</span>
            </h1>
          </div>
          <div className="flex flex-wrap items-center gap-4 sm:gap-6">
            <LiveClock />
            <div
              className="flex items-center gap-2 rounded-full border border-slate-800/80 bg-slate-900/50 px-3 py-1"
              title="WebSocket to backend"
            >
              <span
                className={`h-2 w-2 rounded-full ${connected ? "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.9)]" : "bg-red-500"} ${connected ? "animate-pulse" : ""}`}
                aria-hidden
              />
              <span className="text-slate-400 text-sm">{connected ? "Live link" : "Offline"}</span>
            </div>
            <PauseToggle paused={displayPaused} onToggle={(v) => setPause(v)} loading={loading} />
            {!connected && (
              <button
                type="button"
                onClick={reconnect}
                className="text-sm rounded-lg border border-sky-500/40 bg-sky-950/40 px-3 py-1.5 text-sky-300 hover:bg-sky-900/50 hover:border-sky-400/60 transition-colors"
              >
                Reconnect
              </button>
            )}
          </div>
        </div>
      </header>

      {error && (
        <div className="mx-4 mt-3 max-w-[1600px] sm:mx-auto sm:px-6 rounded-lg border border-amber-500/40 bg-amber-950/30 px-4 py-2 text-amber-100 text-sm">
          {error}
        </div>
      )}

      <main className="flex-1 flex flex-col lg:flex-row min-h-0 p-4 sm:p-6 gap-4 sm:gap-6 max-w-[1600px] mx-auto w-full">
        <section className="flex-1 min-w-0 flex flex-col gap-4 min-h-0 order-1 lg:order-none">
          <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 shadow-[0_0_40px_rgba(0,0,0,0.4)] ring-1 ring-white/[0.06] p-2 sm:p-3 flex-1 flex flex-col min-h-0 min-h-[280px] lg:min-h-[400px]">
            <CameraFeed
              frame={frame}
              connected={connected}
              error={error}
              hasRedAlert={hasRedAlert}
              statusDetail={statusDetail}
              paused={displayPaused}
              riskLevel={riskLevel}
            />
          </div>

          <SuspicionTimeline statusDetail={statusDetail} />

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-[11px]">
            {[
              { label: "Camera 2 · Hall B", state: "Offline" },
              { label: "Camera 3 · Corridor", state: "Offline" },
              { label: "Camera 4 · Reserve", state: "Offline" },
            ].map(({ label, state }) => (
              <div
                key={label}
                className="relative rounded-xl border border-slate-800/80 bg-slate-950/60 px-3 py-3 flex flex-col justify-between min-h-[88px] shadow-inner shadow-black/40"
              >
                <div className="flex items-center justify-between gap-2 mb-1">
                  <span className="uppercase tracking-[0.15em] text-[9px] text-slate-500">{label}</span>
                  <span className="flex items-center gap-1 text-[10px] text-slate-500">
                    <span className="h-1.5 w-1.5 rounded-full bg-slate-600" />
                    {state}
                  </span>
                </div>
                <p className="text-slate-600 text-[10px]">Reserved slot for multi-hall deployments.</p>
                <span className="absolute inset-x-3 bottom-2 h-px bg-gradient-to-r from-transparent via-slate-700/50 to-transparent" />
              </div>
            ))}
          </div>
        </section>

        <aside className="w-full lg:w-[380px] xl:w-[400px] flex-shrink-0 flex flex-col gap-3 min-h-0 order-2 lg:max-h-[calc(100vh-5.5rem)] lg:overflow-y-auto custom-scrollbar">
          <MetricsBar statusDetail={statusDetail} statusLine={status} paused={displayPaused} onClearAlerts={clearAlerts} alertCount={alerts.length} />

          <DetectionSyncPanel statusDetail={statusDetail} />
          <AIRiskMeter statusDetail={statusDetail} />
          <ExplainableAIPanel statusDetail={statusDetail} />
          <CommandCenter statusDetail={statusDetail} alerts={alerts} />
          <SessionReportPanel />

          <NeonPanel title="Alert feed" accent="amber" className="flex-1 min-h-[200px] flex flex-col">
            <div className="flex-1 min-h-0 flex flex-col overflow-hidden -m-1">
              <MalpracticeLog alerts={alerts} hideTitle />
            </div>
          </NeonPanel>

          <AlertTimeline alerts={alerts} onClear={clearAlerts} />
        </aside>
      </main>
    </div>
  );
}
