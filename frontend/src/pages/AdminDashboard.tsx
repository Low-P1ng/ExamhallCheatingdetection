import { useEffect } from "react";
import { CameraFeed } from "../components/CameraFeed";
import { LiveClock } from "../components/LiveClock";
import { MetricsBar } from "../components/MetricsBar";
import { HallSessionPanel } from "../components/HallSessionPanel";
import { MalpracticeLog } from "../components/MalpracticeLog";
import { PauseToggle } from "../components/PauseToggle";
import { AlertTimeline } from "../components/AlertTimeline";
import { useStream } from "../hooks/useStream";
import { usePause } from "../hooks/usePause";

export function AdminDashboard() {
  const { frame, status, statusDetail, hallStatus, alerts, paused, connected, error, reconnect } =
    useStream();
  const { paused: pauseState, setPause, loading, fetchPause } = usePause();

  useEffect(() => {
    fetchPause();
  }, [fetchPause]);

  const displayPaused = pauseState ?? paused;
  const hasRedAlert = alerts.some((a) => a.type === "red");

  return (
    <div className="h-screen min-h-0 overflow-hidden bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950 text-slate-100 flex flex-col">
      {/* Header: title + live clock + connection status */}
      <header className="flex-shrink-0 border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-xl">
        <div className="px-6 py-3 flex flex-wrap items-center justify-between gap-4 max-w-7xl mx-auto">
          <div>
            <p className="text-[10px] uppercase tracking-[0.2em] text-slate-500 mb-1">
              Smart Invigilation Suite
            </p>
            <h1 className="text-xl font-semibold text-white tracking-tight flex items-center gap-2">
              <span className="h-5 w-5 rounded-sm bg-emerald-500/20 border border-emerald-400/60 flex items-center justify-center text-[10px] text-emerald-300">
                AI
              </span>
              Exam Hall Monitor — Admin Console
            </h1>
          </div>
          <div className="flex items-center gap-6">
            <LiveClock />
            <div className="flex items-center gap-2">
              <span
                className={`h-2.5 w-2.5 rounded-full ${connected ? "bg-emerald-400" : "bg-red-500"} ${connected ? "animate-pulse" : ""}`}
                aria-hidden
              />
              <span className="text-slate-400 text-sm">
                {connected ? "Connected" : "Disconnected"}
              </span>
            </div>
            <PauseToggle
              paused={displayPaused}
              onToggle={(v) => setPause(v)}
              loading={loading}
            />
            {!connected && (
              <button
                type="button"
                onClick={reconnect}
                className="text-sm text-sky-400 hover:text-sky-300"
              >
                Reconnect
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Main: 70% camera grid (left) | 30% sidebar (right) */}
      <main className="flex-1 flex min-h-0 overflow-hidden p-4 md:p-6 gap-4 md:gap-6 max-w-7xl mx-auto w-full">
        {/* Left: Camera grid — 70% */}
        <section className="flex-[7] min-w-0 flex flex-col space-y-4">
          <div className="rounded-2xl bg-slate-900/80 border border-slate-800/80 shadow-2xl shadow-slate-900/60 p-3 flex-1 flex flex-col min-h-0">
            <CameraFeed
              frame={frame}
              connected={connected}
              error={error}
              hasRedAlert={hasRedAlert}
            />
          </div>

          {/* Mini camera grid (future cameras / offline views) */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-[11px]">
            {["Camera 2: Hall B", "Camera 3: Corridor", "Camera 4: Reserve"].map((label) => (
              <div
                key={label}
                className="relative rounded-xl border border-slate-800/80 bg-slate-950/70 px-3 py-2.5 flex flex-col justify-between min-h-[90px] shadow-inner shadow-slate-950/80"
              >
                <div className="flex items-center justify-between mb-2">
                  <span className="uppercase tracking-[0.18em] text-[9px] text-slate-500">
                    {label}
                  </span>
                  <span className="flex items-center gap-1 text-[10px] text-slate-500">
                    <span className="h-1.5 w-1.5 rounded-full bg-slate-600" />
                    Offline
                  </span>
                </div>
                <p className="text-slate-600 text-[10px]">
                  Slot reserved for additional exam halls.
                </p>
                <span className="absolute inset-x-3 bottom-2 h-px bg-gradient-to-r from-transparent via-slate-700/60 to-transparent opacity-70" />
              </div>
            ))}
          </div>
        </section>

        {/* Right: Alerts & metrics — 30% (log scrolls inside panel, not the page) */}
        <aside className="w-[30%] min-w-[280px] max-w-[400px] flex flex-col min-h-0">
          <div className="rounded-2xl bg-slate-900/85 border border-slate-800/80 shadow-xl shadow-slate-950/70 p-4 flex flex-col flex-1 min-h-0 overflow-hidden max-h-full">
            <div className="flex-shrink-0 space-y-3">
              <MetricsBar
                statusDetail={statusDetail}
                statusLine={status}
                paused={displayPaused}
              />
              <HallSessionPanel hall={hallStatus} />
            </div>
            <div className="mt-4 flex-1 min-h-0 overflow-hidden flex flex-col">
              <MalpracticeLog alerts={alerts} />
            </div>
            <div className="flex-shrink-0 mt-3 min-h-0">
              <AlertTimeline alerts={alerts} />
            </div>
          </div>
        </aside>
      </main>
    </div>
  );
}
