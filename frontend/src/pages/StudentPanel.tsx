import { useStream } from "../hooks/useStream";

/**
 * Student-facing panel: shows the same live feed the invigilator sees,
 * with a clear "You are being monitored" message. Open at /student
 * (e.g. on the same machine where the webcam is running the backend).
 */
export function StudentPanel() {
  const { frame, connected, error } = useStream();

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950 text-slate-100 flex flex-col items-center justify-center px-4 py-10">
      <div className="w-full max-w-3xl rounded-3xl border border-slate-800 bg-slate-950/80 overflow-hidden shadow-[0_0_45px_rgba(15,23,42,0.9)] ring-1 ring-slate-900/80">
        {/* Header strip */}
        <div className="px-6 pt-5 pb-4 border-b border-slate-800/80 bg-slate-950/90 flex items-center justify-between gap-4">
          <div>
            <p className="text-[11px] uppercase tracking-[0.2em] text-slate-500">
              Candidate view
            </p>
            <h1 className="text-lg md:text-xl font-semibold text-amber-100 mt-1">
              Exam in progress — You are being monitored
            </h1>
          </div>
          <div className="flex flex-col items-end gap-1 text-[11px]">
            <span className="rounded-full bg-slate-900/90 border border-slate-700/80 px-3 py-1 font-mono text-slate-300">
              {connected ? "STATUS: LIVE" : "STATUS: CONNECTING"}
            </span>
            <span className="text-slate-500">
              Camera 1 · Hall A
            </span>
          </div>
        </div>

        {/* Video area */}
        <div className="relative aspect-video bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950 flex items-center justify-center">
          {/* Soft overlay frame */}
          <div className="pointer-events-none absolute inset-5 rounded-2xl border border-slate-700/60" />

          {error && (
            <div className="absolute inset-0 flex items-center justify-center bg-black/90 text-red-400 p-4 text-center text-sm">
              {error}
            </div>
          )}
          {!frame && !error && (
            <div className="flex flex-col items-center gap-2 text-slate-500 text-sm">
              <span className="h-2 w-2 rounded-full bg-amber-400 animate-pulse" />
              <p>Waiting for camera feed…</p>
              <p className="text-[11px] text-slate-500">
                Please sit comfortably and keep your face visible to the camera.
              </p>
            </div>
          )}
          {frame && (
            <img
              src={`data:image/jpeg;base64,${frame}`}
              alt="Your view (being monitored)"
              className="w-full h-full object-contain rounded-2xl"
            />
          )}
        </div>

        {/* Info footer */}
        <div className="px-6 py-4 border-t border-slate-800/80 bg-slate-950/90 text-xs text-slate-400 flex flex-col md:flex-row md:items-center md:justify-between gap-2">
          <p>
            This is exactly what the invigilator sees. Keep your eyes on your paper or screen, and avoid using phones,
            books, or cheat sheets.
          </p>
          <p className="font-mono text-[11px] text-slate-500">
            Tip: Check your lighting and center your face in the frame.
          </p>
        </div>
      </div>
    </div>
  );
}
