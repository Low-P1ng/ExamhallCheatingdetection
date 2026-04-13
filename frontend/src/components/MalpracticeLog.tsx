import type { Alert } from "../types";
import { getApiBase } from "../config";

interface MalpracticeLogProps {
  alerts: Alert[];
}

export function MalpracticeLog({ alerts }: MalpracticeLogProps) {
  return (
    <div className="flex flex-col flex-1 min-h-0 h-full">
      <h3 className="flex-shrink-0 text-slate-400 text-sm font-semibold uppercase tracking-wider mb-2">
        Real-time alerts & malpractice log
      </h3>
      <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain space-y-2 pr-1 [scrollbar-gutter:stable]">
        {alerts.length === 0 && (
          <p className="text-slate-600 text-sm py-4">No alerts</p>
        )}
        {alerts.map((a) =>
          a.type === "red" ? (
            <div
              key={a.id}
              className="rounded-lg border-2 border-red-500/80 bg-red-950/40 p-3 shadow-lg"
            >
              <p className="text-red-400 font-bold text-sm uppercase tracking-wide">
                Malpractice detected
                {a.person_id != null && (
                  <span className="ml-2 text-sky-300 font-mono normal-case">
                    Student #{a.person_id}
                  </span>
                )}
              </p>
              <p className="text-slate-200 text-sm mt-1">{a.message}</p>
              {a.proof_url && (
                <a
                  className="text-xs text-sky-300 hover:text-sky-200 underline mt-2 inline-block"
                  href={`${getApiBase()}${a.proof_url}`}
                  target="_blank"
                  rel="noreferrer"
                >
                  View proof snapshot
                </a>
              )}
              <time className="text-xs text-slate-500 mt-1 block">
                {new Date(a.timestamp * 1000).toLocaleTimeString()}
              </time>
            </div>
          ) : (
            <div
              key={a.id}
              className="rounded-lg border border-amber-500/50 bg-amber-950/20 p-2.5"
            >
              {a.person_id != null && (
                <p className="text-[10px] font-mono text-sky-400/90 mb-0.5">Student #{a.person_id}</p>
              )}
              <p className="text-amber-300 text-sm">{a.message}</p>
              <time className="text-xs text-slate-500 mt-0.5 block">
                {new Date(a.timestamp * 1000).toLocaleTimeString()}
              </time>
            </div>
          )
        )}
      </div>
    </div>
  );
}
