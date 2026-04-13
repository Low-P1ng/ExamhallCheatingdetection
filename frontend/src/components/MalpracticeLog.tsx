import type { Alert } from "../types";
import { getApiBase } from "../config";

interface MalpracticeLogProps {
  alerts: Alert[];
}

export function MalpracticeLog({ alerts }: MalpracticeLogProps) {
  return (
    <div className="flex flex-col h-full min-h-0">
      <h3 className="text-slate-400 text-sm font-semibold uppercase tracking-wider mb-2">
        Real-time alerts & malpractice log
      </h3>
      <div className="flex-1 overflow-y-auto space-y-2 pr-1">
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
