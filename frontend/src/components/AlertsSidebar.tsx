import type { Alert } from "../types";

interface AlertsSidebarProps {
  alerts: Alert[];
}

/** Scrolling list of real-time alerts, color-coded Red (critical) / Yellow (warning). */
export function AlertsSidebar({ alerts }: AlertsSidebarProps) {
  return (
    <div className="rounded-xl bg-surface-900 border border-surface-800 overflow-hidden shadow-lg flex flex-col h-full min-h-[200px]">
      <div className="p-3 border-b border-surface-800">
        <h3 className="text-slate-300 font-semibold">Alerts</h3>
        <p className="text-slate-500 text-xs mt-0.5">{alerts.length} recent</p>
      </div>
      <ul className="flex-1 overflow-y-auto p-2 space-y-2">
        {alerts.length === 0 && (
          <li className="text-slate-500 text-sm py-4 text-center">No alerts</li>
        )}
        {alerts.map((a) => (
          <li
            key={a.id}
            className={`rounded-lg border px-3 py-2 text-sm ${
              a.type === "red"
                ? "border-alert-red/50 bg-red-950/30 text-red-200"
                : "border-alert-yellow/50 bg-amber-950/30 text-amber-200"
            }`}
          >
            <span className="font-medium capitalize">{a.type}</span>
            <p className="mt-1 text-slate-300">{a.message}</p>
            <time className="text-xs text-slate-500 mt-1 block">
              {new Date(a.timestamp * 1000).toLocaleTimeString()}
            </time>
          </li>
        ))}
      </ul>
    </div>
  );
}
