interface PauseToggleProps {
  paused: boolean;
  onToggle: (paused: boolean) => void;
  loading?: boolean;
}

/** Pause Monitoring (Washroom Break) toggle. */
export function PauseToggle({ paused, onToggle, loading }: PauseToggleProps) {
  return (
    <div className="flex items-center gap-3">
      <span className="text-slate-400 text-sm">Pause Monitoring (Washroom Break)</span>
      <button
        type="button"
        onClick={() => onToggle(!paused)}
        disabled={loading}
        className={`
          relative inline-flex h-8 w-14 flex-shrink-0 cursor-pointer rounded-full border-2 border-transparent
          transition-colors duration-200 focus:outline-none focus:ring-2 focus:ring-slate-500 focus:ring-offset-2 focus:ring-offset-surface-950
          disabled:opacity-50
          ${paused ? "bg-amber-600" : "bg-green-600"}
        `}
        role="switch"
        aria-checked={!paused}
      >
        <span
          className={`
            pointer-events-none inline-block h-7 w-7 transform rounded-full bg-white shadow ring-0 transition duration-200
            ${paused ? "translate-x-1" : "translate-x-7"}
          `}
        />
      </button>
      <span className={`text-sm font-medium ${paused ? "text-amber-400" : "text-green-400"}`}>
        {paused ? "Paused" : "Active"}
      </span>
      {loading && <span className="text-slate-500 text-xs">Updating…</span>}
    </div>
  );
}
