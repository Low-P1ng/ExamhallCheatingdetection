import type { ReactNode } from "react";

type Accent = "emerald" | "amber" | "red" | "sky" | "violet";

const accentBar: Record<Accent, string> = {
  emerald: "from-emerald-400/90 via-emerald-500/40 to-transparent",
  amber: "from-amber-400/90 via-amber-500/40 to-transparent",
  red: "from-red-400/90 via-red-500/40 to-transparent",
  sky: "from-sky-400/80 via-sky-500/35 to-transparent",
  violet: "from-violet-400/80 via-violet-500/35 to-transparent",
};

interface NeonPanelProps {
  title?: string;
  subtitle?: string;
  accent?: Accent;
  children: ReactNode;
  className?: string;
  headerRight?: ReactNode;
}

/** Shared glass + neon accent header for dashboard cards */
export function NeonPanel({ title, subtitle, accent = "emerald", children, className = "", headerRight }: NeonPanelProps) {
  return (
    <div
      className={`rounded-xl border border-slate-800/90 bg-slate-950/50 backdrop-blur-md shadow-[0_4px_24px_rgba(0,0,0,0.35)] ${className}`}
    >
      <div className={`h-[2px] rounded-t-xl bg-gradient-to-r ${accentBar[accent]} opacity-90`} />
      {(title || headerRight) && (
        <div className="flex items-start justify-between gap-2 px-3 pt-2.5 pb-0">
          <div>
            {title && (
              <p className="text-[10px] uppercase tracking-[0.22em] text-slate-500 font-medium">{title}</p>
            )}
            {subtitle && <p className="text-[11px] text-slate-600 mt-0.5">{subtitle}</p>}
          </div>
          {headerRight}
        </div>
      )}
      <div className={`p-3 ${title || headerRight ? "pt-2" : "pt-3"}`}>{children}</div>
    </div>
  );
}

interface MiniMeterProps {
  label: string;
  value: number;
  max?: number;
  /** Higher value = better (default). Use "risk" when lower value is better. */
  variant?: "default" | "risk";
  goodAbove?: number;
}

/** Horizontal gradient fill meter 0–100 */
export function MiniMeter({ label, value, max = 100, variant = "default", goodAbove = 50 }: MiniMeterProps) {
  const pct = Math.round(Math.min(max, Math.max(0, value)));
  let fill = "from-emerald-500/90 to-cyan-500/70";
  if (variant === "risk") {
    fill =
      pct <= 22 ? "from-emerald-500/85 to-teal-600/60" : pct <= 48 ? "from-amber-500/85 to-amber-600/55" : "from-rose-500/90 to-red-600/65";
  } else {
    fill =
      pct >= goodAbove ? "from-emerald-500/90 to-cyan-500/70" : pct >= goodAbove * 0.5 ? "from-amber-500/80 to-amber-600/60" : "from-rose-500/80 to-red-600/60";
  }
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-[10px] text-slate-500">
        <span>{label}</span>
        <span className="font-mono text-slate-400">{pct}%</span>
      </div>
      <div className="h-1.5 rounded-full bg-slate-800/90 overflow-hidden border border-slate-700/50">
        <div
          className={`h-full rounded-full bg-gradient-to-r ${fill} transition-[width] duration-300 ease-out shadow-[0_0_10px_rgba(52,211,153,0.15)]`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}
