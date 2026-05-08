import type { StreamStatusDetail } from "../types";
import { NeonPanel } from "./NeonPanel";

interface ExplainableAIPanelProps {
  statusDetail: StreamStatusDetail;
}

export function ExplainableAIPanel({ statusDetail }: ExplainableAIPanelProps) {
  const explanations = statusDetail.risk_explanations ?? [];
  const factors = statusDetail.risk_active_factors ?? {};

  return (
    <NeonPanel title="Explainable AI" accent="sky" subtitle="Top risk drivers">
      {explanations.length === 0 ? (
        <p className="text-slate-600 text-xs leading-relaxed">No escalated reasoning — baseline monitoring.</p>
      ) : (
        <ul className="space-y-2 mb-3">
          {explanations.slice(0, 5).map((e, idx) => (
            <li key={idx} className="text-slate-300 text-xs leading-relaxed border-l-2 border-sky-500/40 pl-2">
              {e}
            </li>
          ))}
        </ul>
      )}
      {Object.keys(factors).length > 0 && (
        <>
          <p className="text-[10px] uppercase tracking-wider text-slate-500 mb-2">Active factors</p>
          <div className="space-y-2">
            {Object.entries(factors)
              .slice(0, 8)
              .map(([k, v]) => {
                const pct = Math.round(Number(v) * 100);
                const bar =
                  pct >= 70 ? "from-red-500 to-rose-600" : pct >= 40 ? "from-amber-500 to-amber-600" : "from-slate-600 to-slate-700";
                return (
                  <div key={k}>
                    <div className="flex justify-between text-[10px] text-slate-400 mb-0.5">
                      <span className="truncate pr-2 capitalize">{k.replace(/_/g, " ")}</span>
                      <span className="font-mono text-slate-300">{pct}%</span>
                    </div>
                    <div className="h-1 rounded-full bg-slate-800 border border-slate-700/50 overflow-hidden">
                      <div className={`h-full rounded-full bg-gradient-to-r ${bar}`} style={{ width: `${pct}%` }} />
                    </div>
                  </div>
                );
              })}
          </div>
        </>
      )}
    </NeonPanel>
  );
}
