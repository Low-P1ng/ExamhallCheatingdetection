import { useState } from "react";
import { getApiBase } from "../config";
import { NeonPanel } from "./NeonPanel";

interface SessionReport {
  integrity_score?: number;
  risk_level?: string;
  malpractice_incidents?: { total?: number };
  ai_behavior_summary?: string;
}

export function SessionReportPanel() {
  const [report, setReport] = useState<SessionReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const loadReport = async () => {
    setLoading(true);
    setErr(null);
    try {
      const base = getApiBase();
      if (!base) {
        setErr("API base URL not configured.");
        return;
      }
      const res = await fetch(`${base}/api/session/report`);
      if (!res.ok) {
        setErr(`HTTP ${res.status}`);
        return;
      }
      const data = (await res.json()) as SessionReport;
      setReport(data);
    } catch {
      setErr("Could not reach the backend.");
    } finally {
      setLoading(false);
    }
  };

  const downloadReport = () => {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `exam-session-report-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <NeonPanel
      title="Session report"
      accent="sky"
      subtitle="JSON export for records"
      headerRight={
        <div className="flex gap-1.5">
          <button
            type="button"
            onClick={loadReport}
            disabled={loading}
            className="text-[10px] px-2 py-1 rounded-md border border-slate-600/80 text-slate-300 hover:bg-slate-800/80 disabled:opacity-50"
          >
            {loading ? "…" : "Fetch"}
          </button>
          <button
            type="button"
            onClick={downloadReport}
            disabled={!report}
            className="text-[10px] px-2 py-1 rounded-md border border-slate-600/80 text-slate-300 hover:bg-slate-800/80 disabled:opacity-40"
          >
            JSON
          </button>
        </div>
      }
    >
      {err && <p className="text-xs text-red-400 mb-2">{err}</p>}
      {!report && !err && <p className="text-xs text-slate-600">Fetch a summary when the session ends.</p>}
      {report && (
        <div className="text-xs text-slate-300 space-y-2">
          <p>
            Integrity: <span className="font-mono text-emerald-300">{Number(report.integrity_score ?? 0).toFixed(1)}%</span>
          </p>
          <p>
            Risk level: <span className="font-mono text-slate-100">{report.risk_level}</span>
          </p>
          <p>
            Incidents: <span className="font-mono">{report.malpractice_incidents?.total ?? 0}</span>
          </p>
          <p className="text-slate-400 leading-relaxed border-t border-slate-800/80 pt-2">{report.ai_behavior_summary}</p>
        </div>
      )}
    </NeonPanel>
  );
}
