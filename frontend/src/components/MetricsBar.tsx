import type { StreamStatusDetail } from "../types";

interface MetricsBarProps {
  statusDetail: StreamStatusDetail;
  statusLine: string;
  paused: boolean;
}

export function MetricsBar({ statusDetail, statusLine, paused }: MetricsBarProps) {
  const behavior = statusDetail.behavior_context ?? "ok";
  const behaviorLabel = statusDetail.behavior_label ?? "—";
  const pose = statusDetail.head_pose ?? "—";
  const person = statusDetail.person_detected ?? false;
  const phone = statusDetail.cell_phone_detected ?? false;
  const book = statusDetail.book_detected ?? false;
  const chitsheet = statusDetail.chitsheet_detected ?? false;
  const face = statusDetail.face_detected ?? false;
  const nStudents = statusDetail.person_count ?? 0;
  const faceN = statusDetail.face_count ?? (face ? 1 : 0);
  const ids = statusDetail.tracked_student_ids?.length
    ? statusDetail.tracked_student_ids.join(", ")
    : "—";

  const behaviorColor =
    behavior === "potential_cheating"
      ? "text-red-400 border-red-500/50 bg-red-950/30"
      : behavior === "peeking"
        ? "text-amber-400 border-amber-500/50 bg-amber-950/20"
        : behavior === "normal_writing"
          ? "text-emerald-400 border-emerald-500/40 bg-emerald-950/20"
          : "text-slate-300 border-slate-600/50 bg-slate-800/30";

  return (
    <div className="rounded-lg border border-slate-700 bg-slate-900/80 px-4 py-3">
      <p className="text-slate-400 text-xs uppercase tracking-wider mb-1">Live AI metric</p>
      <div className={`rounded-lg border px-2.5 py-1.5 mb-2 text-xs font-medium ${behaviorColor}`}>
        <span className="text-[10px] uppercase tracking-wider opacity-90">Behavior: </span>
        {behaviorLabel}
      </div>
      <p className="text-slate-200 text-sm font-mono mb-2 truncate" title={statusLine}>
        {statusLine || "—"}
      </p>
      <div className="flex flex-wrap gap-4 text-xs">
        <span className="text-slate-500">
          Students: <span className="text-cyan-300 font-mono">{nStudents}</span>
          <span className="text-slate-600 mx-1">·</span>
          IDs: <span className="text-slate-300 font-mono text-[10px]">{ids}</span>
        </span>
        <span className="text-slate-500">
          Faces (pose): <span className="text-slate-300 font-mono">{faceN}</span>
        </span>
        <span className="text-slate-500">Head pose: <span className="text-slate-300 font-medium">{pose}</span></span>
        <span className={person ? "text-emerald-400" : "text-slate-500"}>Person: {person ? "Yes" : "No"}</span>
        <span className={face ? "text-emerald-400" : "text-slate-500"}>Face: {face ? "Yes" : "No"}</span>
        <span className={phone ? "text-amber-400" : "text-slate-500"}>Phone: {phone ? "Detected" : "No"}</span>
        <span className={book ? "text-orange-400" : "text-slate-500"}>Book: {book ? "Yes" : "No"}</span>
        <span className={chitsheet ? "text-red-400" : "text-slate-500"}>Chitsheet: {chitsheet ? "Detected" : "No"}</span>
        {paused && <span className="text-amber-400">Monitoring paused</span>}
      </div>
    </div>
  );
}
