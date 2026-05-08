import type { StreamStatusDetail } from "../types";

interface StatusPanelProps {
  status: StreamStatusDetail;
  paused: boolean;
}

/** Displays current AI metrics: head pose and object detections. */
export function StatusPanel({ status, paused }: StatusPanelProps) {
  const headPose = status.head_pose ?? "—";
  const pitch = status.pitch ?? 0;
  const yaw = status.yaw ?? 0;
  const person = status.person_detected ?? false;
  const phone = status.cell_phone_detected ?? false;
  const face = status.face_detected ?? false;

  return (
    <div className="rounded-xl bg-surface-900 border border-surface-800 p-4 shadow-lg">
      <h3 className="text-slate-300 font-semibold mb-3 flex items-center gap-2">
        Live status
        {paused && (
          <span className="text-amber-400 text-xs font-normal">(Monitoring paused)</span>
        )}
      </h3>
      <dl className="space-y-2 text-sm">
        <div className="flex justify-between">
          <dt className="text-slate-500">Head pose</dt>
          <dd className="text-slate-200 font-mono">{headPose}</dd>
        </div>
        <div className="flex justify-between">
          <dt className="text-slate-500">Pitch / Yaw</dt>
          <dd className="text-slate-200 font-mono">{pitch.toFixed(1)}° / {yaw.toFixed(1)}°</dd>
        </div>
        <div className="flex justify-between">
          <dt className="text-slate-500">Person</dt>
          <dd className={person ? "text-green-400" : "text-slate-500"}>{person ? "Yes" : "No"}</dd>
        </div>
        <div className="flex justify-between">
          <dt className="text-slate-500">Face detected</dt>
          <dd className={face ? "text-green-400" : "text-slate-500"}>{face ? "Yes" : "No"}</dd>
        </div>
        <div className="flex justify-between">
          <dt className="text-slate-500">Cell phone</dt>
          <dd className={phone ? "text-amber-400" : "text-slate-500"}>{phone ? "Detected" : "No"}</dd>
        </div>
      </dl>
    </div>
  );
}
