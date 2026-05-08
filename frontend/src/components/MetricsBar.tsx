import { useState } from "react";
import type { StreamStatusDetail } from "../types";
import { NeonPanel, MiniMeter } from "./NeonPanel";

interface MetricsBarProps {
  statusDetail: StreamStatusDetail;
  statusLine: string;
  paused: boolean;
  onClearAlerts?: () => void;
  alertCount?: number;
}

function Chip({
  label,
  value,
  ok,
  warn,
  danger,
}: {
  label: string;
  value: string;
  ok?: boolean;
  warn?: boolean;
  danger?: boolean;
}) {
  const cls =
    danger === true
      ? "border-red-500/40 bg-red-950/30 text-red-200"
      : warn === true
        ? "border-amber-500/40 bg-amber-950/20 text-amber-200"
        : ok === true
          ? "border-emerald-500/35 bg-emerald-950/20 text-emerald-200"
          : "border-slate-700/80 bg-slate-900/50 text-slate-400";
  return (
    <span className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[10px] ${cls}`}>
      <span className="text-slate-500">{label}</span>
      <span className="font-medium text-slate-200">{value}</span>
    </span>
  );
}

export function MetricsBar({ statusDetail, statusLine, paused, onClearAlerts, alertCount = 0 }: MetricsBarProps) {
  const [expanded, setExpanded] = useState(true);

  const behavior = statusDetail.behavior_context ?? "ok";
  const behaviorLabel = statusDetail.behavior_label ?? "—";
  const pose = statusDetail.head_pose ?? "—";
  const person = statusDetail.person_detected ?? false;
  const phone = statusDetail.cell_phone_detected ?? false;
  const book = statusDetail.book_detected ?? false;
  const chitsheet = statusDetail.chitsheet_detected ?? false;
  const face = statusDetail.face_detected ?? false;
  const gaze = statusDetail.eye_gaze ?? "Unknown";
  const handsVisible = statusDetail.hands_visible ?? false;
  const leftHandVisible = statusDetail.left_hand_visible ?? false;
  const rightHandVisible = statusDetail.right_hand_visible ?? false;
  const handCount = statusDetail.hand_count ?? 0;
  const fingerCount = statusDetail.finger_count ?? 0;
  const handStatus = statusDetail.hand_activity_status ?? "Normal hand activity";
  const handConfidence = statusDetail.hand_confidence ?? 0;
  const handStateLevel = statusDetail.hand_state_level ?? "Normal";
  const motionActivity = statusDetail.motion_activity_score ?? 0;
  const suspiciousFinger = statusDetail.suspicious_finger_gesture ?? false;
  const repeatedMovement = statusDetail.repeated_hand_movement ?? false;
  const towardEar = statusDetail.hand_toward_ear_repeated ?? false;
  const coveringMouth = statusDetail.hand_covering_mouth ?? false;
  const suspiciousPointing = statusDetail.suspicious_pointing ?? false;
  const multipleHands = statusDetail.multiple_hands ?? false;
  const lowLightHint = statusDetail.low_light_hint ?? false;
  const attentionScore = statusDetail.attention_score ?? 100;
  const focusStability = statusDetail.focus_stability ?? 100;
  const attentionState = statusDetail.attention_state ?? "Focused";
  const attentionLost = statusDetail.attention_lost ?? false;
  const offscreenFocus = statusDetail.offscreen_focus ?? false;
  const suspiciousGaze = statusDetail.suspicious_gaze ?? false;
  const repeatedLeftPeeking = statusDetail.repeated_left_peeking ?? false;
  const repeatedRightPeeking = statusDetail.repeated_right_peeking ?? false;
  const suspiciousDownwardViewing = statusDetail.suspicious_downward_viewing ?? false;
  const writingActivity = statusDetail.writing_activity_detected ?? false;
  const writingAttentionStable = statusDetail.writing_attention_stable ?? false;
  const possibleDownPeek = statusDetail.possible_downward_peeking ?? false;
  const writingConfidencePct = Math.round((statusDetail.writing_confidence ?? 0) * 100);
  const downSuspicionPct = Math.round((statusDetail.down_suspicion_level ?? 0) * 100);
  const downBehavior = statusDetail.down_behavior_state ?? "—";
  const deskZone = statusDetail.desk_zone ?? "unknown";
  const repeatedGazeDiversion = statusDetail.repeated_gaze_diversion ?? false;
  const visualScanning = statusDetail.visual_scanning ?? false;

  const behaviorAccent =
    behavior === "potential_cheating"
      ? ("red" as const)
      : behavior === "peeking"
        ? ("amber" as const)
        : behavior === "normal_writing"
          ? ("emerald" as const)
          : ("sky" as const);

  const behClass =
    behavior === "potential_cheating"
      ? "text-red-300 border-red-500/40 bg-red-950/35"
      : behavior === "peeking"
        ? "text-amber-300 border-amber-500/45 bg-amber-950/25"
        : behavior === "normal_writing"
          ? "text-emerald-300 border-emerald-500/40 bg-emerald-950/25"
          : "text-slate-300 border-slate-600/50 bg-slate-800/40";

  return (
    <NeonPanel
      accent={behaviorAccent}
      title="Live AI metrics"
      headerRight={
        <div className="flex items-center gap-2">
          {onClearAlerts && (
            <button
              type="button"
              onClick={onClearAlerts}
              disabled={alertCount === 0}
              className="text-[10px] rounded-md border border-slate-600/80 px-2 py-1 text-slate-400 hover:text-slate-200 hover:border-slate-500 disabled:opacity-40 disabled:pointer-events-none transition-colors"
            >
              Clear alerts ({alertCount})
            </button>
          )}
          <button
            type="button"
            onClick={() => setExpanded((e) => !e)}
            className="text-[10px] uppercase tracking-wider text-slate-500 hover:text-slate-300"
          >
            {expanded ? "Less" : "More"}
          </button>
        </div>
      }
      className="flex-shrink-0"
    >
      <div className={`rounded-lg border px-2.5 py-2 text-xs font-medium mb-2 ${behClass}`}>
        <span className="text-[10px] uppercase tracking-wider text-slate-500">Behavior · </span>
        {behaviorLabel}
      </div>

      <div className="grid grid-cols-2 gap-2 mb-3">
        <MiniMeter label="Writing confidence" value={writingConfidencePct} goodAbove={52} />
        <MiniMeter label="Down suspicion" value={downSuspicionPct} variant="risk" />
      </div>
      <p className="text-[10px] text-slate-500 uppercase tracking-wide mb-1">Down context</p>
      <p className="text-xs text-slate-200 mb-3 line-clamp-2" title={downBehavior}>
        {downBehavior}
      </p>

      <p className="text-slate-300 text-xs font-mono mb-3 break-all leading-relaxed border-l-2 border-emerald-500/30 pl-2" title={statusLine}>
        {statusLine || "—"}
      </p>

      <div className="flex flex-wrap gap-1.5 mb-3">
        <Chip label="Desk" value={deskZone} ok={deskZone === "writing"} warn={deskZone === "off_desk"} />
        <Chip label="Pose" value={pose} />
        <Chip label="Gaze" value={gaze} ok={gaze === "Center"} warn={gaze !== "Center" && gaze !== "Unknown"} />
        <Chip
          label="Attention"
          value={attentionState}
          ok={attentionState === "Focused" || attentionState === "Distracted"}
          warn={attentionState === "Warning"}
          danger={attentionState === "Critical" || attentionState === "Suspicious"}
        />
      </div>

      {expanded && (
        <>
          <p className="text-[10px] text-slate-500 uppercase tracking-[0.2em] mb-2 border-t border-slate-800/80 pt-3">Writing & gaze</p>
          <div className="flex flex-wrap gap-x-3 gap-y-2 text-[11px] mb-3">
            <span className={writingActivity ? "text-emerald-300" : "text-slate-500"}>Writing activity · {writingActivity ? "Yes" : "No"}</span>
            <span className={writingAttentionStable ? "text-cyan-300" : "text-slate-500"}>Stable (down) · {writingAttentionStable ? "Yes" : "No"}</span>
            <span className={possibleDownPeek ? "text-amber-300 font-medium" : "text-slate-500"}>Peek risk · {possibleDownPeek ? "Flagged" : "None"}</span>
            <span className={suspiciousDownwardViewing ? "text-amber-300" : "text-slate-500"}>Susp. downward · {suspiciousDownwardViewing ? "Yes" : "No"}</span>
            <span className={repeatedLeftPeeking ? "text-amber-300" : "text-slate-500"}>L peek · {repeatedLeftPeeking ? "Yes" : "No"}</span>
            <span className={repeatedRightPeeking ? "text-amber-300" : "text-slate-500"}>R peek · {repeatedRightPeeking ? "Yes" : "No"}</span>
            <span className={repeatedGazeDiversion ? "text-amber-300" : "text-slate-500"}>Gaze div. · {repeatedGazeDiversion ? "Yes" : "No"}</span>
            <span className={visualScanning ? "text-red-300" : "text-slate-500"}>Scan · {visualScanning ? "Yes" : "No"}</span>
            <span className={attentionLost ? "text-red-300" : "text-slate-500"}>Attn lost · {attentionLost ? "Yes" : "No"}</span>
            <span className={offscreenFocus ? "text-amber-300" : "text-slate-500"}>Off-screen · {offscreenFocus ? "Yes" : "No"}</span>
            <span className={suspiciousGaze ? "text-amber-300" : "text-slate-500"}>Susp. gaze · {suspiciousGaze ? "Yes" : "No"}</span>
          </div>

          <p className="text-[10px] text-slate-500 uppercase tracking-[0.2em] mb-2 border-t border-slate-800/80 pt-3">Scene & hands</p>
          <div className="flex flex-wrap gap-x-3 gap-y-2 text-[11px] mb-3">
            <span className={person ? "text-emerald-300" : "text-slate-500"}>Person · {person ? "Yes" : "No"}</span>
            <span className={face ? "text-emerald-300" : "text-slate-500"}>Face · {face ? "Yes" : "No"}</span>
            <span className={handsVisible ? "text-emerald-300" : "text-slate-500"}>Hands · {handsVisible ? "Visible" : "No"}</span>
            <span className={leftHandVisible ? "text-emerald-300" : "text-slate-500"}>Left · {leftHandVisible ? "Yes" : "No"}</span>
            <span className={rightHandVisible ? "text-emerald-300" : "text-slate-500"}>Right · {rightHandVisible ? "Yes" : "No"}</span>
            <span className={fingerCount > 0 ? "text-amber-300" : "text-slate-500"}>Fingers · {fingerCount}</span>
            <span className="text-slate-400">
              Hand AI · {handStatus}{" "}
              <span className={handConfidence >= 0.7 ? "text-red-300" : "text-slate-300"}>({Math.round(handConfidence * 100)}%)</span>
            </span>
            <span className={handStateLevel === "Confirmed Suspicious Activity" ? "text-red-300" : "text-slate-400"}>Stage · {handStateLevel}</span>
            <span className={motionActivity >= 60 ? "text-amber-300" : "text-slate-500"}>Motion · {motionActivity}%</span>
            <span className={suspiciousFinger ? "text-red-300" : "text-slate-500"}>Fingers sig · {suspiciousFinger ? "Yes" : "No"}</span>
            <span className={multipleHands ? "text-amber-300" : "text-slate-500"}>Multi-hand · {multipleHands ? handCount : "No"}</span>
            <span className={towardEar ? "text-red-300" : "text-slate-500"}>Ear · {towardEar ? "Yes" : "No"}</span>
            <span className={coveringMouth ? "text-amber-300" : "text-slate-500"}>Mouth · {coveringMouth ? "Yes" : "No"}</span>
            <span className={suspiciousPointing ? "text-red-300" : "text-slate-500"}>Point · {suspiciousPointing ? "Yes" : "No"}</span>
            <span className={repeatedMovement ? "text-amber-300" : "text-slate-500"}>Repeat move · {repeatedMovement ? "Yes" : "No"}</span>
          </div>

          <p className="text-[10px] text-slate-500 uppercase tracking-[0.2em] mb-2 border-t border-slate-800/80 pt-3">Scores & environment</p>
          <div className="flex flex-wrap gap-x-3 gap-y-2 text-[11px]">
            <span className={attentionScore >= 80 ? "text-emerald-300" : attentionScore >= 60 ? "text-amber-300" : "text-red-300"}>
              Attention · {attentionScore.toFixed(1)}%
            </span>
            <span className={focusStability >= 75 ? "text-emerald-300" : focusStability >= 50 ? "text-amber-300" : "text-red-300"}>
              Focus stab. · {focusStability}%
            </span>
            <span className={phone ? "text-amber-300" : "text-slate-500"}>Phone · {phone ? "Yes" : "No"}</span>
            <span className={book ? "text-orange-300" : "text-slate-500"}>Book · {book ? "Yes" : "No"}</span>
            <span className={chitsheet ? "text-red-300" : "text-slate-500"}>Chitsheet · {chitsheet ? "Yes" : "No"}</span>
            <span className={lowLightHint ? "text-amber-300" : "text-slate-500"}>Light · {lowLightHint ? "Low" : "OK"}</span>
            {paused && <span className="text-amber-400 font-medium">Monitoring paused</span>}
          </div>
        </>
      )}
    </NeonPanel>
  );
}
