/** Payload sent over WebSocket from backend (/ws/admin) */
export interface StreamPayload {
  frame: string | null;
  status: string;
  status_detail?: StreamStatusDetail;
  alerts: Alert[];
  paused?: boolean;
  error?: string;
  /** Session-level hall analytics (uptime, FPS, occupancy, cumulative alerts, per-student risk). */
  hall_status?: HallStatus;
}

export interface HallStudentSession {
  id: number;
  red_violations: number;
  yellow_warnings: number;
  risk_level: "ok" | "elevated" | "critical";
}

export interface HallStatus {
  room_name: string;
  session_uptime_sec: number;
  approx_fps: number;
  frames_processed: number;
  occupancy: number;
  room_capacity: number | null;
  over_capacity: boolean;
  monitoring_paused: boolean;
  session_totals: { red_alerts: number; yellow_alerts: number };
  students: HallStudentSession[];
}

/** Alias for panels that expect a flat "live status" object. */
export type StreamStatus = StreamStatusDetail;

export interface StreamStatusDetail {
  behavior_context?: "ok" | "normal_writing" | "peeking" | "potential_cheating";
  behavior_label?: string;
  head_pose?: string;
  eye_gaze?: "Left" | "Right" | "Center" | "Unknown" | string;
  pitch?: number;
  yaw?: number;
  roll?: number;
  person_detected?: boolean;
  person_count?: number;
  persons?: { id: number; bbox: [number, number, number, number] }[];
  tracked_student_ids?: number[];
  face_count?: number;
  cell_phone_detected?: boolean;
  book_detected?: boolean;
  chitsheet_detected?: boolean;
  face_detected?: boolean;
  hands_visible?: boolean;
  left_hand_visible?: boolean;
  right_hand_visible?: boolean;
  hand_count?: number;
  finger_count?: number;
  suspicious_finger_gesture?: boolean;
  repeated_hand_movement?: boolean;
  rapid_repetitive_movement?: boolean;
  hand_toward_ear_repeated?: boolean;
  hand_covering_mouth?: boolean;
  suspicious_pointing?: boolean;
  multiple_hands?: boolean;
  possible_cheating_gesture?: boolean;
  hand_activity_status?: string;
  hand_state_level?: "Normal" | "Monitoring" | "Warning" | "Suspicious" | "Critical" | string;
  motion_activity_score?: number;
  hand_confidence?: number;
  instant_hand_confidence?: number;
  suspicion_score?: number;
  repeated_event_score?: number;
  confidence_stable?: boolean;
  validation_passed?: boolean;
  event_timeline_ready?: boolean;
  in_writing_zone?: boolean;
  low_light_hint?: boolean;
  session_ref?: string;
  integrity_score?: number;
  risk_score?: number;
  suspicion_probability?: number;
  risk_level?: "Safe" | "Low Risk" | "Medium Risk" | "High Risk" | "Critical" | string;
  risk_confidence?: number;
  risk_trend?: number;
  risk_explanations?: string[];
  risk_active_factors?: Record<string, number>;
  phone_snapshot_url?: string | null;
  attention_score?: number;
  focus_stability?: number;
  attention_state?: "Focused" | "Distracted" | "Warning" | "Suspicious" | "Critical" | "Attention Lost" | string;
  attention_lost?: boolean;
  offscreen_focus?: boolean;
  suspicious_gaze?: boolean;
  repeated_left_peeking?: boolean;
  repeated_right_peeking?: boolean;
  suspicious_downward_viewing?: boolean;
  /** Correlated writing vs peeking (backend WritingContextEngine) */
  writing_activity_detected?: boolean;
  writing_attention_stable?: boolean;
  possible_downward_peeking?: boolean;
  writing_confidence?: number;
  down_suspicion_level?: number;
  down_behavior_state?: string;
  desk_zone?: "writing" | "keyboard" | "off_desk" | "unknown";
  repeated_gaze_diversion?: boolean;
  visual_scanning?: boolean;
  suspicion_timeline?: Array<{
    timestamp: number;
    risk_score: number;
    level: string;
    color: "green" | "yellow" | "red" | string;
    reason: string;
    confidence: number;
  }>;
  detection_sync?: {
    stage: "stable" | "monitoring" | "warning" | "critical" | string;
    signals: string[];
    signal_count: number;
    gaze_downward: boolean;
    head_pose: string;
    eye_gaze: string;
    hand_state: string;
    object_risk: boolean;
    person_count: number;
    risk_level: string;
    summary: string;
  };
}

export interface Alert {
  id: number;
  type: "red" | "yellow";
  message: string;
  timestamp: number;
  proof_url?: string | null;
  confidence?: number;
  severity?: "red" | "yellow" | string;
  session_ref?: string;
  detection_duration_sec?: number;
  hand_side?: string;
}
