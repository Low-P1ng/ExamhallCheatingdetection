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
}

export interface Alert {
  id: number;
  type: "red" | "yellow";
  message: string;
  timestamp: number;
  proof_url?: string | null;
  /** Tracked student id when the alert is attributed to a person box (YOLO + tracker). */
  person_id?: number | null;
}
