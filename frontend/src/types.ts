/** Payload sent over WebSocket from backend (/ws/admin) */
export interface StreamPayload {
  frame: string | null;
  status: string;
  status_detail?: StreamStatusDetail;
  alerts: Alert[];
  paused?: boolean;
  error?: string;
}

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
}
