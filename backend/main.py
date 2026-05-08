"""
AI-Based Smart Exam Hall Monitoring System - Backend
FastAPI server with WebSocket stream: webcam + YOLOv8 + MediaPipe + ensemble alerts.
"""

import asyncio
import base64
import cv2
import os
import time
import uuid
from typing import Optional, Tuple

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from hand_ai import HandDetectionService, HandAlertManager, HandTrackingOverlay
from behavioral_risk_engine import BehavioralRiskScoreEngine
from attention_ai import AttentionTracker
from writing_context_engine import WritingContextEngine

load_dotenv()

# Config from env (with defaults)
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
WEBCAM_INDEX = int(os.getenv("WEBCAM_INDEX", "0"))
CORS_ORIGINS_STR = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://localhost:3001,http://127.0.0.1:3000,http://127.0.0.1:3001",
)
CORS_ORIGINS = [o.strip() for o in CORS_ORIGINS_STR.split(",") if o.strip()]

# Lazy imports for heavy ML libs (loaded on first use)
_yolo_model = None
_chitsheet_model = None
_mp_face_mesh = None
_mp_hands = None

# Path for custom chitsheet model (place your trained chitsheet.pt here)
_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
CHITSHEET_MODEL_PATH = os.path.join(_BACKEND_DIR, "chitsheet.pt")

# Proof snapshots (saved when a malpractice/red alert is triggered)
PROOF_DIR = os.getenv("PROOF_DIR", os.path.join(_BACKEND_DIR, "proofs"))
os.makedirs(PROOF_DIR, exist_ok=True)


def save_proof_snapshot(frame_bgr: np.ndarray, proof_tag: str, wall_ts: float) -> Optional[str]:
    """
    Save a JPEG proof snapshot to disk and return a relative URL path (e.g. /proofs/<file>.jpg).
    Returns None if encoding/saving fails.
    """
    try:
        ts_ms = int(wall_ts * 1000)
        safe_tag = "".join(ch for ch in proof_tag.lower() if ch.isalnum() or ch in ("-", "_"))[:32] or "alert"
        fname = f"{ts_ms}_{safe_tag}_{uuid.uuid4().hex[:8]}.jpg"
        out_path = os.path.join(PROOF_DIR, fname)
        ok, jpeg = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            return None
        with open(out_path, "wb") as f:
            f.write(jpeg.tobytes())
        return f"/proofs/{fname}"
    except Exception:
        return None


def _iou_xyxy(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    a_area = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    b_area = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = a_area + b_area - inter
    return float(inter / denom) if denom > 0 else 0.0


class PersonTracker:
    """
    Lightweight multi-person tracker based on IoU matching.
    Assigns stable IDs across frames without extra dependencies.
    """

    def __init__(self, iou_threshold: float = 0.35, max_age_frames: int = 30):
        self.iou_threshold = float(iou_threshold)
        self.max_age_frames = int(max_age_frames)
        self._next_id = 1
        # id -> (bbox_xyxy, age_frames_since_seen)
        self._tracks: dict[int, tuple[tuple[int, int, int, int], int]] = {}

    def update(self, detections_xyxy: list[tuple[int, int, int, int]]) -> list[dict]:
        # Age existing tracks
        for tid, (bbox, age) in list(self._tracks.items()):
            self._tracks[tid] = (bbox, age + 1)

        assigned: dict[int, tuple[int, int, int, int]] = {}
        used_det = set()

        # Greedy match: for each detection, find best track by IoU
        for det_idx, det in enumerate(detections_xyxy):
            best_tid = None
            best_iou = 0.0
            for tid, (tb, age) in self._tracks.items():
                if tid in assigned:
                    continue
                iou = _iou_xyxy(det, tb)
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid
            if best_tid is not None and best_iou >= self.iou_threshold:
                assigned[best_tid] = det
                used_det.add(det_idx)

        # Create new tracks for unmatched detections
        for det_idx, det in enumerate(detections_xyxy):
            if det_idx in used_det:
                continue
            tid = self._next_id
            self._next_id += 1
            assigned[tid] = det

        # Update tracks with assigned bboxes, reset age
        for tid, det in assigned.items():
            self._tracks[tid] = (det, 0)

        # Drop old tracks
        for tid, (bbox, age) in list(self._tracks.items()):
            if age > self.max_age_frames:
                del self._tracks[tid]

        # Return current visible persons (assigned in this frame)
        out = []
        for tid, (x1, y1, x2, y2) in assigned.items():
            out.append({"id": int(tid), "bbox": [int(x1), int(y1), int(x2), int(y2)]})
        out.sort(key=lambda p: p["id"])
        return out


def get_yolo():
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        _yolo_model = YOLO("yolov8n.pt")  # nano for speed
    return _yolo_model


def get_chitsheet_model():
    """Load optional custom YOLO model for chitsheet detection. Returns None if chitsheet.pt not found."""
    global _chitsheet_model
    if _chitsheet_model is None and os.path.isfile(CHITSHEET_MODEL_PATH):
        from ultralytics import YOLO
        _chitsheet_model = YOLO(CHITSHEET_MODEL_PATH)
    return _chitsheet_model


def get_face_mesh():
    global _mp_face_mesh
    if _mp_face_mesh is None:
        import mediapipe as mp
        _mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    return _mp_face_mesh


def get_hands():
    global _mp_hands
    if _mp_hands is None:
        import mediapipe as mp
        _mp_hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
    return _mp_hands


# ---------------------------------------------------------------------------
# Head Pose Estimation (from MediaPipe Face Mesh landmarks)
# Landmark indices: https://developers.google.com/mediapipe/solutions/vision/face_landmarker
# ---------------------------------------------------------------------------
NOSE_TIP = 4
CHIN = 152
LEFT_FACE = 234
RIGHT_FACE = 454
LEFT_EYE = 33
RIGHT_EYE = 263
FOREHEAD = 10
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]
LEFT_EYE_INNER = 133
LEFT_EYE_OUTER = 33
RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263



def compute_head_pose(landmarks, frame_width: int, frame_height: int) -> Tuple[float, float, float]:
    """
    Compute approximate Pitch (vertical), Yaw (horizontal), Roll from face landmarks.
    Returns (pitch_deg, yaw_deg, roll_deg). Down = positive pitch, Right = positive yaw.
    """
    def get_xy(idx):
        lm = landmarks[idx]
        return lm.x * frame_width, lm.y * frame_height

    nose = get_xy(NOSE_TIP)
    chin = get_xy(CHIN)
    left_f = get_xy(LEFT_FACE)
    right_f = get_xy(RIGHT_FACE)
    left_eye = get_xy(LEFT_EYE)
    right_eye = get_xy(RIGHT_EYE)
    forehead = get_xy(FOREHEAD)

    # Pitch: nose vs forehead/chin (vertical angle)
    mid_vertical = (forehead[1] + chin[1]) / 2
    pitch_rad = np.arctan2(nose[1] - mid_vertical, (chin[1] - forehead[1]) * 0.5)
    pitch_deg = np.degrees(pitch_rad)

    # Yaw: nose x relative to face center
    face_center_x = (left_f[0] + right_f[0]) / 2
    face_width = max(abs(right_f[0] - left_f[0]), 1)
    yaw_rad = np.arctan2(nose[0] - face_center_x, face_width * 0.5)
    yaw_deg = np.degrees(yaw_rad)

    # Roll: eye line angle
    eye_dx = right_eye[0] - left_eye[0]
    eye_dy = right_eye[1] - left_eye[1]
    roll_deg = np.degrees(np.arctan2(eye_dy, eye_dx))

    return float(pitch_deg), float(yaw_deg), float(roll_deg)


def head_pose_to_direction(pitch_deg: float, yaw_deg: float) -> str:
    """Map pitch/yaw to: Straight, Left, Right, Down, Down-Left, Down-Right (for peeking detection)."""
    PITCH_DOWN_THRESH = 15
    YAW_LEFT_THRESH = -12
    YAW_RIGHT_THRESH = 12

    looking_down = pitch_deg > PITCH_DOWN_THRESH
    looking_left = yaw_deg < YAW_LEFT_THRESH
    looking_right = yaw_deg > YAW_RIGHT_THRESH

    if looking_down and looking_left:
        return "Down-Left"
    if looking_down and looking_right:
        return "Down-Right"
    if looking_down:
        return "Down"
    if looking_left:
        return "Left"
    if looking_right:
        return "Right"
    return "Straight"


def _landmark_xy(lm, frame_width: int, frame_height: int) -> Tuple[float, float]:
    return lm.x * frame_width, lm.y * frame_height


def _iris_center(landmarks, iris_idxs: list[int], frame_width: int, frame_height: int) -> Tuple[float, float]:
    pts = [_landmark_xy(landmarks[idx], frame_width, frame_height) for idx in iris_idxs]
    x = sum(p[0] for p in pts) / max(len(pts), 1)
    y = sum(p[1] for p in pts) / max(len(pts), 1)
    return x, y


def compute_eye_gaze(landmarks, frame_width: int, frame_height: int) -> str:
    """Estimate gaze direction from iris center position inside both eyes."""
    l_center = _iris_center(landmarks, LEFT_IRIS, frame_width, frame_height)
    r_center = _iris_center(landmarks, RIGHT_IRIS, frame_width, frame_height)

    l_inner = _landmark_xy(landmarks[LEFT_EYE_INNER], frame_width, frame_height)
    l_outer = _landmark_xy(landmarks[LEFT_EYE_OUTER], frame_width, frame_height)
    r_inner = _landmark_xy(landmarks[RIGHT_EYE_INNER], frame_width, frame_height)
    r_outer = _landmark_xy(landmarks[RIGHT_EYE_OUTER], frame_width, frame_height)

    # Relative iris position. For mirrored camera feeds this still gives stable "away/center" behavior.
    l_span = abs(l_inner[0] - l_outer[0])
    r_span = abs(r_outer[0] - r_inner[0])
    if l_span < 2 or r_span < 2:
        return "Unknown"

    l_ratio = abs(l_center[0] - l_outer[0]) / max(l_span, 1e-6)
    r_ratio = abs(r_outer[0] - r_center[0]) / max(r_span, 1e-6)
    avg_ratio = float(np.clip((l_ratio + r_ratio) / 2.0, 0.0, 1.0))

    if avg_ratio < 0.38:
        return "Right"
    if avg_ratio > 0.62:
        return "Left"
    return "Center"


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="Smart Exam Hall Monitoring API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/proofs/{filename}")
def get_proof(filename: str):
    # Prevent invalid Windows filenames like "<file>.jpg)" from causing 500s.
    # Only allow our generated pattern characters.
    if not filename.endswith(".jpg"):
        raise HTTPException(status_code=404, detail="Not found")
    for ch in filename:
        if not (ch.isalnum() or ch in ("-", "_", ".")):
            raise HTTPException(status_code=404, detail="Not found")

    path = os.path.join(PROOF_DIR, filename)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(path, media_type="image/jpeg")


class PauseState(BaseModel):
    paused: bool


# Global pause state (supervisor override)
monitoring_paused = False
latest_status_detail: dict = {}
latest_alerts: list[dict] = []
risk_engine = BehavioralRiskScoreEngine()


@app.get("/")
def root():
    return {"service": "Smart Exam Hall Monitoring", "ws": "/ws/admin"}


@app.post("/api/pause")
def set_pause(state: PauseState):
    global monitoring_paused
    monitoring_paused = state.paused
    return {"paused": monitoring_paused}


@app.get("/api/pause")
def get_pause():
    return {"paused": monitoring_paused}


@app.get("/api/session/timeline")
def get_session_timeline():
    return {"timeline": list(risk_engine.event_timeline)[-200:]}


@app.get("/api/session/report")
def get_session_report():
    return risk_engine.build_session_report(current_payload=latest_status_detail, alerts=latest_alerts)


# ---------------------------------------------------------------------------
# WebSocket: single producer (camera + AI) -> N consumers
# ---------------------------------------------------------------------------
async def capture_and_emit(websocket: WebSocket):
    global monitoring_paused, latest_status_detail, latest_alerts
    cap = None
    yolo = get_yolo()
    chitsheet_model = get_chitsheet_model()
    face_mesh = get_face_mesh()
    hands = get_hands()
    hand_service = HandDetectionService()
    hand_alert_manager = HandAlertManager()
    hand_overlay = HandTrackingOverlay()
    attention_tracker = AttentionTracker()
    writing_engine = WritingContextEngine()
    person_tracker = PersonTracker()
    session_ref = uuid.uuid4().hex[:10]

    # COCO class indices: person (0), cell phone (67), book (73)
    PERSON_CLS = 0
    CELL_PHONE_CLS = 67
    BOOK_CLS = 73

    # Rule 1: time-based occlusion (face missing) -> Yellow
    last_face_seen = time.monotonic()
    FACE_MISSING_SEC = 3.0
    occlusion_alert_active = False

    # Peeking = looking LEFT or RIGHT (at neighbour) for 3 sec. Do NOT include Down — student looks down to write.
    PEEKING_DIRECTIONS = ("Left", "Right")
    head_direction_history: list[str] = []
    PEEKING_DURATION_SEC = 3.0
    DIRECTION_HISTORY_MAX = 120
    # Directions that count as "looking down" (writing or at desk)
    LOOKING_DOWN_DIRECTIONS = ("Down", "Down-Left", "Down-Right")
    EYE_AWAY_DIRECTIONS = ("Left", "Right")
    eye_gaze_history: list[str] = []
    EYE_GAZE_DURATION_SEC = 2.0
    EYE_GAZE_HISTORY_MAX = 120
    eye_away_streak = 0
    EYE_AWAY_STREAK_FRAMES = 30  # ~1s at 30 FPS

    # Alert id counter and cooldown to avoid flooding the dashboard
    alert_id = 0
    last_alert_msg: dict[str, float] = {}
    ALERT_COOLDOWN_SEC = 2.5
    phone_snapshot_url: Optional[str] = None
    prev_cell_phone_detected = False
    phone_risk_locked = False
    phone_alert_emitted = False
    # One notification per peeking episode (reset when gaze/head returns to non-suspicious).
    peek_look_away_notified = False
    peek_eye_gaze_notified = False
    attention_rule_notified: set[str] = set()

    try:
        cap = cv2.VideoCapture(WEBCAM_INDEX)
        if not cap.isOpened():
            await websocket.send_json({
                "error": f"Could not open webcam (index {WEBCAM_INDEX})",
                "frame": None,
                "status": "Error",
                "alerts": [{"id": 0, "type": "red", "message": "Webcam unavailable", "timestamp": time.time()}],
            })
            return

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            # Mirror for natural view
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # --- Module A: YOLOv8 (person, cell phone, book from COCO) ---
            results = yolo.predict(source=rgb, verbose=False, classes=[PERSON_CLS, CELL_PHONE_CLS, BOOK_CLS])
            person_detected = False
            cell_phone_detected = False
            book_detected = False
            person_detections_xyxy: list[tuple[int, int, int, int]] = []
            persons: list[dict] = []
            if results and len(results) > 0:
                boxes = results[0].boxes
                if boxes is not None:
                    for i in range(len(boxes)):
                        cls_id = int(boxes.cls[i].item())
                        conf = float(boxes.conf[i].item())
                        if conf < 0.4:
                            continue
                        xyxy = boxes.xyxy[i].cpu().numpy()
                        x1, y1, x2, y2 = map(int, xyxy)
                        if cls_id == PERSON_CLS:
                            person_detected = True
                            person_detections_xyxy.append((x1, y1, x2, y2))
                        elif cls_id == CELL_PHONE_CLS:
                            cell_phone_detected = True
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                            cv2.putText(frame, "cell phone", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                        elif cls_id == BOOK_CLS:
                            book_detected = True
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)  # orange
                            cv2.putText(frame, "book", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

            # Update multi-person identities and draw them
            if person_detections_xyxy:
                persons = person_tracker.update(person_detections_xyxy)
                for p in persons:
                    x1, y1, x2, y2 = map(int, p["bbox"])
                    pid = int(p["id"])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"person #{pid}",
                        (x1, max(15, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2,
                    )
            else:
                persons = []

            # --- Optional: custom chitsheet model (single class, index 0) ---
            chitsheet_detected = False
            if chitsheet_model is not None:
                cs_results = chitsheet_model.predict(source=rgb, verbose=False)
                if cs_results and len(cs_results) > 0 and cs_results[0].boxes is not None:
                    for i in range(len(cs_results[0].boxes)):
                        conf = float(cs_results[0].boxes.conf[i].item())
                        if conf < 0.4:
                            continue
                        xyxy = cs_results[0].boxes.xyxy[i].cpu().numpy()
                        x1, y1, x2, y2 = map(int, xyxy)
                        chitsheet_detected = True
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(frame, "chitsheet", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            # --- Module B: MediaPipe Face Mesh + Head Pose ---
            face_detected = False
            head_direction = "Unknown"
            eye_gaze = "Unknown"
            pitch_deg = yaw_deg = roll_deg = 0.0
            nose_xy = None
            mesh_results = face_mesh.process(rgb)
            if mesh_results.multi_face_landmarks:
                face_detected = True
                last_face_seen = time.monotonic()
                occlusion_alert_active = False
                lm = mesh_results.multi_face_landmarks[0]
                pitch_deg, yaw_deg, roll_deg = compute_head_pose(lm.landmark, w, h)
                head_direction = head_pose_to_direction(pitch_deg, yaw_deg)
                eye_gaze = compute_eye_gaze(lm.landmark, w, h)
                if eye_gaze == "Unknown":
                    # Fallback: derive side glance from yaw if iris landmarks are noisy.
                    if yaw_deg < -10:
                        eye_gaze = "Left"
                    elif yaw_deg > 10:
                        eye_gaze = "Right"
                    else:
                        eye_gaze = "Center"
                # Draw landmarks (optional, small circles on nose/chin for debug)
                for idx in [NOSE_TIP, CHIN]:
                    pt = lm.landmark[idx]
                    cx, cy = int(pt.x * w), int(pt.y * h)
                    cv2.circle(frame, (cx, cy), 4, (255, 255, 0), -1)
                nose_pt = lm.landmark[NOSE_TIP]
                nose_xy = (int(nose_pt.x * w), int(nose_pt.y * h))

            # --- Module C: Smart hand/finger activity monitoring ---
            hands_results = hands.process(rgb)
            now_ts = time.monotonic()
            hand_state = hand_service.process(
                frame_bgr=frame,
                hands_results=hands_results,
                face_landmarks=mesh_results.multi_face_landmarks[0] if mesh_results.multi_face_landmarks else None,
                person_detected=person_detected,
                eye_gaze=eye_gaze,
                head_pose=head_direction,
                now_ts=now_ts,
            )
            import mediapipe as mp
            hand_overlay.draw(frame, hands_results, mp.solutions.hands, hand_state)

            writing_ctx = writing_engine.update(
                now_ts=now_ts,
                face_detected=face_detected,
                head_pose=head_direction,
                eye_gaze=eye_gaze,
                pitch_deg=pitch_deg,
                hand_state=hand_state,
            )

            attention_state = attention_tracker.update(
                now_ts=now_ts,
                face_detected=face_detected,
                head_pose=head_direction,
                eye_gaze=eye_gaze,
                low_light_hint=bool(hand_state.get("low_light_hint", False)),
                writing_context=writing_ctx,
            )

            if nose_xy is not None:
                nx, ny = nose_xy
                dx = -40 if eye_gaze == "Left" else 40 if eye_gaze == "Right" else 0
                dy = 32 if head_direction in LOOKING_DOWN_DIRECTIONS else 0
                if dx != 0 or dy != 0:
                    end = (nx + dx, ny + dy)
                    cv2.arrowedLine(frame, (nx, ny), end, (0, 255, 255), 2, tipLength=0.28)
                    cv2.putText(frame, f"gaze:{eye_gaze}", (nx + 8, max(15, ny - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

            # --- Rule 1: Time-based occlusion (Yellow) ---
            if person_detected and not face_detected:
                if (time.monotonic() - last_face_seen) >= FACE_MISSING_SEC:
                    occlusion_alert_active = True

            # --- Track head direction for peeking (left / right / down / diagonal for 3 sec) ---
            if face_detected and head_direction in PEEKING_DIRECTIONS:
                head_direction_history.append(head_direction)
                if len(head_direction_history) > DIRECTION_HISTORY_MAX:
                    head_direction_history.pop(0)
            else:
                head_direction_history.clear()

            # Peeking = looking left/right for 3 sec (not down — down is normal writing)
            look_away_alert = False
            if len(head_direction_history) >= int(30 * PEEKING_DURATION_SEC):
                look_away_alert = True
            if not look_away_alert:
                peek_look_away_notified = False

            # Eye gaze away from center for sustained period.
            if face_detected and eye_gaze in EYE_AWAY_DIRECTIONS:
                eye_gaze_history.append(eye_gaze)
                if len(eye_gaze_history) > EYE_GAZE_HISTORY_MAX:
                    eye_gaze_history.pop(0)
                eye_away_streak += 1
            else:
                eye_gaze_history.clear()
                eye_away_streak = 0

            eye_gaze_alert = False
            if len(eye_gaze_history) >= int(30 * EYE_GAZE_DURATION_SEC) or eye_away_streak >= EYE_AWAY_STREAK_FRAMES:
                eye_gaze_alert = True
            if not eye_gaze_alert:
                peek_eye_gaze_notified = False

            # Behavior context for admin: normal writing vs potential cheating
            if (cell_phone_detected or chitsheet_detected) and head_direction in LOOKING_DOWN_DIRECTIONS:
                behavior_context = "potential_cheating"
                behavior_label = "Potential cheating (prohibited item + looking down)"
            elif head_direction in LOOKING_DOWN_DIRECTIONS:
                if writing_ctx.get("possible_downward_peeking"):
                    behavior_context = "peeking"
                    behavior_label = writing_ctx.get("down_behavior_state", "Suspicious downward peeking")
                elif writing_ctx.get("writing_activity_detected"):
                    behavior_context = "normal_writing"
                    behavior_label = writing_ctx.get("down_behavior_state", "Writing activity")
                else:
                    behavior_context = "normal_writing"
                    behavior_label = writing_ctx.get("down_behavior_state", "Looking down (monitoring)")
            elif look_away_alert:
                behavior_context = "peeking"
                behavior_label = "Possible peeking (looking left/right)"
            elif eye_gaze_alert:
                behavior_context = "peeking"
                behavior_label = "Possible cheating (eyes looking away)"
            elif hand_state["hand_state_level"] in ("Warning", "Confirmed Suspicious Activity"):
                behavior_context = "potential_cheating"
                behavior_label = hand_state["hand_activity_status"]
            else:
                behavior_context = "ok"
                behavior_label = "OK"

            # --- Ensemble: build alerts (id, type, message, timestamp) ---
            alerts = []
            wall_ts = time.time()
            if not monitoring_paused:
                if occlusion_alert_active:
                    key = "occlusion"
                    if now_ts - last_alert_msg.get(key, 0) >= ALERT_COOLDOWN_SEC:
                        last_alert_msg[key] = now_ts
                        alert_id += 1
                        alerts.append({
                            "id": alert_id,
                            "type": "yellow",
                            "message": "Person out of frame (face not detected > 3s)",
                            "timestamp": wall_ts,
                        })
                if look_away_alert and not peek_look_away_notified:
                    peek_look_away_notified = True
                    alert_id += 1
                    dir_label = head_direction_history[-1] if head_direction_history else "away"
                    alerts.append({
                        "id": alert_id,
                        "type": "yellow",
                        "message": f"Possible peeking: looking {dir_label} for 3s",
                        "timestamp": wall_ts,
                    })
                if eye_gaze_alert and not peek_eye_gaze_notified:
                    peek_eye_gaze_notified = True
                    alert_id += 1
                    alerts.append({
                        "id": alert_id,
                        "type": "yellow",
                        "message": "Eyes looking away from screen for 2s",
                        "timestamp": wall_ts,
                    })
                for rk in list(attention_rule_notified):
                    if not attention_state.get(rk, False):
                        attention_rule_notified.discard(rk)
                attention_alerts = [
                    ("repeated_left_peeking", "yellow", "Repeated Left Peeking", attention_state["left_count"]),
                    ("repeated_right_peeking", "yellow", "Repeated Right Peeking", attention_state["right_count"]),
                    ("suspicious_downward_viewing", "yellow", "Suspicious Downward Viewing", attention_state["down_count"]),
                    ("attention_lost", "red", "Attention Lost", attention_state["diversion_count"]),
                    ("offscreen_focus", "yellow", "Off-Screen Focus Detected", attention_state["diversion_count"]),
                    ("repeated_gaze_diversion", "yellow", "Repeated Gaze Diversion", attention_state["diversion_count"]),
                    ("visual_scanning", "red", "Suspicious Visual Scanning", attention_state["scan_count"]),
                ]
                for rule_key, sev, msg, rep_count in attention_alerts:
                    if not attention_state.get(rule_key, False):
                        continue
                    if rule_key in attention_rule_notified:
                        continue
                    attention_rule_notified.add(rule_key)
                    alert_id += 1
                    conf_val = min(0.99, 0.45 + (rep_count / 20.0))
                    att_key = f"attention_{rule_key}"
                    proof_url = save_proof_snapshot(frame, att_key, wall_ts) if sev == "red" else None
                    alerts.append({
                        "id": alert_id,
                        "type": sev,
                        "severity": sev,
                        "message": f"{msg} (dir {eye_gaze}, reps {rep_count})",
                        "timestamp": wall_ts,
                        "confidence": round(conf_val, 2),
                        "detection_duration_sec": 4.0,
                        "hand_side": "n/a",
                        "proof_url": proof_url,
                    })
                hand_alerts, alert_id = hand_alert_manager.build_alerts(
                    flags=hand_state,
                    confidence=float(hand_state.get("suspicious_confidence", 0.0)),
                    stage=str(hand_state.get("hand_state_level", "Monitoring")),
                    validation_passed=bool(hand_state.get("validation_passed", False)),
                    event_timeline_ready=bool(hand_state.get("event_timeline_ready", False)),
                    confidence_stable=bool(hand_state.get("confidence_stable", False)),
                    now_ts=now_ts,
                    wall_ts=wall_ts,
                    alert_id_start=alert_id,
                    session_ref=session_ref,
                    save_proof_cb=save_proof_snapshot,
                    frame=frame,
                )
                alerts.extend(hand_alerts)
                if cell_phone_detected and not phone_alert_emitted:
                    phone_alert_emitted = True
                    alert_id += 1
                    proof_url = phone_snapshot_url or save_proof_snapshot(frame, "phone_in_frame", wall_ts)
                    alerts.append({
                        "id": alert_id,
                        "type": "red",
                        "message": "Cell phone detected in frame",
                        "timestamp": wall_ts,
                        "proof_url": proof_url,
                    })
                elif chitsheet_detected and head_direction in LOOKING_DOWN_DIRECTIONS:
                    key = "cheating_chitsheet"
                    if now_ts - last_alert_msg.get(key, 0) >= ALERT_COOLDOWN_SEC:
                        last_alert_msg[key] = now_ts
                        alert_id += 1
                        proof_url = save_proof_snapshot(frame, "cheating_chitsheet", wall_ts)
                        alerts.append({
                            "id": alert_id,
                            "type": "red",
                            "message": "Potential cheating: chitsheet detected while looking down (not normal writing)",
                            "timestamp": wall_ts,
                            "proof_url": proof_url,
                        })
                elif chitsheet_detected:
                    key = "chitsheet_only"
                    if now_ts - last_alert_msg.get(key, 0) >= ALERT_COOLDOWN_SEC:
                        last_alert_msg[key] = now_ts
                        alert_id += 1
                        proof_url = save_proof_snapshot(frame, "chitsheet", wall_ts)
                        alerts.append({
                            "id": alert_id,
                            "type": "red",
                            "message": "Chitsheet / cheat sheet detected",
                            "timestamp": wall_ts,
                            "proof_url": proof_url,
                        })
                if book_detected:
                    key = "book"
                    if now_ts - last_alert_msg.get(key, 0) >= ALERT_COOLDOWN_SEC:
                        last_alert_msg[key] = now_ts
                        alert_id += 1
                        alerts.append({
                            "id": alert_id,
                            "type": "yellow",
                            "message": "Book in frame",
                            "timestamp": wall_ts,
                        })
                if len(persons) >= 2:
                    key = "multi_person"
                    if now_ts - last_alert_msg.get(key, 0) >= ALERT_COOLDOWN_SEC:
                        last_alert_msg[key] = now_ts
                        alert_id += 1
                        alerts.append({
                            "id": alert_id,
                            "type": "yellow",
                            "message": f"Multiple persons detected: {len(persons)}",
                            "timestamp": wall_ts,
                        })

            # --- Central AI behavioral risk score engine ---
            gaze_downward = head_direction in LOOKING_DOWN_DIRECTIONS
            risk_factors = {
                "eye_gaze_away": 1.0 if eye_gaze_alert else 0.0,
                "face_direction_away": 1.0 if look_away_alert else 0.0,
                "hand_suspicious": float(hand_state.get("suspicion_score", 0.0)) / 6.0,
                "multiple_person": 1.0 if len(persons) >= 2 else 0.0,
                "object_risk": 1.0 if (cell_phone_detected or chitsheet_detected) else 0.0,
                "attention_loss": max(1.0 if (not face_detected and person_detected) else 0.0, 1.0 if attention_state["attention_lost"] else 0.0),
                "pose_instability": min(1.0, abs(yaw_deg) / 35.0),
            }
            if gaze_downward and writing_ctx.get("suppress_down_suspicion"):
                risk_factors["pose_instability"] *= 0.42
            elif gaze_downward and float(writing_ctx.get("writing_confidence", 0) or 0) >= 0.5:
                risk_factors["pose_instability"] *= 0.68
            if gaze_downward and (cell_phone_detected or chitsheet_detected):
                risk_factors["object_risk"] = min(1.0, risk_factors["object_risk"] + 0.25)
            if gaze_downward and eye_gaze_alert:
                risk_factors["attention_loss"] = min(1.0, risk_factors["attention_loss"] + 0.20)
            if gaze_downward and writing_ctx.get("suppress_down_suspicion") and risk_factors["attention_loss"] < 1.0:
                risk_factors["attention_loss"] *= 0.55
            risk_snapshot = risk_engine.update(
                ts=wall_ts,
                factors=risk_factors,
                confidence=float(hand_state.get("suspicious_confidence", 0.5)),
            )

            # Capture phone proof when phone newly enters frame.
            if cell_phone_detected and not prev_cell_phone_detected:
                captured = save_proof_snapshot(frame, "phone_in_frame", wall_ts)
                if captured:
                    phone_snapshot_url = captured
                phone_risk_locked = True
            prev_cell_phone_detected = cell_phone_detected

            # Strict phone policy: once seen, force AI risk to 100 for current session.
            if phone_risk_locked:
                risk_snapshot["integrity_score"] = 0.0
                risk_snapshot["risk_score"] = 100.0
                risk_snapshot["suspicion_probability"] = 1.0
                risk_snapshot["risk_level"] = "Critical"
                risk_snapshot["confidence"] = 1.0
                risk_snapshot["risk_trend"] = max(0.0, float(risk_snapshot.get("risk_trend", 0.0)))
                risk_snapshot["explanations"] = [
                    "Risk forced to 100 due to cell phone detection in frame."
                ] + list(risk_snapshot.get("explanations", []))[:3]

            # Ensure every red alert has a proof snapshot.
            for a in alerts:
                if a.get("type") == "red" and not a.get("proof_url"):
                    a["proof_url"] = save_proof_snapshot(frame, "red_alert", wall_ts)

            # Risk-based operator alerts:
            # - High Risk -> yellow warning (no image capture)
            # - Critical -> red alert with proof capture
            if not monitoring_paused and (not phone_risk_locked) and risk_snapshot["risk_level"] == "High Risk":
                risk_key = "risk_high"
                risk_cooldown = 5.0
                if now_ts - last_alert_msg.get(risk_key, 0) >= risk_cooldown:
                    last_alert_msg[risk_key] = now_ts
                    alert_id += 1
                    alerts.append({
                        "id": alert_id,
                        "type": "yellow",
                        "severity": "yellow",
                        "message": f"AI risk is High Risk ({risk_snapshot['risk_score']}%)",
                        "timestamp": wall_ts,
                        "confidence": risk_snapshot["confidence"],
                        "session_ref": session_ref,
                    })

            if not monitoring_paused and (not phone_risk_locked) and risk_snapshot["risk_level"] == "Critical":
                risk_key = "risk_critical"
                risk_cooldown = 3.5
                if now_ts - last_alert_msg.get(risk_key, 0) >= risk_cooldown:
                    last_alert_msg[risk_key] = now_ts
                    alert_id += 1
                    risk_proof = save_proof_snapshot(frame, risk_key, wall_ts)
                    alerts.append({
                        "id": alert_id,
                        "type": "red",
                        "severity": "red",
                        "message": f"AI risk is Critical ({risk_snapshot['risk_score']}%)",
                        "timestamp": wall_ts,
                        "confidence": risk_snapshot["confidence"],
                        "session_ref": session_ref,
                        "proof_url": risk_proof,
                    })

            sync_signals = []
            if gaze_downward:
                if writing_ctx.get("writing_activity_detected") and writing_ctx.get("suppress_down_suspicion"):
                    sync_signals.append("writing_focus_legitimate")
                elif writing_ctx.get("possible_downward_peeking"):
                    sync_signals.append("suspicious_down_peek")
                else:
                    sync_signals.append("gaze_downward")
            if eye_gaze_alert:
                sync_signals.append("eye_gaze_away")
            if look_away_alert:
                sync_signals.append("head_pose_away")
            if hand_state.get("suspicious_finger_gesture", False):
                sync_signals.append("hand_signal")
            if hand_state.get("hand_toward_ear_repeated", False):
                sync_signals.append("hand_toward_ear")
            if hand_state.get("hand_covering_mouth", False):
                sync_signals.append("hand_covering_mouth")
            if attention_state.get("repeated_left_peeking", False):
                sync_signals.append("repeated_left_peeking")
            if attention_state.get("repeated_right_peeking", False):
                sync_signals.append("repeated_right_peeking")
            if attention_state.get("suspicious_downward_viewing", False):
                sync_signals.append("suspicious_downward_viewing")
            if attention_state.get("visual_scanning", False):
                sync_signals.append("visual_scanning")
            if cell_phone_detected:
                sync_signals.append("phone_detected")
            if chitsheet_detected:
                sync_signals.append("chitsheet_detected")
            if len(persons) >= 2:
                sync_signals.append("multi_person")

            sync_stage = "stable"
            if risk_snapshot["risk_level"] in ("Medium Risk",):
                sync_stage = "monitoring"
            elif risk_snapshot["risk_level"] in ("High Risk",):
                sync_stage = "warning"
            elif risk_snapshot["risk_level"] in ("Critical",):
                sync_stage = "critical"

            if sync_signals:
                human_labels = {
                    "gaze_downward": "downward gaze",
                    "writing_focus_legitimate": "legitimate writing focus",
                    "suspicious_down_peek": "suspicious downward peek",
                    "eye_gaze_away": "eye gaze away",
                    "head_pose_away": "head pose away",
                    "hand_signal": "hand signaling",
                    "hand_toward_ear": "hand near ear",
                    "hand_covering_mouth": "hand covering mouth",
                    "phone_detected": "phone detected",
                    "chitsheet_detected": "chitsheet detected",
                    "multi_person": "multiple persons",
                }
                top = [human_labels.get(s, s.replace("_", " ")) for s in sync_signals[:4]]
                sync_summary = f"{sync_stage.upper()}: " + " + ".join(top)
            else:
                sync_summary = "STABLE: no active suspicious combined signals"
            _, jpeg = cv2.imencode(".jpg", frame)
            frame_b64 = base64.b64encode(jpeg.tobytes()).decode("utf-8")

            status_str = f"{behavior_label} | Risk: {risk_snapshot['risk_level']} ({risk_snapshot['risk_score']}%) | Pose: {head_direction} | Gaze: {eye_gaze} | Hands: {'Visible' if hand_state['hands_visible'] else 'Not visible'} | FingerCount: {hand_state['finger_count']} | Phone: {'Yes' if cell_phone_detected else 'No'} | Chitsheet: {'Yes' if chitsheet_detected else 'No'} | Book: {'Yes' if book_detected else 'No'}"
            payload = {
                "frame": frame_b64,
                "status": status_str,
                "status_detail": {
                    "behavior_context": behavior_context,
                    "behavior_label": behavior_label,
                    "head_pose": head_direction,
                    "eye_gaze": eye_gaze,
                    "pitch": round(pitch_deg, 1),
                    "yaw": round(yaw_deg, 1),
                    "roll": round(roll_deg, 1),
                    "person_detected": person_detected,
                    "person_count": len(persons),
                    "persons": persons,
                    "cell_phone_detected": cell_phone_detected,
                    "book_detected": book_detected,
                    "chitsheet_detected": chitsheet_detected,
                    "face_detected": face_detected,
                    "hands_visible": hand_state["hands_visible"],
                    "left_hand_visible": hand_state["left_hand_visible"],
                    "right_hand_visible": hand_state["right_hand_visible"],
                    "hand_count": hand_state["hand_count"],
                    "finger_count": hand_state["finger_count"],
                    "suspicious_finger_gesture": hand_state["suspicious_finger_gesture"],
                    "repeated_hand_movement": hand_state["rapid_repetitive_movement"],
                    "rapid_repetitive_movement": hand_state["rapid_repetitive_movement"],
                    "hand_toward_ear_repeated": hand_state["hand_toward_ear_repeated"],
                    "hand_covering_mouth": hand_state["hand_covering_mouth"],
                    "suspicious_pointing": hand_state["suspicious_pointing"],
                    "multiple_hands": hand_state["multiple_hands"],
                    "possible_cheating_gesture": hand_state["possible_cheating_gesture"],
                    "hand_activity_status": hand_state["hand_activity_status"],
                    "hand_state_level": hand_state["hand_state_level"],
                    "motion_activity_score": hand_state["motion_activity_score"],
                    "hand_confidence": hand_state["suspicious_confidence"],
                    "instant_hand_confidence": hand_state["instant_confidence"],
                    "suspicion_score": hand_state["suspicion_score"],
                    "repeated_event_score": hand_state["repeated_event_score"],
                    "confidence_stable": hand_state["confidence_stable"],
                    "validation_passed": hand_state["validation_passed"],
                    "event_timeline_ready": hand_state["event_timeline_ready"],
                    "in_writing_zone": hand_state["in_writing_zone"],
                    "low_light_hint": hand_state["low_light_hint"],
                    "session_ref": session_ref,
                    "integrity_score": risk_snapshot["integrity_score"],
                    "risk_score": risk_snapshot["risk_score"],
                    "suspicion_probability": risk_snapshot["suspicion_probability"],
                    "risk_level": risk_snapshot["risk_level"],
                    "risk_confidence": risk_snapshot["confidence"],
                    "risk_trend": risk_snapshot["risk_trend"],
                    "risk_explanations": risk_snapshot["explanations"],
                    "risk_active_factors": risk_snapshot["active_factors"],
                    "suspicion_timeline": risk_snapshot["timeline"],
                    "phone_snapshot_url": phone_snapshot_url,
                    "attention_score": attention_state["attention_score"],
                    "focus_stability": attention_state["focus_stability"],
                    "attention_state": attention_state["attention_state"],
                    "attention_lost": attention_state["attention_lost"],
                    "offscreen_focus": attention_state["offscreen_focus"],
                    "suspicious_gaze": attention_state["suspicious_gaze"],
                    "repeated_left_peeking": attention_state["repeated_left_peeking"],
                    "repeated_right_peeking": attention_state["repeated_right_peeking"],
                    "suspicious_downward_viewing": attention_state["suspicious_downward_viewing"],
                    "repeated_gaze_diversion": attention_state["repeated_gaze_diversion"],
                    "visual_scanning": attention_state["visual_scanning"],
                    "writing_activity_detected": writing_ctx["writing_activity_detected"],
                    "writing_attention_stable": writing_ctx["attention_stable"],
                    "possible_downward_peeking": writing_ctx["possible_downward_peeking"],
                    "writing_confidence": writing_ctx["writing_confidence"],
                    "down_suspicion_level": writing_ctx["down_suspicion_level"],
                    "down_behavior_state": writing_ctx["down_behavior_state"],
                    "desk_zone": writing_ctx["desk_zone"],
                    "detection_sync": {
                        "stage": sync_stage,
                        "signals": sync_signals,
                        "signal_count": len(sync_signals),
                        "gaze_downward": gaze_downward,
                        "head_pose": head_direction,
                        "eye_gaze": eye_gaze,
                        "hand_state": hand_state["hand_state_level"],
                        "object_risk": bool(cell_phone_detected or chitsheet_detected or book_detected),
                        "person_count": len(persons),
                        "risk_level": risk_snapshot["risk_level"],
                        "summary": sync_summary,
                    },
                },
                "alerts": alerts,
                "paused": monitoring_paused,
            }
            latest_status_detail = payload["status_detail"]
            latest_alerts = (alerts + latest_alerts)[:400]
            try:
                await websocket.send_json(payload)
            except Exception:
                break
            await asyncio.sleep(0.03)  # ~30 FPS cap to reduce CPU and bandwidth

    except Exception as e:
        try:
            await websocket.send_json({"error": str(e), "frame": None, "status": "Error", "alerts": []})
        except Exception:
            pass
    finally:
        if cap is not None:
            cap.release()


@app.websocket("/ws/admin")
async def ws_admin(websocket: WebSocket):
    """Admin dashboard WebSocket: frame + status + alerts (id, type, message, timestamp)."""
    await websocket.accept()
    try:
        await capture_and_emit(websocket)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"error": str(e)})
        except Exception:
            pass


@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket):
    """Legacy alias; same as /ws/admin."""
    await ws_admin(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
