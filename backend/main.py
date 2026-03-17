"""
AI-Based Smart Exam Hall Monitoring System - Backend
FastAPI server with WebSocket stream: webcam + YOLOv8 + MediaPipe + ensemble alerts.
"""

import asyncio
import base64
import cv2
import json
import os
import time
from typing import Optional, Tuple

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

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

# Path for custom chitsheet model (place your trained chitsheet.pt here)
_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
CHITSHEET_MODEL_PATH = os.path.join(_BACKEND_DIR, "chitsheet.pt")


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


class PauseState(BaseModel):
    paused: bool


# Global pause state (supervisor override)
monitoring_paused = False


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


# ---------------------------------------------------------------------------
# WebSocket: single producer (camera + AI) -> N consumers
# ---------------------------------------------------------------------------
async def capture_and_emit(websocket: WebSocket):
    global monitoring_paused
    cap = None
    yolo = get_yolo()
    chitsheet_model = get_chitsheet_model()
    face_mesh = get_face_mesh()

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

    # Alert id counter and cooldown to avoid flooding the dashboard
    alert_id = 0
    last_alert_msg: dict[str, float] = {}
    ALERT_COOLDOWN_SEC = 2.5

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
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(frame, "person", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                        elif cls_id == CELL_PHONE_CLS:
                            cell_phone_detected = True
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                            cv2.putText(frame, "cell phone", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                        elif cls_id == BOOK_CLS:
                            book_detected = True
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)  # orange
                            cv2.putText(frame, "book", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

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
            pitch_deg = yaw_deg = roll_deg = 0.0
            mesh_results = face_mesh.process(rgb)
            if mesh_results.multi_face_landmarks:
                face_detected = True
                last_face_seen = time.monotonic()
                occlusion_alert_active = False
                lm = mesh_results.multi_face_landmarks[0]
                pitch_deg, yaw_deg, roll_deg = compute_head_pose(lm.landmark, w, h)
                head_direction = head_pose_to_direction(pitch_deg, yaw_deg)
                # Draw landmarks (optional, small circles on nose/chin for debug)
                for idx in [NOSE_TIP, CHIN]:
                    pt = lm.landmark[idx]
                    cx, cy = int(pt.x * w), int(pt.y * h)
                    cv2.circle(frame, (cx, cy), 4, (255, 255, 0), -1)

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

            # Behavior context for admin: normal writing vs potential cheating
            if (cell_phone_detected or chitsheet_detected) and head_direction in LOOKING_DOWN_DIRECTIONS:
                behavior_context = "potential_cheating"
                behavior_label = "Potential cheating (prohibited item + looking down)"
            elif head_direction in LOOKING_DOWN_DIRECTIONS:
                behavior_context = "normal_writing"
                behavior_label = "Likely normal (looking down at paper)"
            elif look_away_alert:
                behavior_context = "peeking"
                behavior_label = "Possible peeking (looking left/right)"
            else:
                behavior_context = "ok"
                behavior_label = "OK"

            # --- Ensemble: build alerts (id, type, message, timestamp) ---
            alerts = []
            now_ts = time.monotonic()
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
                if look_away_alert:
                    key = "look_away"
                    if now_ts - last_alert_msg.get(key, 0) >= ALERT_COOLDOWN_SEC:
                        last_alert_msg[key] = now_ts
                        alert_id += 1
                        dir_label = head_direction_history[-1] if head_direction_history else "away"
                        alerts.append({
                            "id": alert_id,
                            "type": "yellow",
                            "message": f"Possible peeking: looking {dir_label} for 3s",
                            "timestamp": wall_ts,
                        })
                if cell_phone_detected and head_direction in LOOKING_DOWN_DIRECTIONS:
                    key = "cheating_phone"
                    if now_ts - last_alert_msg.get(key, 0) >= ALERT_COOLDOWN_SEC:
                        last_alert_msg[key] = now_ts
                        alert_id += 1
                        alerts.append({
                            "id": alert_id,
                            "type": "red",
                            "message": "Potential cheating: phone detected while looking down (not normal writing)",
                            "timestamp": wall_ts,
                        })
                elif chitsheet_detected and head_direction in LOOKING_DOWN_DIRECTIONS:
                    key = "cheating_chitsheet"
                    if now_ts - last_alert_msg.get(key, 0) >= ALERT_COOLDOWN_SEC:
                        last_alert_msg[key] = now_ts
                        alert_id += 1
                        alerts.append({
                            "id": alert_id,
                            "type": "red",
                            "message": "Potential cheating: chitsheet detected while looking down (not normal writing)",
                            "timestamp": wall_ts,
                        })
                elif cell_phone_detected:
                    if head_direction == "Straight":
                        key = "phone_straight"
                        if now_ts - last_alert_msg.get(key, 0) >= ALERT_COOLDOWN_SEC:
                            last_alert_msg[key] = now_ts
                            alert_id += 1
                            alerts.append({
                                "id": alert_id,
                                "type": "yellow",
                                "message": "Cell phone detected (user looking straight)",
                                "timestamp": wall_ts,
                            })
                    else:
                        key = "phone_other"
                        if now_ts - last_alert_msg.get(key, 0) >= ALERT_COOLDOWN_SEC:
                            last_alert_msg[key] = now_ts
                            alert_id += 1
                            alerts.append({
                                "id": alert_id,
                                "type": "yellow",
                                "message": "Cell phone in frame",
                                "timestamp": wall_ts,
                            })
                elif chitsheet_detected:
                    key = "chitsheet_only"
                    if now_ts - last_alert_msg.get(key, 0) >= ALERT_COOLDOWN_SEC:
                        last_alert_msg[key] = now_ts
                        alert_id += 1
                        alerts.append({
                            "id": alert_id,
                            "type": "red",
                            "message": "Chitsheet / cheat sheet detected",
                            "timestamp": wall_ts,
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
            _, jpeg = cv2.imencode(".jpg", frame)
            frame_b64 = base64.b64encode(jpeg.tobytes()).decode("utf-8")

            status_str = f"{behavior_label} | Pose: {head_direction} | Phone: {'Yes' if cell_phone_detected else 'No'} | Chitsheet: {'Yes' if chitsheet_detected else 'No'} | Book: {'Yes' if book_detected else 'No'}"
            payload = {
                "frame": frame_b64,
                "status": status_str,
                "status_detail": {
                    "behavior_context": behavior_context,
                    "behavior_label": behavior_label,
                    "head_pose": head_direction,
                    "pitch": round(pitch_deg, 1),
                    "yaw": round(yaw_deg, 1),
                    "roll": round(roll_deg, 1),
                    "person_detected": person_detected,
                    "cell_phone_detected": cell_phone_detected,
                    "book_detected": book_detected,
                    "chitsheet_detected": chitsheet_detected,
                    "face_detected": face_detected,
                },
                "alerts": alerts,
                "paused": monitoring_paused,
            }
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
