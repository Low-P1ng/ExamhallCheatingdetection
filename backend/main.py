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
# Optional capture size (0 = driver default). Smaller = less lag and faster inference.
WEBCAM_WIDTH = int(os.getenv("WEBCAM_WIDTH", "0"))
WEBCAM_HEIGHT = int(os.getenv("WEBCAM_HEIGHT", "0"))
# Downscale frame before AI if wider than this (0 = no downscale). 960 is a good speed/quality balance.
CAM_PROCESS_MAX_WIDTH = int(os.getenv("CAM_PROCESS_MAX_WIDTH", "960"))
# Webcam driver buffer: 1 = always process latest frame (reduces perceived lag on many cameras).
WEBCAM_BUFFER_SIZE = int(os.getenv("WEBCAM_BUFFER_SIZE", "1"))
# Max faces / people to track in one frame (hall monitoring prototype; use CCTV + NVR later for many rooms)
MAX_FACES = int(os.getenv("MAX_FACES", "10"))
# How long (frames ~30fps) a student id stays "remembered" for re-entry to the same seat/region
ID_REMEMBER_FRAMES = int(os.getenv("ID_REMEMBER_FRAMES", "54000"))
# Frames a person can be briefly unmatched (occlusion) before marked lost
MAX_TRACK_MISS_FRAMES = int(os.getenv("MAX_TRACK_MISS_FRAMES", "60"))
# Stricter than phone/book — reduces "person" false positives on walls, cloth, posters
PERSON_CONF_MIN = float(os.getenv("PERSON_CONF_MIN", "0.52"))
# Min person box area as fraction of frame (filters tiny spurious hits)
PERSON_MIN_AREA_FRAC = float(os.getenv("PERSON_MIN_AREA_FRAC", "0.0012"))
# Reject boxes much wider than tall (typical wall/blanket false positives)
PERSON_MAX_WIDTH_OVER_HEIGHT = float(os.getenv("PERSON_MAX_WIDTH_OVER_HEIGHT", "1.35"))
# --- Object classes (COCO phone/book): reduce false positives ---
# Slightly lower default = register phone a bit sooner (still filtered by geometry + person overlap).
PHONE_CONF_MIN = float(os.getenv("PHONE_CONF_MIN", "0.46"))
# When no person box in frame, require extra-high conf (phones should be near a student)
PHONE_CONF_ORPHAN_MIN = float(os.getenv("PHONE_CONF_ORPHAN_MIN", "0.72"))
BOOK_CONF_MIN = float(os.getenv("BOOK_CONF_MIN", "0.48"))
CHITSHEET_CONF_MIN = float(os.getenv("CHITSHEET_CONF_MIN", "0.50"))
# Consecutive frames with a validated detection before trusting (kills 1-frame glitches)
PHONE_CONFIRM_FRAMES = int(os.getenv("PHONE_CONFIRM_FRAMES", "1"))
# YOLO: min conf for raw boxes (phones benefit from slightly lower threshold for speed of detection)
YOLO_DETECT_CONF = float(os.getenv("YOLO_DETECT_CONF", "0.24"))
YOLO_IMGSZ = int(os.getenv("YOLO_IMGSZ", "512"))
# Use FP16 on CUDA when YOLO_HALF unset or "auto" (faster inference, lower VRAM).
STREAM_JPEG_QUALITY = int(os.getenv("STREAM_JPEG_QUALITY", "68"))
PROOF_JPEG_QUALITY = int(os.getenv("PROOF_JPEG_QUALITY", "88"))
# Sleep after each sent frame — lower = snappier UI (more CPU). 0 = no extra delay.
STREAM_SLEEP_SEC = float(os.getenv("STREAM_SLEEP_SEC", "0.008"))
# Phone alerts + proof snapshots can use a shorter cooldown than other alerts.
PHONE_ALERT_COOLDOWN_SEC = float(os.getenv("PHONE_ALERT_COOLDOWN_SEC", "0.85"))
GENERAL_ALERT_COOLDOWN_SEC = float(os.getenv("ALERT_COOLDOWN_SEC", "2.5"))
# Run optional chitsheet YOLO only every N frames (1 = every frame; 2 = ~2× faster pipeline).
CHITSHEET_EVERY_N = max(1, int(os.getenv("CHITSHEET_EVERY_N", "2")))
BOOK_CONFIRM_FRAMES = int(os.getenv("BOOK_CONFIRM_FRAMES", "2"))
# Inflate person boxes when checking phone/book overlap (hands extend outside torso box)
PERSON_BOX_EXPAND = float(os.getenv("PERSON_BOX_EXPAND", "0.22"))
CHITSHEET_CONFIRM_FRAMES = int(os.getenv("CHITSHEET_CONFIRM_FRAMES", "2"))


def _alert_cooldown_for_key(key: str) -> float:
    """Phone-related keys use a shorter cooldown so proof snapshots can fire sooner."""
    if "phone" in key and "chitsheet" not in key:
        return PHONE_ALERT_COOLDOWN_SEC
    return GENERAL_ALERT_COOLDOWN_SEC


def _yolo_predict_half() -> bool:
    v = os.getenv("YOLO_HALF", "").strip().lower()
    if v in ("0", "false", "no"):
        return False
    if v in ("1", "true", "yes"):
        return True
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


# Optional exam hall label and seat limit (0 = no limit / no over-capacity warning)
EXAM_ROOM_NAME = os.getenv("EXAM_ROOM_NAME", "Hall A")
ROOM_CAPACITY = int(os.getenv("ROOM_CAPACITY", "0"))
# Last hall analytics snapshot (updated while /ws/admin is streaming)
_hall_snapshot: dict = {}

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
        ok, jpeg = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), PROOF_JPEG_QUALITY])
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


def _box_area(b: tuple[int, int, int, int]) -> float:
    return float(max(0, b[2] - b[0]) * max(0, b[3] - b[1]))


def _center_inside_box(cx: float, cy: float, box: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = box
    return x1 <= cx <= x2 and y1 <= cy <= y2


def is_plausible_person_box(
    xyxy: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
    min_area_frac: float = 0.0012,
    max_w_over_h: float = 1.35,
) -> bool:
    """
    Filter obvious non-person YOLO false positives (plain walls, fabric strips) using size + aspect.
    Seated/standing people in view usually have height >= width; wall patches are often wide & short.
    """
    x1, y1, x2, y2 = xyxy
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    area = bw * bh
    if area < min_area_frac * frame_w * frame_h:
        return False
    w_over_h = bw / bh
    if w_over_h > max_w_over_h:
        return False
    if w_over_h < 0.08:
        return False
    return True


def dedupe_person_boxes(
    boxes: list[tuple[int, int, int, int]],
    iou_dup: float = 0.38,
) -> list[tuple[int, int, int, int]]:
    """
    YOLO often emits two boxes for one person (e.g. head vs torso). Keep the largest
    box per cluster and drop highly overlapping / contained fragments.
    """
    if len(boxes) < 2:
        return boxes
    # Largest boxes first — prefer full-body detections
    sorted_boxes = sorted(boxes, key=_box_area, reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for b in sorted_boxes:
        bx1, by1, bx2, by2 = b
        cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
        ab = _box_area(b)
        duplicate = False
        for k in kept:
            iou = _iou_xyxy(b, k)
            if iou >= iou_dup:
                duplicate = True
                break
            ak = _box_area(k)
            kx1, ky1, kx2, ky2 = k
            kcx, kcy = (kx1 + kx2) / 2.0, (ky1 + ky2) / 2.0
            # Smaller fragment whose center lies inside the other box (partial double count)
            if ab < ak * 0.92 and _center_inside_box(cx, cy, k):
                duplicate = True
                break
            if ak < ab * 0.92 and _center_inside_box(kcx, kcy, b):
                duplicate = True
                break
        if not duplicate:
            kept.append(b)
    return kept


def _box_center_xy(xyxy: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = xyxy
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def expand_box_xyxy(
    xyxy: tuple[int, int, int, int],
    margin: float,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int]:
    """Grow box by margin fraction (for associating objects held beside torso)."""
    x1, y1, x2, y2 = xyxy
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    dx = bw * margin
    dy = bh * margin
    nx1 = int(max(0, x1 - dx))
    ny1 = int(max(0, y1 - dy))
    nx2 = int(min(frame_w - 1, x2 + dx))
    ny2 = int(min(frame_h - 1, y2 + dy))
    return (nx1, ny1, nx2, ny2)


def object_near_any_person(
    obj_xy: tuple[int, int, int, int],
    person_boxes: list[tuple[int, int, int, int]],
    min_iou: float = 0.02,
    frame_wh: Optional[tuple[int, int]] = None,
    expand_person: float = 0.0,
) -> bool:
    """Handheld objects should overlap an expanded student region (hands often outside raw box)."""
    if not person_boxes:
        return False
    cx, cy = _box_center_xy(obj_xy)
    fw, fh = frame_wh if frame_wh else (10**9, 10**9)
    for pb in person_boxes:
        q = expand_box_xyxy(pb, expand_person, fw, fh) if expand_person > 0 else pb
        if _iou_xyxy(obj_xy, q) >= min_iou:
            return True
        if _center_inside_box(cx, cy, q):
            return True
    return False


def coco_book_likely_phone_mislabel(
    box: tuple[int, int, int, int],
    person_boxes: list[tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
) -> bool:
    """
    COCO often labels a phone as 'book'. Small phone-like box on a student → treat as phone.
    Large flat regions stay as book candidates.
    """
    if not person_boxes:
        return False
    fa = float(frame_w * frame_h)
    if _box_area(box) > 0.042 * fa:
        return False
    if not is_plausible_phone_box(box, frame_w, frame_h):
        return False
    if not object_near_any_person(
        box,
        person_boxes,
        min_iou=0.008,
        frame_wh=(frame_w, frame_h),
        expand_person=PERSON_BOX_EXPAND,
    ):
        return False
    return True


def is_plausible_phone_box(
    xyxy: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
) -> bool:
    """Phones are small–medium rectangles; reject huge panels and extreme slivers."""
    x1, y1, x2, y2 = xyxy
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    area = bw * bh
    fa = float(frame_w * frame_h)
    if area < 0.00005 * fa:
        return False
    if area > 0.065 * fa:
        return False
    ar = bw / bh
    if ar > 2.85 or ar < 0.2:
        return False
    return True


def is_plausible_book_box(
    xyxy: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
) -> bool:
    x1, y1, x2, y2 = xyxy
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    area = bw * bh
    fa = float(frame_w * frame_h)
    if area < 0.00015 * fa:
        return False
    if area > 0.18 * fa:
        return False
    ar = bw / bh
    if ar > 4.5 or ar < 0.12:
        return False
    return True


def filter_phone_detections(
    raw: list[tuple[tuple[int, int, int, int], float]],
    person_boxes_xy: list[tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
) -> list[tuple[int, int, int, int]]:
    """Apply conf + geometry + (strongly recommended) person association."""
    out: list[tuple[int, int, int, int]] = []
    for box, conf in raw:
        if not is_plausible_phone_box(box, frame_w, frame_h):
            continue
        if person_boxes_xy:
            if conf < PHONE_CONF_MIN:
                continue
            if not object_near_any_person(
                box,
                person_boxes_xy,
                min_iou=0.008,
                frame_wh=(frame_w, frame_h),
                expand_person=PERSON_BOX_EXPAND,
            ):
                continue
        else:
            if conf < PHONE_CONF_ORPHAN_MIN:
                continue
        out.append(box)
    return out


def filter_book_detections(
    raw: list[tuple[tuple[int, int, int, int], float]],
    person_boxes_xy: list[tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
    book_conf: float,
) -> list[tuple[int, int, int, int]]:
    if not person_boxes_xy:
        return []
    out: list[tuple[int, int, int, int]] = []
    for box, conf in raw:
        if conf < book_conf:
            continue
        if not is_plausible_book_box(box, frame_w, frame_h):
            continue
        if person_boxes_xy and not object_near_any_person(
            box,
            person_boxes_xy,
            min_iou=0.01,
            frame_wh=(frame_w, frame_h),
            expand_person=PERSON_BOX_EXPAND,
        ):
            continue
        out.append(box)
    return out


def is_plausible_chitsheet_box(
    xyxy: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
) -> bool:
    x1, y1, x2, y2 = xyxy
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    area = bw * bh
    fa = float(frame_w * frame_h)
    if area < 0.00004 * fa:
        return False
    if area > 0.12 * fa:
        return False
    ar = bw / bh
    if ar > 3.2 or ar < 0.18:
        return False
    return True


def filter_chitsheet_detections(
    raw: list[tuple[tuple[int, int, int, int], float]],
    person_boxes_xy: list[tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
) -> list[tuple[int, int, int, int]]:
    if not person_boxes_xy:
        return []
    out: list[tuple[int, int, int, int]] = []
    for box, conf in raw:
        if conf < CHITSHEET_CONF_MIN:
            continue
        if not is_plausible_chitsheet_box(box, frame_w, frame_h):
            continue
        if person_boxes_xy and not object_near_any_person(
            box,
            person_boxes_xy,
            min_iou=0.015,
            frame_wh=(frame_w, frame_h),
            expand_person=PERSON_BOX_EXPAND,
        ):
            continue
        out.append(box)
    return out


class PersistentPersonTracker:
    """
    Exam-hall student IDs: monotonic assignment (never reuse a number for a different person).
    Same physical student keeps the same ID across brief occlusion; returning within the room
    can revive the same ID via IoU against last known position (spatial memory).

    True permanent identity across days needs face enrollment — not in this prototype.
    """

    def __init__(
        self,
        iou_match: float = 0.25,
        revive_iou: float = 0.12,
        max_miss_frames: int = 60,
        remember_frames: int = 9000,
    ):
        self.iou_match = float(iou_match)
        self.revive_iou = float(revive_iou)
        self.max_miss_frames = int(max_miss_frames)
        self.remember_frames = int(remember_frames)
        self._next_id = 1
        # Active: student_id -> {"bbox": xyxy, "missed": int}
        self._active: dict[int, dict] = {}
        # Recently lost (revivable): student_id -> {"bbox": xyxy, "age": frames since lost}
        self._lost: dict[int, dict] = {}

    def update(self, detections_xyxy: list[tuple[int, int, int, int]]) -> list[dict]:
        dets = list(detections_xyxy)
        used_det: set[int] = set()
        matched_tid: set[int] = set()

        # 1) Match each detection to at most one active student (greedy, best IoU first)
        for det_idx, det in enumerate(dets):
            best_tid: Optional[int] = None
            best_iou = 0.0
            for tid, st in self._active.items():
                if tid in matched_tid:
                    continue
                iou = _iou_xyxy(det, st["bbox"])
                if iou >= self.iou_match and iou > best_iou:
                    best_iou = iou
                    best_tid = tid
            if best_tid is not None:
                matched_tid.add(best_tid)
                used_det.add(det_idx)
                self._active[best_tid] = {"bbox": det, "missed": 0}

        # 2) Active students with no detection this frame: missed counter or move to memory
        for tid in list(self._active.keys()):
            if tid in matched_tid:
                continue
            st = self._active[tid]
            missed = st.get("missed", 0) + 1
            if missed > self.max_miss_frames:
                self._lost[tid] = {"bbox": st["bbox"], "age": 0}
                del self._active[tid]
            else:
                self._active[tid] = {"bbox": st["bbox"], "missed": missed}

        # 3) Unmatched detections: revive a recently lost student id (same seat / region)
        for det_idx, det in enumerate(dets):
            if det_idx in used_det:
                continue
            best_tid: Optional[int] = None
            best_iou = 0.0
            for tid, rec in self._lost.items():
                iou = _iou_xyxy(det, rec["bbox"])
                if iou >= self.revive_iou and iou > best_iou:
                    best_iou = iou
                    best_tid = tid
            if best_tid is not None:
                del self._lost[best_tid]
                self._active[best_tid] = {"bbox": det, "missed": 0}
                used_det.add(det_idx)

        # 4) Brand-new person in frame -> new id (monotonic; numbers are never reused)
        for det_idx, det in enumerate(dets):
            if det_idx in used_det:
                continue
            tid = self._next_id
            self._next_id += 1
            self._active[tid] = {"bbox": det, "missed": 0}

        # 5) Age lost-memory entries; after window, id is retired (still never reassigned to a new person)
        for tid in list(self._lost.keys()):
            rec = self._lost[tid]
            rec["age"] = rec.get("age", 0) + 1
            if rec["age"] > self.remember_frames:
                del self._lost[tid]

        out = []
        for tid, st in sorted(self._active.items(), key=lambda x: x[0]):
            x1, y1, x2, y2 = st["bbox"]
            out.append({"id": int(tid), "bbox": [int(x1), int(y1), int(x2), int(y2)]})
        return out


def face_bbox_from_landmarks(landmark_list, w: int, h: int) -> tuple[int, int, int, int]:
    xs = [lm.x * w for lm in landmark_list]
    ys = [lm.y * h for lm in landmark_list]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def assign_object_to_person(
    obj_xyxy: tuple[int, int, int, int],
    persons: list[dict],
    frame_w: int,
    frame_h: int,
) -> Optional[int]:
    """Map a phone/book/chitsheet/face box to the best-matching tracked person id."""
    if not persons:
        return None
    ox1, oy1, ox2, oy2 = obj_xyxy
    oc = ((ox1 + ox2) / 2, (oy1 + oy2) / 2)
    best_pid: Optional[int] = None
    best_iou = 0.0
    for p in persons:
        pb = (int(p["bbox"][0]), int(p["bbox"][1]), int(p["bbox"][2]), int(p["bbox"][3]))
        eb = expand_box_xyxy(pb, PERSON_BOX_EXPAND, frame_w, frame_h)
        iou = _iou_xyxy(obj_xyxy, eb)
        if iou > best_iou:
            best_iou = iou
            best_pid = int(p["id"])
    if best_iou >= 0.05:
        return best_pid
    for p in persons:
        pb = (int(p["bbox"][0]), int(p["bbox"][1]), int(p["bbox"][2]), int(p["bbox"][3]))
        eb = expand_box_xyxy(pb, PERSON_BOX_EXPAND, frame_w, frame_h)
        x1, y1, x2, y2 = eb
        if x1 <= oc[0] <= x2 and y1 <= oc[1] <= y2:
            return int(p["id"])
    diag = float(np.hypot(frame_w, frame_h))
    best_d = 1e9
    best_pid2: Optional[int] = None
    for p in persons:
        x1, y1, x2, y2 = (int(p["bbox"][0]), int(p["bbox"][1]), int(p["bbox"][2]), int(p["bbox"][3]))
        pc = ((x1 + x2) / 2, (y1 + y2) / 2)
        d = float(np.hypot(oc[0] - pc[0], oc[1] - pc[1]))
        if d < best_d:
            best_d = d
            best_pid2 = int(p["id"])
    if best_pid2 is not None and best_d < 0.18 * diag:
        return best_pid2
    return None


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

        refine = os.getenv("MP_REFINE_LANDMARKS", "0").strip().lower() in ("1", "true", "yes")
        _mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            # MediaPipe FaceMesh is CPU-heavy; 4 faces is a practical laptop cap (raise for CCTV + GPU).
            max_num_faces=min(max(1, MAX_FACES), 4),
            refine_landmarks=refine,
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


@app.get("/api/health")
def health():
    return {"ok": True, "service": "exam-hall-monitor"}


@app.get("/api/hall")
def get_hall_snapshot():
    """Latest session analytics (same structure as WebSocket `hall_status`). Empty until a stream runs."""
    if not _hall_snapshot:
        return {"message": "No active monitoring session yet", "room_name": EXAM_ROOM_NAME}
    return _hall_snapshot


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

    # Rule 1: time-based occlusion (face missing) -> Yellow (per tracked student id)
    FACE_MISSING_SEC = 3.0

    # Peeking = looking LEFT or RIGHT (at neighbour) for 3 sec. Do NOT include Down — student looks down to write.
    PEEKING_DIRECTIONS = ("Left", "Right")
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

        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, WEBCAM_BUFFER_SIZE)
        except Exception:
            pass
        if WEBCAM_WIDTH > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(WEBCAM_WIDTH))
        if WEBCAM_HEIGHT > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(WEBCAM_HEIGHT))

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_index += 1
            now_perf = time.perf_counter()
            dt_loop = now_perf - _last_perf
            _last_perf = now_perf
            if dt_loop > 1e-6:
                _fps_ema = 0.92 * _fps_ema + 0.08 * (1.0 / dt_loop)
            frames_processed += 1

            # Mirror for natural view
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            if CAM_PROCESS_MAX_WIDTH > 0 and w > CAM_PROCESS_MAX_WIDTH:
                scale = CAM_PROCESS_MAX_WIDTH / float(w)
                nh = max(1, int(round(h * scale)))
                frame = cv2.resize(frame, (CAM_PROCESS_MAX_WIDTH, nh), interpolation=cv2.INTER_AREA)
                h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # --- Module A: YOLOv8 (person, cell phone, book from COCO) ---
            _half = _yolo_predict_half()
            results = yolo.predict(
                source=rgb,
                verbose=False,
                classes=[PERSON_CLS, CELL_PHONE_CLS, BOOK_CLS],
                conf=YOLO_DETECT_CONF,
                iou=0.45,
                imgsz=YOLO_IMGSZ,
                half=_half,
            )
            person_detections_xyxy: list[tuple[int, int, int, int]] = []
            raw_phones: list[tuple[tuple[int, int, int, int], float]] = []
            raw_books: list[tuple[tuple[int, int, int, int], float]] = []
            person_detected = False
            if results and len(results) > 0:
                boxes = results[0].boxes
                if boxes is not None:
                    det_entries: list[tuple[int, float, tuple[int, int, int, int]]] = []
                    for i in range(len(boxes)):
                        cls_id = int(boxes.cls[i].item())
                        conf = float(boxes.conf[i].item())
                        xyxy = boxes.xyxy[i].cpu().numpy()
                        x1, y1, x2, y2 = map(int, xyxy)
                        det_entries.append((cls_id, conf, (x1, y1, x2, y2)))

                    for cls_id, conf, box_tuple in det_entries:
                        if cls_id != PERSON_CLS:
                            continue
                        if conf < PERSON_CONF_MIN:
                            continue
                        if not is_plausible_person_box(
                            box_tuple,
                            w,
                            h,
                            min_area_frac=PERSON_MIN_AREA_FRAC,
                            max_w_over_h=PERSON_MAX_WIDTH_OVER_HEIGHT,
                        ):
                            continue
                        person_detected = True
                        person_detections_xyxy.append(box_tuple)

                    person_boxes_pre = dedupe_person_boxes(person_detections_xyxy)

                    for cls_id, conf, box_tuple in det_entries:
                        if cls_id == PERSON_CLS:
                            continue
                        if conf < YOLO_DETECT_CONF:
                            continue
                        if cls_id == CELL_PHONE_CLS:
                            raw_phones.append((box_tuple, conf))
                            continue
                        if cls_id == BOOK_CLS:
                            if coco_book_likely_phone_mislabel(box_tuple, person_boxes_pre, w, h):
                                raw_phones.append((box_tuple, min(conf + 0.12, 0.99)))
                            else:
                                raw_books.append((box_tuple, conf))

            persons: list[dict] = []
            if person_detections_xyxy:
                person_detections_xyxy = dedupe_person_boxes(person_detections_xyxy)
                persons = person_tracker.update(person_detections_xyxy)
                for p in persons:
                    x1, y1, x2, y2 = map(int, p["bbox"])
                    sid = int(p["id"])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"Student #{sid}",
                        (x1, max(15, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2,
                    )
            else:
                persons = []

            person_boxes_xy = [tuple(int(x) for x in p["bbox"]) for p in persons]
            phone_filtered = filter_phone_detections(raw_phones, person_boxes_xy, w, h)
            # Merge overlapping phone boxes (YOLO sometimes doubles one device; keep one per hand cluster)
            phone_filtered = dedupe_person_boxes(phone_filtered, iou_dup=0.5)
            if len(phone_filtered) > 0:
                _phone_streak += 1
            else:
                _phone_streak = 0
            phone_ok = _phone_streak >= PHONE_CONFIRM_FRAMES and len(phone_filtered) > 0
            phone_boxes = phone_filtered if phone_ok else []
            cell_phone_detected = phone_ok

            book_filtered = filter_book_detections(
                raw_books, person_boxes_xy, w, h, BOOK_CONF_MIN,
            )
            if len(book_filtered) > 0:
                _book_streak += 1
            else:
                _book_streak = 0
            book_ok = _book_streak >= BOOK_CONFIRM_FRAMES and len(book_filtered) > 0
            book_boxes = book_filtered if book_ok else []
            book_detected = book_ok

            phone_pids: set[int] = set()
            for (x1, y1, x2, y2) in phone_boxes:
                pid = assign_object_to_person((x1, y1, x2, y2), persons, w, h)
                if pid is not None:
                    phone_pids.add(pid)
                tag = f"phone (S{pid})" if pid is not None else "phone"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, tag, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            book_pids: set[int] = set()
            for (x1, y1, x2, y2) in book_boxes:
                pid = assign_object_to_person((x1, y1, x2, y2), persons, w, h)
                if pid is not None:
                    book_pids.add(pid)
                tag = f"book (S{pid})" if pid is not None else "book"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(frame, tag, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

            # --- Optional: custom chitsheet model (may run every Nth frame to cut lag) ---
            chitsheet_boxes: list[tuple[int, int, int, int]] = []
            chitsheet_detected = False
            if chitsheet_model is not None:
                run_chitsheet_infer = (frame_index - 1) % CHITSHEET_EVERY_N == 0
                if run_chitsheet_infer:
                    cs_results = chitsheet_model.predict(
                        source=rgb,
                        verbose=False,
                        conf=YOLO_DETECT_CONF,
                        iou=0.45,
                        imgsz=YOLO_IMGSZ,
                        half=_half,
                    )
                    raw_chits: list[tuple[tuple[int, int, int, int], float]] = []
                    if cs_results and len(cs_results) > 0 and cs_results[0].boxes is not None:
                        for i in range(len(cs_results[0].boxes)):
                            conf = float(cs_results[0].boxes.conf[i].item())
                            if conf < YOLO_DETECT_CONF:
                                continue
                            xyxy = cs_results[0].boxes.xyxy[i].cpu().numpy()
                            x1, y1, x2, y2 = map(int, xyxy)
                            raw_chits.append(((x1, y1, x2, y2), conf))
                    ch_filt = filter_chitsheet_detections(raw_chits, person_boxes_xy, w, h)
                    if len(ch_filt) > 0:
                        _chitsheet_streak += 1
                    else:
                        _chitsheet_streak = 0
                    ch_ok = _chitsheet_streak >= CHITSHEET_CONFIRM_FRAMES and len(ch_filt) > 0
                    chitsheet_boxes = ch_filt if ch_ok else []
                    chitsheet_detected = ch_ok
                    _chitsheet_cached_boxes = list(chitsheet_boxes)
                    _chitsheet_cached_detected = chitsheet_detected
                else:
                    chitsheet_boxes = list(_chitsheet_cached_boxes)
                    chitsheet_detected = _chitsheet_cached_detected
                for (x1, y1, x2, y2) in chitsheet_boxes:
                    pid = assign_object_to_person((x1, y1, x2, y2), persons, w, h)
                    tag = f"chitsheet (S{pid})" if pid is not None else "chitsheet"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, tag, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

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

            face_detected = len(face_infos) > 0
            head_direction = "Unknown"
            pitch_deg = yaw_deg = roll_deg = 0.0
            if face_infos:
                primary = max(
                    face_infos,
                    key=lambda f: max(1, (f["bbox"][2] - f["bbox"][0])) * max(1, (f["bbox"][3] - f["bbox"][1])),
                )
                head_direction = primary["direction"]
                pitch_deg = float(primary["pitch"])
                yaw_deg = float(primary["yaw"])
                roll_deg = float(primary["roll"])

            now_mono = time.monotonic()
            pids_in_frame = {int(p["id"]) for p in persons}
            matched_face_pids = {f["pid"] for f in face_infos if f["pid"] is not None}
            for pid in pids_in_frame:
                if pid in matched_face_pids:
                    missing_face_since.pop(pid, None)
                else:
                    missing_face_since.setdefault(pid, now_mono)
            for pid in list(missing_face_since.keys()):
                if pid not in pids_in_frame:
                    del missing_face_since[pid]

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

            look_down_pids = {
                f["pid"] for f in face_infos
                if f["pid"] is not None and f["direction"] in LOOKING_DOWN_DIRECTIONS
            }
            straight_pids = {
                f["pid"] for f in face_infos
                if f["pid"] is not None and f["direction"] == "Straight"
            }

            def _any_peeking_alert() -> bool:
                for pid, hist in peek_hist_by_pid.items():
                    if len(hist) >= PEEK_FRAMES:
                        return True
                return False

            look_away_alert = _any_peeking_alert()

            potential_cheat = False
            for pid in phone_pids:
                if pid in look_down_pids:
                    potential_cheat = True
                    break
            if not potential_cheat:
                for pid in chitsheet_pids:
                    if pid in look_down_pids:
                        potential_cheat = True
                        break
            if not potential_cheat and persons and (cell_phone_detected or chitsheet_detected):
                if not phone_pids and not chitsheet_pids:
                    if head_direction in LOOKING_DOWN_DIRECTIONS:
                        potential_cheat = True

            if potential_cheat:
                behavior_context = "potential_cheating"
                behavior_label = "Potential cheating (matched to student + pose)"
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

            # --- Ensemble: build alerts (per student id when possible) ---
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
                        alerts.append({
                            "id": alert_id,
                            "type": "yellow",
                            "message": f"Student #{pid}: book in frame",
                            "timestamp": wall_ts,
                            "person_id": pid,
                        })

                if book_detected and not book_pids:
                    key = "book_global"
                    if now_ts - last_alert_msg.get(key, 0) >= _alert_cooldown_for_key(key):
                        last_alert_msg[key] = now_ts
                        alert_id += 1
                        alerts.append({
                            "id": alert_id,
                            "type": "yellow",
                            "message": "Book in frame",
                            "timestamp": wall_ts,
                            "person_id": None,
                        })

                if ROOM_CAPACITY > 0 and len(persons) > ROOM_CAPACITY:
                    key = "room_overcapacity"
                    if now_ts - last_alert_msg.get(key, 0) >= 15.0:
                        last_alert_msg[key] = now_ts
                        alert_id += 1
                        alerts.append({
                            "id": alert_id,
                            "type": "yellow",
                            "message": (
                                f"Room over capacity: {len(persons)} people visible / seat limit {ROOM_CAPACITY} "
                                f"({EXAM_ROOM_NAME})"
                            ),
                            "timestamp": wall_ts,
                            "person_id": None,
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
                    "tracked_student_ids": [int(p["id"]) for p in persons],
                    "face_count": len(face_infos),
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
                "hall_status": hall_status,
            }
            latest_status_detail = payload["status_detail"]
            latest_alerts = (alerts + latest_alerts)[:400]
            try:
                await websocket.send_json(payload)
            except Exception:
                break
            await asyncio.sleep(max(0.0, STREAM_SLEEP_SEC))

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
