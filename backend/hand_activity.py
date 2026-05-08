from __future__ import annotations

import math
import time
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple


# MediaPipe hand landmark indices
WRIST = 0
THUMB_TIP = 4
THUMB_IP = 3
INDEX_TIP = 8
INDEX_PIP = 6
MIDDLE_TIP = 12
MIDDLE_PIP = 10
RING_TIP = 16
RING_PIP = 14
PINKY_TIP = 20
PINKY_PIP = 18

# Face landmarks used for behavior checks
FACE_LEFT_SIDE = 234
FACE_RIGHT_SIDE = 454
MOUTH_CENTER = 13


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _count_raised_fingers(hand_landmarks) -> int:
    lm = hand_landmarks.landmark
    up = [
        lm[INDEX_TIP].y < lm[INDEX_PIP].y,
        lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y,
        lm[RING_TIP].y < lm[RING_PIP].y,
        lm[PINKY_TIP].y < lm[PINKY_PIP].y,
        lm[THUMB_TIP].y < lm[THUMB_IP].y,
    ]
    return int(sum(up))


class HandActivityMonitor:
    """Stateful hand/finger activity analyzer for exam proctoring."""

    def __init__(self):
        self.hidden_hand_since: Optional[float] = None
        self.mouth_cover_streak = 0
        self.finger_signal_streak = 0
        self.pointing_streak = 0
        self.prev_center: Optional[Tuple[float, float]] = None
        self.motion_events: Deque[float] = deque(maxlen=60)
        self.ear_touch_events: Deque[float] = deque(maxlen=60)

    def process(
        self,
        *,
        hands_results,
        face_landmarks,
        frame_width: int,
        frame_height: int,
        person_detected: bool,
        now_ts: float,
    ) -> Dict:
        hand_count = 0
        hands_visible = False
        finger_counts: List[int] = []
        wrist_points: List[Tuple[int, int]] = []
        suspicious_pointing = False
        finger_signaling = False
        repeated_hand_movement = False
        hand_toward_ear_repeated = False
        hand_covering_mouth = False
        hidden_hand_detected = False
        low_light_hint = False

        # Face anchors for spatial checks
        mouth_xy = None
        left_side_xy = None
        right_side_xy = None
        face_width = None
        if face_landmarks is not None:
            lm = face_landmarks.landmark
            mouth_xy = (lm[MOUTH_CENTER].x * frame_width, lm[MOUTH_CENTER].y * frame_height)
            left_side_xy = (lm[FACE_LEFT_SIDE].x * frame_width, lm[FACE_LEFT_SIDE].y * frame_height)
            right_side_xy = (lm[FACE_RIGHT_SIDE].x * frame_width, lm[FACE_RIGHT_SIDE].y * frame_height)
            face_width = max(_dist(left_side_xy, right_side_xy), 1.0)

        # Parse hands
        if hands_results.multi_hand_landmarks:
            hands_visible = True
            hand_count = len(hands_results.multi_hand_landmarks)
            for one_hand in hands_results.multi_hand_landmarks:
                lm = one_hand.landmark
                wrist = (int(lm[WRIST].x * frame_width), int(lm[WRIST].y * frame_height))
                wrist_points.append(wrist)
                cnt = _count_raised_fingers(one_hand)
                finger_counts.append(cnt)

        # Hidden hand heuristic: person visible but no hands for prolonged time
        if person_detected and not hands_visible:
            if self.hidden_hand_since is None:
                self.hidden_hand_since = now_ts
            hidden_hand_detected = (now_ts - self.hidden_hand_since) >= 3.0
        else:
            self.hidden_hand_since = None

        # Suspicious finger signals and pointing
        if any(c in (1, 2) for c in finger_counts):
            self.finger_signal_streak += 1
        else:
            self.finger_signal_streak = 0
        finger_signaling = self.finger_signal_streak >= 12  # ~0.4s @ 30fps

        if any(c == 1 for c in finger_counts):
            self.pointing_streak += 1
        else:
            self.pointing_streak = 0
        suspicious_pointing = self.pointing_streak >= 10

        # Repeated movement heuristic (normalized wrist displacement)
        if wrist_points:
            cx = sum(p[0] for p in wrist_points) / len(wrist_points)
            cy = sum(p[1] for p in wrist_points) / len(wrist_points)
            cur_center = (cx, cy)
            if self.prev_center is not None:
                disp = _dist(cur_center, self.prev_center) / max(min(frame_width, frame_height), 1)
                if disp > 0.035:
                    self.motion_events.append(now_ts)
            self.prev_center = cur_center
        else:
            self.prev_center = None
        while self.motion_events and now_ts - self.motion_events[0] > 6.0:
            self.motion_events.popleft()
        repeated_hand_movement = len(self.motion_events) >= 8

        # Mouth cover and ear-touch heuristics
        if wrist_points and face_width is not None and mouth_xy is not None:
            near_mouth = any(_dist((float(wx), float(wy)), mouth_xy) < (0.35 * face_width) for wx, wy in wrist_points)
            if near_mouth:
                self.mouth_cover_streak += 1
            else:
                self.mouth_cover_streak = 0
            hand_covering_mouth = self.mouth_cover_streak >= 12

            near_ear = any(
                _dist((float(wx), float(wy)), left_side_xy) < (0.30 * face_width)
                or _dist((float(wx), float(wy)), right_side_xy) < (0.30 * face_width)
                for wx, wy in wrist_points
            )
            if near_ear:
                self.ear_touch_events.append(now_ts)
            while self.ear_touch_events and now_ts - self.ear_touch_events[0] > 8.0:
                self.ear_touch_events.popleft()
            hand_toward_ear_repeated = len(self.ear_touch_events) >= 5

        # Aggregate suspicious state with confidence
        suspicious_flags = {
            "finger_signaling": finger_signaling,
            "multiple_hands": hand_count >= 2,
            "hidden_hand_detected": hidden_hand_detected,
            "repeated_hand_movement": repeated_hand_movement,
            "hand_toward_ear_repeated": hand_toward_ear_repeated,
            "hand_covering_mouth": hand_covering_mouth,
            "suspicious_pointing": suspicious_pointing,
        }
        suspicious_count = sum(1 for v in suspicious_flags.values() if v)

        confidence = min(0.98, 0.40 + 0.12 * suspicious_count)
        if finger_signaling or suspicious_pointing:
            confidence = max(confidence, 0.72)
        if hidden_hand_detected and (finger_signaling or hand_toward_ear_repeated):
            confidence = max(confidence, 0.82)

        # Label for UI
        if suspicious_count == 0:
            hand_activity_status = "Normal hand activity"
        elif finger_signaling:
            hand_activity_status = "Finger signaling detected"
        elif suspicious_pointing:
            hand_activity_status = "Suspicious pointing gesture"
        elif hand_toward_ear_repeated:
            hand_activity_status = "Repeated hand-to-ear movement"
        elif hand_covering_mouth:
            hand_activity_status = "Hand covering mouth"
        elif hidden_hand_detected:
            hand_activity_status = "Hidden hand behavior"
        elif hand_count >= 2:
            hand_activity_status = "Multiple hands visible"
        else:
            hand_activity_status = "Suspicious hand movement"

        possible_cheating_gesture = suspicious_count >= 2 or finger_signaling or suspicious_pointing

        return {
            "hands_visible": hands_visible,
            "hand_count": hand_count,
            "finger_count": max(finger_counts) if finger_counts else 0,
            "finger_counts": finger_counts,
            "suspicious_finger_gesture": finger_signaling or suspicious_pointing,
            "hidden_hand_detected": hidden_hand_detected,
            "repeated_hand_movement": repeated_hand_movement,
            "hand_toward_ear_repeated": hand_toward_ear_repeated,
            "hand_covering_mouth": hand_covering_mouth,
            "suspicious_pointing": suspicious_pointing,
            "multiple_hands": hand_count >= 2,
            "possible_cheating_gesture": possible_cheating_gesture,
            "suspicious_confidence": round(float(confidence), 2),
            "hand_activity_status": hand_activity_status,
            "wrist_points": wrist_points,
            "low_light_hint": low_light_hint,
        }
