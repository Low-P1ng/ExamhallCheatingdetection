import math
from collections import deque

from .motion_history_buffer import MotionHistoryBuffer

FACE_LEFT_SIDE = 234
FACE_RIGHT_SIDE = 454
MOUTH_CENTER = 13


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class GestureAnalysisEngine:
    def __init__(self):
        self.mouth_cover_streak = 0
        self.finger_signal_streak = 0
        self.pointing_streak = 0
        self.ear_events = MotionHistoryBuffer(maxlen=180)
        self.finger_history = deque(maxlen=40)
        self.signal_events = MotionHistoryBuffer(maxlen=180)

    def update(
        self,
        *,
        wrist_points: list[tuple[float, float]],
        finger_count: int,
        person_detected: bool,
        face_landmarks,
        eye_gaze: str,
        head_pose: str,
        frame_w: int,
        frame_h: int,
        now_ts: float,
    ) -> dict[str, bool]:
        hands_visible = bool(wrist_points)
        self.finger_history.append(finger_count)

        if finger_count in (1, 2):
            self.finger_signal_streak += 1
        else:
            self.finger_signal_streak = max(0, self.finger_signal_streak - 1)
        sustained_signal = self.finger_signal_streak >= 14

        recent = list(self.finger_history)[-18:]
        two_count = sum(1 for v in recent if v == 2)
        one_two_mix = sum(1 for v in recent if v in (1, 2))
        pattern_signal = two_count >= 8 or one_two_mix >= 12

        if sustained_signal or pattern_signal:
            self.signal_events.push(now_ts)
        self.signal_events.prune(now_ts, 8.0)
        finger_signaling = self.signal_events.count() >= 4

        if finger_count == 1:
            self.pointing_streak += 1
        else:
            self.pointing_streak = max(0, self.pointing_streak - 1)
        suspicious_pointing = self.pointing_streak >= 30

        hand_toward_ear = False
        hand_covering_mouth = False
        if face_landmarks is not None and wrist_points:
            lm = face_landmarks.landmark
            mouth_xy = (lm[MOUTH_CENTER].x * frame_w, lm[MOUTH_CENTER].y * frame_h)
            left_xy = (lm[FACE_LEFT_SIDE].x * frame_w, lm[FACE_LEFT_SIDE].y * frame_h)
            right_xy = (lm[FACE_RIGHT_SIDE].x * frame_w, lm[FACE_RIGHT_SIDE].y * frame_h)
            face_w = max(_dist(left_xy, right_xy), 1.0)

            near_mouth = any(_dist((wx, wy), mouth_xy) < 0.24 * face_w for wx, wy in wrist_points)
            if near_mouth:
                self.mouth_cover_streak += 1
            else:
                self.mouth_cover_streak = max(0, self.mouth_cover_streak - 1)
            hand_covering_mouth = self.mouth_cover_streak >= 20

            near_ear = any(
                _dist((wx, wy), left_xy) < 0.24 * face_w or _dist((wx, wy), right_xy) < 0.24 * face_w
                for wx, wy in wrist_points
            )
            if near_ear:
                self.ear_events.push(now_ts)
            self.ear_events.prune(now_ts, 10.0)
            hand_toward_ear = self.ear_events.count() >= 8

        return {
            "hands_visible": hands_visible,
            "finger_signaling": finger_signaling,
            "suspicious_pointing": suspicious_pointing,
            "hand_toward_ear_repeated": hand_toward_ear,
            "hand_covering_mouth": hand_covering_mouth,
        }
