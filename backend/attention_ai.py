from __future__ import annotations

from collections import deque
from typing import Any


class AttentionTracker:
    """Temporal eye/head attention analyzer with false-positive suppression."""

    def __init__(self):
        self.left_events = deque(maxlen=240)
        self.right_events = deque(maxlen=240)
        self.down_events = deque(maxlen=240)
        self.away_events = deque(maxlen=360)
        self.scan_events = deque(maxlen=360)
        self.last_gaze: str = "Center"
        self.last_change_ts: float = 0.0
        self.attention_score = 94.0
        self._offscreen_streak = 0
        self._down_streak = 0

    def _prune(self, q: deque, now_ts: float, window_sec: float):
        while q and now_ts - q[0] > window_sec:
            q.popleft()

    def update(
        self,
        *,
        now_ts: float,
        face_detected: bool,
        head_pose: str,
        eye_gaze: str,
        low_light_hint: bool,
        writing_context: dict[str, Any] | None = None,
    ) -> dict:
        wc = writing_context or {}
        if not face_detected:
            self.attention_score = max(0.0, self.attention_score - 1.2)
            self._offscreen_streak += 1
            return {
                "attention_score": round(self.attention_score, 1),
                "focus_stability": 20,
                "attention_state": "Attention Lost",
                "attention_lost": True,
                "offscreen_focus": True,
                "suspicious_gaze": True,
                "repeated_left_peeking": False,
                "repeated_right_peeking": False,
                "suspicious_downward_viewing": False,
                "repeated_gaze_diversion": False,
                "visual_scanning": False,
                "left_count": 0,
                "right_count": 0,
                "down_count": 0,
                "diversion_count": 0,
                "scan_count": 0,
            }

        # Natural movement tolerance and decay/recovery.
        self.attention_score = min(100.0, self.attention_score + 0.15)
        self._offscreen_streak = 0

        is_left = eye_gaze == "Left" or head_pose == "Left"
        is_right = eye_gaze == "Right" or head_pose == "Right"
        is_down = head_pose in ("Down", "Down-Left", "Down-Right")
        is_away = is_left or is_right

        if is_left:
            self.left_events.append(now_ts)
        if is_right:
            self.right_events.append(now_ts)
        if is_down:
            self.down_events.append(now_ts)
            self._down_streak += 1
        else:
            self._down_streak = max(0, self._down_streak - 1)
        if is_away:
            self.away_events.append(now_ts)

        if eye_gaze != self.last_gaze:
            if self.last_change_ts and (now_ts - self.last_change_ts) <= 1.0:
                self.scan_events.append(now_ts)
            self.last_gaze = eye_gaze
            self.last_change_ts = now_ts

        self._prune(self.left_events, now_ts, 10.0)
        self._prune(self.right_events, now_ts, 10.0)
        self._prune(self.down_events, now_ts, 12.0)
        self._prune(self.away_events, now_ts, 10.0)
        self._prune(self.scan_events, now_ts, 8.0)

        left_count = len(self.left_events)
        right_count = len(self.right_events)
        down_count = len(self.down_events)
        diversion_count = len(self.away_events)
        scan_count = len(self.scan_events)

        suppress_down = bool(wc.get("suppress_down_suspicion", False))
        elevate_down_peek = bool(wc.get("possible_downward_peeking", False))
        writing_ok = bool(wc.get("writing_activity_detected", False))
        wconf = float(wc.get("writing_confidence", 0.0) or 0.0)

        # Downward: do not treat sustained "looking at paper" as cheating.
        # Flag only context-aware patterns (see WritingContextEngine).
        if suppress_down or (writing_ok and wconf >= 0.50 and not elevate_down_peek):
            suspicious_down = False
        elif elevate_down_peek:
            suspicious_down = down_count >= 6 and self._down_streak >= 5
        else:
            suspicious_down = False

        # Temporal suspicious rules (no single-frame triggers).
        repeated_left = left_count >= 8
        repeated_right = right_count >= 8
        repeated_diversion = diversion_count >= 12
        visual_scanning = scan_count >= 8 and (left_count >= 4 and right_count >= 4)
        offscreen_focus = repeated_diversion and (left_count >= 6 or right_count >= 6)

        suspicious = repeated_left or repeated_right or suspicious_down or repeated_diversion or visual_scanning or offscreen_focus

        penalty = 0.0
        if repeated_left:
            penalty += 0.8
        if repeated_right:
            penalty += 0.8
        if suspicious_down:
            penalty += 0.9
        if repeated_diversion:
            penalty += 1.0
        if visual_scanning:
            penalty += 1.2
        if offscreen_focus:
            penalty += 1.1
        if low_light_hint:
            penalty *= 0.8  # reduce false positives in poor lighting
        self.attention_score = max(0.0, min(100.0, self.attention_score - penalty))

        # Recover score during confident, stable writing episodes (small per-frame nudge).
        if writing_ok and wconf >= 0.54 and suppress_down:
            self.attention_score = min(100.0, self.attention_score + 0.07)
        elif writing_ok and wconf >= 0.48:
            self.attention_score = min(100.0, self.attention_score + 0.03)

        focus_stability = int(max(0, min(100, self.attention_score - (scan_count * 2))))
        if self.attention_score >= 80:
            state = "Focused"
        elif self.attention_score >= 65:
            state = "Distracted"
        elif self.attention_score >= 50:
            state = "Warning"
        elif self.attention_score >= 35:
            state = "Suspicious"
        else:
            state = "Critical"

        return {
            "attention_score": round(self.attention_score, 1),
            "focus_stability": focus_stability,
            "attention_state": state,
            "attention_lost": state in ("Suspicious", "Critical") and offscreen_focus,
            "offscreen_focus": offscreen_focus,
            "suspicious_gaze": suspicious,
            "repeated_left_peeking": repeated_left,
            "repeated_right_peeking": repeated_right,
            "suspicious_downward_viewing": suspicious_down,
            "repeated_gaze_diversion": repeated_diversion,
            "visual_scanning": visual_scanning,
            "left_count": left_count,
            "right_count": right_count,
            "down_count": down_count,
            "diversion_count": diversion_count,
            "scan_count": scan_count,
        }
