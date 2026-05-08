"""
Writing Detection Context Engine — correlates head pose, gaze, hands, and motion over time
to separate normal exam writing from suspicious downward peeking / desk scanning.
"""

from __future__ import annotations

from collections import deque
from typing import Any

LOOKING_DOWN = frozenset({"Down", "Down-Left", "Down-Right"})


class WritingContextEngine:
    """Rolling-window behavior analysis for downward head/gaze + hand context."""

    def __init__(self) -> None:
        self._down_streak = 0
        self._prev_head_down = False
        self._segment_start = 0.0
        self._short_peak_end_ts: deque[float] = deque(maxlen=32)
        self._pitch_when_down: deque[float] = deque(maxlen=90)
        self._motion_when_down: deque[int] = deque(maxlen=90)
        self._gaze_changes_while_down = 0
        self._last_eye: str = "Center"
        self._writing_conf_ema = 0.42
        self._rhythm_ema = 0.0
        self._gaze_jitter_ema = 0.0

    def _prune_peaks(self, now_ts: float, window: float) -> None:
        while self._short_peak_end_ts and now_ts - self._short_peak_end_ts[0] > window:
            self._short_peak_end_ts.popleft()

    def update(
        self,
        *,
        now_ts: float,
        face_detected: bool,
        head_pose: str,
        eye_gaze: str,
        pitch_deg: float,
        hand_state: dict[str, Any],
    ) -> dict[str, Any]:
        motion = int(hand_state.get("motion_activity_score") or 0)
        in_wz = bool(hand_state.get("in_writing_zone", False))
        hands_vis = bool(hand_state.get("hands_visible", False))
        low_light = bool(hand_state.get("low_light_hint", False))

        head_down = bool(face_detected and head_pose in LOOKING_DOWN)

        # Quick down→up cycles ("peek" segments under ~0.55s in the down pose)
        if head_down and not self._prev_head_down:
            self._segment_start = now_ts
            self._gaze_changes_while_down = 0
            self._last_eye = eye_gaze
        if not head_down and self._prev_head_down:
            dur = now_ts - self._segment_start
            if dur < 0.55:
                self._short_peak_end_ts.append(now_ts)
        self._prune_peaks(now_ts, 14.0)

        self._prev_head_down = head_down
        if head_down:
            self._down_streak += 1
            self._pitch_when_down.append(float(pitch_deg))
            self._motion_when_down.append(motion)
            if eye_gaze != self._last_eye:
                self._gaze_changes_while_down += 1
                self._last_eye = eye_gaze
        else:
            self._down_streak = 0
            self._pitch_when_down.clear()
            self._motion_when_down.clear()
            self._gaze_changes_while_down = 0
            self._last_eye = eye_gaze

        # Pitch stability (low variance ≈ steady writing posture vs. nervous scanning)
        pitch_var = 0.0
        if len(self._pitch_when_down) >= 10:
            arr = list(self._pitch_when_down)
            mean = sum(arr) / len(arr)
            pitch_var = sum((x - mean) ** 2 for x in arr) / len(arr)

        mean_motion = 0.0
        if self._motion_when_down:
            mean_motion = sum(self._motion_when_down) / len(self._motion_when_down)

        # Instantaneous evidence for legitimate writing [0, 1]
        inst = 0.18
        if head_down:
            if in_wz:
                inst += 0.30
            if hands_vis:
                inst += 0.18
            if motion >= 22:
                inst += 0.24
            elif motion >= 12:
                inst += 0.12
            if eye_gaze in ("Center", "Unknown"):
                inst += 0.12
            if eye_gaze in ("Left", "Right"):
                inst -= 0.22
            if pitch_var < 180.0:
                inst += 0.10
            if mean_motion >= 14.0:
                inst += 0.08
        inst = max(0.0, min(1.0, inst))

        alpha_w = 0.11 if head_down else 0.20
        self._writing_conf_ema = (1.0 - alpha_w) * self._writing_conf_ema + alpha_w * inst

        self._rhythm_ema = 0.86 * self._rhythm_ema + 0.14 * (motion / 100.0)
        jitter_norm = self._gaze_changes_while_down / max(8, self._down_streak // 4 + 4)
        self._gaze_jitter_ema = 0.88 * self._gaze_jitter_ema + 0.12 * min(1.0, jitter_norm)

        rapid_peeks = len(self._short_peak_end_ts) >= 4
        inactive_long = head_down and self._down_streak >= 38 and (not hands_vis) and motion < 14
        side_eye_stale = head_down and eye_gaze in ("Left", "Right") and self._down_streak >= 22
        scanning_like = rapid_peeks and self._writing_conf_ema < 0.44 and self._rhythm_ema < 0.28
        off_zone_suspicion = (
            head_down
            and self._down_streak >= 26
            and (not in_wz)
            and motion < 18
            and self._gaze_jitter_ema > 0.38
        )

        possible_downward_peeking = bool(
            scanning_like
            or inactive_long
            or (side_eye_stale and motion < 24 and not in_wz)
            or off_zone_suspicion
        )

        suppress_down = bool(
            self._writing_conf_ema >= 0.56
            and head_down
            and (in_wz or motion >= 17 or (hands_vis and mean_motion >= 12))
            and not rapid_peeks
            and self._gaze_jitter_ema < 0.42
        )

        writing_activity = bool(
            head_down
            and (
                self._writing_conf_ema >= 0.52
                or (in_wz and motion >= 14)
                or (hands_vis and motion >= 16 and pitch_var < 240.0)
            )
        )

        attention_stable = bool(
            head_down and self._gaze_changes_while_down <= 4 and pitch_var < 220.0 and self._gaze_jitter_ema < 0.45
        )

        down_suspicion = 0.0
        if possible_downward_peeking:
            down_suspicion = 0.42 + min(0.48, 0.07 * len(self._short_peak_end_ts))
        elif head_down and not suppress_down:
            down_suspicion = 0.12 + 0.25 * float(self._gaze_jitter_ema)
        if suppress_down:
            down_suspicion *= 0.12
        if low_light:
            down_suspicion *= 0.72

        down_suspicion = max(0.0, min(1.0, down_suspicion))

        # Human-readable state for UI / behavior strip
        if not head_down:
            down_state = "Neutral"
        elif suppress_down and writing_activity:
            down_state = "Writing Normally"
        elif suppress_down or (writing_activity and attention_stable):
            down_state = "Legitimate downward focus"
        elif possible_downward_peeking:
            down_state = "Suspicious downward peeking / desk scanning"
        elif self._writing_conf_ema >= 0.38:
            down_state = "Irregular downward attention"
        else:
            down_state = "Unclear downward focus"

        desk_zone = "unknown"
        if in_wz:
            desk_zone = "writing"
        elif hands_vis and not in_wz and motion >= 10:
            desk_zone = "keyboard"
        elif head_down and not hands_vis and not in_wz:
            desk_zone = "off_desk"

        return {
            "writing_activity_detected": writing_activity,
            "attention_stable": attention_stable,
            "possible_downward_peeking": possible_downward_peeking,
            "writing_confidence": round(float(self._writing_conf_ema), 2),
            "down_suspicion_level": round(float(down_suspicion), 2),
            "down_behavior_state": down_state,
            "suppress_down_suspicion": suppress_down,
            "desk_zone": desk_zone,
        }
