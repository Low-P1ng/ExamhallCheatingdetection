from __future__ import annotations

import cv2
import numpy as np
from collections import deque

from .gesture_analysis_engine import GestureAnalysisEngine
from .hand_metrics_adapter import adapt_hand_status
from .landmark_smoothing_utility import LandmarkSmoothingUtility
from .movement_pattern_analyzer import MovementPatternAnalyzer
from .suspicious_gesture_classifier import classify_suspicious_gesture, count_raised_fingers


class HandDetectionService:
    def __init__(self):
        self.gesture_engine = GestureAnalysisEngine()
        self.motion_analyzer = MovementPatternAnalyzer()
        self.smoother = LandmarkSmoothingUtility(alpha=0.35)
        self.suspicion_score = 0.0
        self.conf_history = deque(maxlen=120)
        self.event_history = deque(maxlen=240)

    def process(
        self,
        *,
        frame_bgr,
        hands_results,
        face_landmarks,
        person_detected: bool,
        eye_gaze: str,
        head_pose: str,
        now_ts: float,
    ) -> dict:
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        low_light = float(np.mean(gray)) < 55.0

        hand_count = 0
        finger_count = 0
        wrist_points: list[tuple[float, float]] = []
        hand_tracking_lost = False
        unknown_gesture = False
        rapid_repetitive_movement = False

        if hands_results.multi_hand_landmarks:
            hand_count = len(hands_results.multi_hand_landmarks)
            all_pts = []
            for one_hand in hands_results.multi_hand_landmarks:
                c = count_raised_fingers(one_hand)
                finger_count = max(finger_count, c)
                gs = classify_suspicious_gesture(c)
                unknown_gesture = unknown_gesture or gs["unknown_gesture"]
                lm = one_hand.landmark
                wx, wy = lm[0].x * w, lm[0].y * h
                wrist_points.append((wx, wy))
                all_pts.extend([(p.x * w, p.y * h) for p in lm])
            _ = self.smoother.smooth(all_pts)
        else:
            hand_tracking_lost = person_detected

        # Safe movement zones: lower frame area is usually writing/keyboard activity.
        in_writing_zone = False
        if wrist_points:
            avg_wrist_y = sum(wy for _, wy in wrist_points) / len(wrist_points)
            in_writing_zone = avg_wrist_y > (0.56 * h)

        rapid_repetitive_movement = self.motion_analyzer.update(wrist_points, now_ts, w, h)
        flags = self.gesture_engine.update(
            wrist_points=wrist_points,
            finger_count=finger_count,
            person_detected=person_detected,
            face_landmarks=face_landmarks,
            eye_gaze=eye_gaze,
            head_pose=head_pose,
            frame_w=w,
            frame_h=h,
            now_ts=now_ts,
        )
        flags["multiple_hands"] = hand_count >= 2
        flags["rapid_repetitive_movement"] = rapid_repetitive_movement
        flags["hand_tracking_lost"] = hand_tracking_lost
        flags["unknown_gesture"] = unknown_gesture
        flags["suspicious_finger_gesture"] = flags.get("finger_signaling", False) or flags.get("suspicious_pointing", False)

        # Suspicion score with decay + event accumulation.
        self.suspicion_score *= 0.94
        if flags.get("finger_signaling"):
            self.suspicion_score += 0.50
            self.event_history.append((now_ts, "finger_signaling"))
        if flags.get("suspicious_pointing") and not in_writing_zone:
            self.suspicion_score += 0.30
            self.event_history.append((now_ts, "suspicious_pointing"))
        if flags.get("hand_toward_ear_repeated"):
            self.suspicion_score += 0.55
            self.event_history.append((now_ts, "hand_toward_ear_repeated"))
        if flags.get("hand_covering_mouth"):
            self.suspicion_score += 0.25
            self.event_history.append((now_ts, "hand_covering_mouth"))
        if flags.get("rapid_repetitive_movement") and not in_writing_zone:
            self.suspicion_score += 0.25
            self.event_history.append((now_ts, "rapid_repetitive_movement"))

        # Suppress score for natural exam context.
        normal_focus = eye_gaze == "Center" and head_pose in ("Straight", "Down", "Down-Left", "Down-Right")
        if in_writing_zone and normal_focus:
            self.suspicion_score *= 0.85

        # Keep score bounded.
        self.suspicion_score = float(np.clip(self.suspicion_score, 0.0, 6.0))

        # Rolling confidence averaging and low-light tolerance.
        inst_conf = min(0.99, 0.18 + 0.14 * self.suspicion_score)
        if low_light:
            inst_conf *= 0.85
        self.conf_history.append(inst_conf)
        avg_conf = float(sum(self.conf_history) / max(len(self.conf_history), 1))

        # Event timeline validation.
        while self.event_history and (now_ts - self.event_history[0][0]) > 12.0:
            self.event_history.popleft()
        repeated_events = len(self.event_history) >= 6
        distinct_events = len({ev for _, ev in self.event_history}) >= 2
        confidence_stable = len(self.conf_history) >= 30 and avg_conf >= 0.55

        strong_combo = (
            (flags.get("finger_signaling", False) and flags.get("suspicious_pointing", False))
            or (flags.get("hand_toward_ear_repeated", False) and flags.get("hand_covering_mouth", False))
        )
        flags["possible_cheating_gesture"] = strong_combo and repeated_events and confidence_stable

        # Stage model: Monitoring -> Potentially Suspicious -> Warning -> Confirmed.
        if self.suspicion_score < 1.2:
            stage = "Monitoring"
        elif self.suspicion_score < 2.2:
            stage = "Potentially Suspicious"
        elif self.suspicion_score < 3.4:
            stage = "Warning"
        else:
            stage = "Confirmed Suspicious Activity"

        validation_passed = repeated_events and confidence_stable and (strong_combo or distinct_events)
        status_text, severity_state = adapt_hand_status(flags, avg_conf)
        if stage in ("Potentially Suspicious", "Warning", "Confirmed Suspicious Activity"):
            status_text = stage
            severity_state = stage

        return {
            **flags,
            "hands_visible": hand_count > 0,
            "left_hand_visible": hand_count >= 1,
            "right_hand_visible": hand_count >= 2,
            "hand_count": hand_count,
            "finger_count": finger_count,
            "motion_activity_score": min(100, int(self.motion_analyzer.motion_events.count() * 10)),
            "suspicious_confidence": round(float(avg_conf), 2),
            "instant_confidence": round(float(inst_conf), 2),
            "suspicion_score": round(float(self.suspicion_score), 2),
            "repeated_event_score": len(self.event_history),
            "confidence_stable": confidence_stable,
            "validation_passed": validation_passed,
            "event_timeline_ready": repeated_events,
            "in_writing_zone": in_writing_zone,
            "hand_activity_status": status_text,
            "hand_state_level": severity_state,
            "gesture_state": status_text,
            "low_light_hint": low_light,
            "wrist_points": [(int(x), int(y)) for x, y in wrist_points],
        }
