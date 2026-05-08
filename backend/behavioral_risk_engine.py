from __future__ import annotations

import time
from collections import deque


class BehavioralRiskScoreEngine:
    def __init__(self):
        self.integrity_score = 96.0
        self.risk_score = 4.0
        self.suspicion_probability = 0.06
        self._prev_risk_score = self.risk_score
        self._risk_ema = self.risk_score
        self._stable_high_frames = 0
        self._stable_low_frames = 0
        self._risk_level_latched = "Safe"
        self.event_timeline = deque(maxlen=600)
        self.factor_history = deque(maxlen=240)
        self.session_started_at = time.time()

    def _risk_level(self, score: float) -> str:
        if score < 20:
            return "Safe"
        if score < 35:
            return "Low Risk"
        if score < 55:
            return "Medium Risk"
        if score < 75:
            return "High Risk"
        return "Critical"

    def update(self, *, ts: float, factors: dict[str, float], confidence: float) -> dict:
        # Normalize and cap factors to keep scoring robust.
        normalized = {k: max(0.0, min(1.0, float(v))) for k, v in factors.items()}

        weighted = (
            normalized.get("eye_gaze_away", 0.0) * 0.13
            + normalized.get("face_direction_away", 0.0) * 0.10
            + normalized.get("hand_suspicious", 0.0) * 0.22
            + normalized.get("multiple_person", 0.0) * 0.20
            + normalized.get("object_risk", 0.0) * 0.22
            + normalized.get("attention_loss", 0.0) * 0.08
            + normalized.get("pose_instability", 0.0) * 0.05
        )

        conf = max(0.25, min(1.0, float(confidence)))

        # Temporal accumulation with adaptive decay.
        decay = 0.94 if weighted < 0.18 else 0.975
        self.risk_score *= decay
        self.risk_score += weighted * (16.0 * conf)

        # Repeated suspicious patterns should contribute more than isolated spikes.
        high_signal_count = sum(1 for _, v in normalized.items() if v >= 0.65)
        if high_signal_count >= 2:
            self.risk_score += min(6.0, 1.2 * high_signal_count)
        if high_signal_count >= 4:
            self.risk_score += 4.0

        self.risk_score = max(0.0, min(100.0, self.risk_score))
        self._risk_ema = 0.82 * self._risk_ema + 0.18 * self.risk_score
        stable_risk = 0.55 * self.risk_score + 0.45 * self._risk_ema

        # Hysteresis to prevent risk-level flicker.
        instantaneous_level = self._risk_level(stable_risk)
        if instantaneous_level in ("High Risk", "Critical"):
            self._stable_high_frames += 1
            self._stable_low_frames = 0
        elif instantaneous_level in ("Safe", "Low Risk"):
            self._stable_low_frames += 1
            self._stable_high_frames = 0
        else:
            self._stable_high_frames = max(0, self._stable_high_frames - 1)
            self._stable_low_frames = max(0, self._stable_low_frames - 1)

        if self._stable_high_frames >= 4:
            self._risk_level_latched = instantaneous_level
        elif self._stable_low_frames >= 6:
            self._risk_level_latched = instantaneous_level
        level = self._risk_level_latched

        self.suspicion_probability = max(0.0, min(1.0, stable_risk / 100.0))
        self.integrity_score = max(0.0, min(100.0, 100.0 - stable_risk))
        trend_delta = stable_risk - self._prev_risk_score
        self._prev_risk_score = stable_risk

        active_factors = {k: v for k, v in normalized.items() if v > 0.01}
        self.factor_history.append({"ts": ts, "factors": active_factors, "risk": stable_risk})

        color = "green" if level in ("Safe", "Low Risk") else "yellow" if level == "Medium Risk" else "red"
        if active_factors:
            top_reason = sorted(active_factors.items(), key=lambda kv: kv[1], reverse=True)[0][0]
            self.event_timeline.append({
                "timestamp": ts,
                "risk_score": round(stable_risk, 1),
                "level": level,
                "color": color,
                "reason": top_reason,
                "confidence": round(conf, 2),
            })

        reasons = sorted(active_factors.items(), key=lambda kv: kv[1], reverse=True)[:4]
        explanation_lines = [f"Risk increased due to {k.replace('_', ' ')} ({v:.2f})" for k, v in reasons]

        return {
            "integrity_score": round(self.integrity_score, 1),
            "risk_score": round(stable_risk, 1),
            "suspicion_probability": round(self.suspicion_probability, 3),
            "risk_level": level,
            "confidence": round(conf, 2),
            "risk_trend": round(trend_delta, 2),
            "explanations": explanation_lines,
            "active_factors": active_factors,
            "timeline": list(self.event_timeline)[-120:],
        }

    def build_session_report(self, *, current_payload: dict, alerts: list[dict]) -> dict:
        duration_sec = max(1, int(time.time() - self.session_started_at))
        red = sum(1 for a in alerts if a.get("type") == "red")
        yellow = sum(1 for a in alerts if a.get("type") == "yellow")
        return {
            "generated_at": time.time(),
            "session_started_at": self.session_started_at,
            "session_duration_sec": duration_sec,
            "candidate_summary": "Single active candidate stream",
            "integrity_score": current_payload.get("integrity_score", self.integrity_score),
            "risk_level": current_payload.get("risk_level", self._risk_level(self.risk_score)),
            "suspicion_probability": current_payload.get("suspicion_probability", self.suspicion_probability),
            "malpractice_incidents": {"red": red, "yellow": yellow, "total": red + yellow},
            "behavior_timeline": list(self.event_timeline)[-200:],
            "ai_behavior_summary": (
                f"Session monitored for {duration_sec}s. "
                f"Risk level stayed mostly {self._risk_level(self.risk_score)} "
                f"with {red} critical and {yellow} warning alerts."
            ),
        }
