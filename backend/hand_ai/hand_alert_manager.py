from .cooldown_manager import CooldownManager


class HandAlertManager:
    def __init__(self):
        self.cooldowns = CooldownManager()

    def build_alerts(
        self,
        *,
        flags: dict[str, bool],
        confidence: float,
        stage: str,
        validation_passed: bool,
        event_timeline_ready: bool,
        confidence_stable: bool,
        now_ts: float,
        wall_ts: float,
        alert_id_start: int,
        session_ref: str,
        save_proof_cb,
        frame,
    ) -> tuple[list[dict], int]:
        alerts: list[dict] = []
        alert_id = alert_id_start
        has_signal = bool(flags.get("finger_signaling", False))
        if stage == "Monitoring":
            return alerts, alert_id
        if has_signal:
            if confidence < 0.74 or not event_timeline_ready:
                return alerts, alert_id
        elif confidence < 0.82 or not validation_passed or not event_timeline_ready or not confidence_stable:
            return alerts, alert_id

        rules = [
            ("possible_cheating_gesture", "red", "Possible Cheating Gesture", 4.0),
            ("hand_toward_ear_repeated", "red", "Hand Near Ear Repeatedly", 4.0),
            ("suspicious_pointing", "yellow", "Suspicious Pointing Gesture", 4.0),
            ("multiple_hands", "yellow", "Multiple Hands Detected", 4.0),
            ("rapid_repetitive_movement", "yellow", "Rapid Repetitive Hand Motion", 4.0),
        ]
        for key, severity, label, cooldown_sec in rules:
            if not flags.get(key, False):
                continue
            if not self.cooldowns.ready(f"hand_{key}", now_ts, cooldown_sec):
                continue
            alert_id += 1
            proof_url = save_proof_cb(frame, f"hand_{key}", wall_ts) if severity == "red" else None
            alerts.append({
                "id": alert_id,
                "type": severity,
                "severity": severity,
                "message": f"{label} (conf {confidence:.2f})",
                "timestamp": wall_ts,
                "confidence": round(confidence, 2),
                "session_ref": session_ref,
                "detection_duration_sec": round(cooldown_sec, 1),
                "hand_side": "both_or_unknown",
                "proof_url": proof_url,
            })
        return alerts, alert_id
