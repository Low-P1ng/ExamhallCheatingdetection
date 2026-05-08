def adapt_hand_status(flags: dict[str, bool], confidence: float) -> tuple[str, str]:
    # Return (status_label, severity_state)
    if confidence >= 0.9:
        return ("Confirmed Suspicious Activity", "Confirmed Suspicious Activity")
    if flags.get("finger_signaling") or flags.get("suspicious_pointing"):
        return ("Potentially Suspicious", "Potentially Suspicious")
    if flags.get("hand_toward_ear_repeated"):
        return ("Warning", "Warning")
    if flags.get("hand_covering_mouth"):
        return ("Monitoring: possible concealment behavior", "Monitoring")
    return ("Monitoring", "Monitoring")
