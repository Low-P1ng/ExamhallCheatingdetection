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


def count_raised_fingers(hand_landmarks) -> int:
    lm = hand_landmarks.landmark
    up = [
        lm[INDEX_TIP].y < lm[INDEX_PIP].y,
        lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y,
        lm[RING_TIP].y < lm[RING_PIP].y,
        lm[PINKY_TIP].y < lm[PINKY_PIP].y,
        lm[THUMB_TIP].y < lm[THUMB_IP].y,
    ]
    return int(sum(up))


def classify_suspicious_gesture(finger_count: int) -> dict[str, bool]:
    # Lenient baseline: single-finger pointing is handled by temporal checks,
    # and two-finger signaling is the primary explicit gesture signal.
    return {
        "finger_signaling": finger_count == 2,
        "suspicious_pointing": finger_count == 1,
        "unknown_gesture": False,
    }
