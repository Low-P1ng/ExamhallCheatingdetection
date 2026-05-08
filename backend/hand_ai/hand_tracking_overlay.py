from .suspicious_gesture_classifier import WRIST


class HandTrackingOverlay:
    def draw(self, frame, hands_results, mp_hands, hand_state: dict):
        if not hands_results.multi_hand_landmarks:
            return
        h, w = frame.shape[:2]
        suspicious = hand_state.get("possible_cheating_gesture", False)
        line_color = (0, 60, 255) if suspicious else (255, 255, 0)
        dot_color = (0, 80, 255) if suspicious else (255, 80, 180)
        box_color_1 = (0, 40, 255) if suspicious else (255, 0, 180)
        box_color_2 = (0, 170, 255) if suspicious else (0, 255, 255)

        for one_hand in hands_results.multi_hand_landmarks:
            pts = []
            for lm_one in one_hand.landmark:
                px, py = int(lm_one.x * w), int(lm_one.y * h)
                pts.append((px, py))
            if not pts:
                continue
            for c0, c1 in mp_hands.HAND_CONNECTIONS:
                p0 = pts[c0]
                p1 = pts[c1]
                import cv2
                cv2.line(frame, p0, p1, line_color, 2)
            import cv2
            for p in pts:
                cv2.circle(frame, p, 2, dot_color, -1)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x1, y1 = max(min(xs) - 10, 0), max(min(ys) - 10, 0)
            x2, y2 = min(max(xs) + 10, w - 1), min(max(ys) + 10, h - 1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color_1, 1)
            cv2.rectangle(frame, (max(x1 - 2, 0), max(y1 - 2, 0)), (min(x2 + 2, w - 1), min(y2 + 2, h - 1)), box_color_2, 1)
            wx, wy = pts[WRIST]
            cv2.putText(
                frame,
                f"{hand_state.get('gesture_state', 'hand')} {hand_state.get('suspicious_confidence', 0.0):.2f}",
                (wx + 6, max(14, wy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                box_color_2,
                1,
            )
