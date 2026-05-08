import math

from .motion_history_buffer import MotionHistoryBuffer


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class MovementPatternAnalyzer:
    def __init__(self):
        self.prev_center: tuple[float, float] | None = None
        self.motion_events = MotionHistoryBuffer(maxlen=180)

    def update(self, wrist_points: list[tuple[float, float]], now_ts: float, frame_w: int, frame_h: int) -> bool:
        if not wrist_points:
            self.prev_center = None
            self.motion_events.prune(now_ts, 6.0)
            return self.motion_events.count() >= 8

        cx = sum(p[0] for p in wrist_points) / len(wrist_points)
        cy = sum(p[1] for p in wrist_points) / len(wrist_points)
        cur = (cx, cy)
        if self.prev_center is not None:
            disp = _dist(cur, self.prev_center) / max(min(frame_w, frame_h), 1)
            if disp > 0.03:
                self.motion_events.push(now_ts)
        self.prev_center = cur
        self.motion_events.prune(now_ts, 6.0)
        return self.motion_events.count() >= 8
