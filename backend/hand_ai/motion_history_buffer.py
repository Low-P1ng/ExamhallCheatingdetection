from collections import deque


class MotionHistoryBuffer:
    def __init__(self, maxlen: int = 120):
        self._buf = deque(maxlen=maxlen)

    def push(self, ts: float):
        self._buf.append(ts)

    def prune(self, now_ts: float, window_sec: float):
        while self._buf and now_ts - self._buf[0] > window_sec:
            self._buf.popleft()

    def count(self) -> int:
        return len(self._buf)
