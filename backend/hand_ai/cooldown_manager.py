class CooldownManager:
    def __init__(self):
        self._last_ts: dict[str, float] = {}

    def ready(self, key: str, now_ts: float, cooldown_sec: float) -> bool:
        if now_ts - self._last_ts.get(key, 0.0) < cooldown_sec:
            return False
        self._last_ts[key] = now_ts
        return True
