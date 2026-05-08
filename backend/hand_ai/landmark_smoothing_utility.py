class LandmarkSmoothingUtility:
    def __init__(self, alpha: float = 0.35):
        self.alpha = float(alpha)
        self._last_points: list[tuple[float, float]] | None = None

    def smooth(self, points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if not points:
            self._last_points = None
            return []
        if self._last_points is None or len(self._last_points) != len(points):
            self._last_points = points[:]
            return points
        out: list[tuple[float, float]] = []
        for (x, y), (lx, ly) in zip(points, self._last_points):
            sx = lx + self.alpha * (x - lx)
            sy = ly + self.alpha * (y - ly)
            out.append((sx, sy))
        self._last_points = out[:]
        return out
