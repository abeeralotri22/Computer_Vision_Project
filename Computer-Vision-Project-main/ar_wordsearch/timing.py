import time
from collections import defaultdict, deque
from contextlib import contextmanager
from statistics import median


class StageTimer:
    def __init__(self, window=60):
        self._times = defaultdict(lambda: deque(maxlen=window))

    @contextmanager
    def stage(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - start)

    def add(self, name, seconds):
        self._times[name].append(seconds)

    def ms(self, name):
        values = self._times.get(name)
        return 1000 * median(values) if values else 0.0

    def fps(self, name="frame"):
        ms = self.ms(name)
        return 1000 / ms if ms else 0.0

    def names(self):
        return list(self._times)
