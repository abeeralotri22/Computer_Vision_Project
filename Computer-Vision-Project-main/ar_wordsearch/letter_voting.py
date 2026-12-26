from collections import defaultdict

import numpy as np

PASSES = 3
MIN_SCORE = 0.60


class VoteBoard:
    def __init__(self, rows, cols):
        self.reads = np.zeros((rows, cols), int)
        self._totals = [[defaultdict(float) for _ in range(cols)] for _ in range(rows)]

    def add(self, r, c, top):
        if top[0][0] == "?" or top[0][1] < MIN_SCORE:
            return False
        self.reads[r, c] += 1
        for letter, score in top:
            self._totals[r][c][letter] += score
        return True

    def cell(self, r, c):
        if not self.reads[r, c]:
            return [("?", 0.0)]
        ranked = sorted(self._totals[r][c].items(), key=lambda t: -t[1])[:3]
        return [(letter, total / self.reads[r, c]) for letter, total in ranked]

    def candidates(self):
        rows, cols = self.reads.shape
        return [[self.cell(r, c) for c in range(cols)] for r in range(rows)]

    def letters(self):
        return tuple("".join(cell[0][0] for cell in row) for row in self.candidates())
