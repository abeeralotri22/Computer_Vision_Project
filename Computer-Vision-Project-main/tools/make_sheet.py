import argparse
import json
import random
import string
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.io_utils import imwrite

WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "EDGE", "BLUR", "MATCH"]
DIRS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def make_grid(size, words, seed):
    rng = random.Random(seed)
    grid = [[None] * size for _ in range(size)]
    for word in sorted(words, key=len, reverse=True):
        options = []
        for r in range(size):
            for c in range(size):
                for dr, dc in DIRS:
                    cells = [(r + i * dr, c + i * dc) for i in range(len(word))]
                    if all(0 <= y < size and 0 <= x < size and grid[y][x] in (None, ch)
                           for (y, x), ch in zip(cells, word)):
                        options.append(cells)
        if not options:
            raise ValueError(f"Cannot place {word} in a {size}x{size} grid")
        for (y, x), ch in zip(rng.choice(options), word):
            grid[y][x] = ch
    return ["".join(ch or rng.choice(string.ascii_uppercase) for ch in row) for row in grid]


def put_centered(page, text, cx, cy, scale, thick):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), _ = cv2.getTextSize(text, font, scale, thick)
    cv2.putText(page, text, (int(cx - w / 2), int(cy + h / 2)), font, scale, 0, thick, cv2.LINE_AA)


def render(grid, words, cell=80):
    n = len(grid)
    side, margin, top = n * cell, 100, 180
    height = top + side + 100 + 60 * ((len(words) + 1) // 2)
    page = np.full((height, side + 2 * margin), 255, np.uint8)
    put_centered(page, "WORD SEARCH", page.shape[1] / 2, 90, 2.0, 4)
    cv2.rectangle(page, (margin, top), (margin + side, top + side), 0, 5)
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            put_centered(page, ch, margin + (c + .5) * cell, top + (r + .5) * cell, 1.5, 3)
    for i, word in enumerate(words):
        put_centered(page, word, page.shape[1] * (0.3 + 0.4 * (i % 2)),
                     top + side + 70 + 60 * (i // 2), 1.1, 2)
    return page


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=12, choices=range(8, 17))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="sheets")
    a = p.parse_args()
    grid = make_grid(a.size, WORDS, a.seed)
    out = Path(a.out)
    imwrite(out / f"sheet_{a.size}_{a.seed}.png", render(grid, WORDS))
    (out / "words.txt").write_text("\n".join(WORDS) + "\n", encoding="utf-8")
    (out / f"sheet_{a.size}_{a.seed}.json").write_text(json.dumps(grid, indent=1), encoding="utf-8")
    print("done:", out)


if __name__ == "__main__":
    main()
