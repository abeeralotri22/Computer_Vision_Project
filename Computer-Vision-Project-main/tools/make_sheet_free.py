"""ورقة B2: كلمات تنعطف (مسار حر بجيران ثمانية دون تكرار خلية) + الإجابة الصحيحة.
    python tools/make_sheet_free.py --size 12 --seed 1
"""
import argparse
import json
import random
import string
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_sheet import WORDS, render
from ar_wordsearch.freepath import NEIGHBORS, turns
from ar_wordsearch.io_utils import imwrite


def random_path(word, grid, rng, min_turns, tries=3000):
    size = len(grid)
    for _ in range(tries):
        r, c = rng.randrange(size), rng.randrange(size)
        path = [(r, c)]
        while len(path) < len(word):
            options = [(r + dr, c + dc) for dr, dc in NEIGHBORS
                       if 0 <= r + dr < size and 0 <= c + dc < size and (r + dr, c + dc) not in path]
            if not options:
                break
            r, c = rng.choice(options)
            path.append((r, c))
        if (len(path) == len(word) and turns(path) >= min_turns
                and all(grid[y][x] in (None, ch) for (y, x), ch in zip(path, word))):
            return path
    raise ValueError(f"Cannot place {word}")


def make_grid_free(size, words, seed, curved=0.7):
    rng = random.Random(seed)
    grid = [[None] * size for _ in range(size)]
    paths = {}
    for word in sorted(words, key=len, reverse=True):
        path = random_path(word, grid, rng, 2 if rng.random() < curved else 0)
        for (y, x), ch in zip(path, word):
            grid[y][x] = ch
        paths[word] = path
    rows = ["".join(ch or rng.choice(string.ascii_uppercase) for ch in row) for row in grid]
    return rows, paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=12, choices=range(8, 17))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="sheets")
    a = p.parse_args()
    grid, paths = make_grid_free(a.size, WORDS, a.seed)
    out = Path(a.out)
    imwrite(out / f"sheet_free_{a.size}_{a.seed}.png", render(grid, WORDS))
    data = {"grid": grid, "paths": {w: [list(c) for c in p] for w, p in paths.items()}}
    (out / f"sheet_free_{a.size}_{a.seed}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print("done:", out)


if __name__ == "__main__":
    main()
