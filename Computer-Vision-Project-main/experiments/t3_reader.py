import csv
import json
import string
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ar_wordsearch.app import process
from ar_wordsearch.io_utils import imread
from ar_wordsearch.preprocess import motion_blur
from ar_wordsearch.search import load_words, solve_grid
from ar_wordsearch.timing import StageTimer

VARIANTS = {
    "clean": lambda im: im,
    "half_size": lambda im: cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
    "motion_blur": lambda im: motion_blur(im, 7, 30),
    "dim": lambda im: (im * 0.35 + 20).astype(np.uint8),
}


def main():
    truth = json.loads((ROOT / "data" / "ground_truth.json").read_text())
    words = load_words(ROOT / "words.txt")
    abc = string.ascii_uppercase + "?"
    matrix = np.zeros((27, 27), int)
    errors = []
    for name, rows in truth.items():
        image = imread(ROOT / "data" / name)
        for variant, fn in VARIANTS.items():
            grid = process(fn(image), StageTimer(), "gaussian")["grid"]
            if grid is None or grid.rows != len(rows):
                print(f"{name:<15}{variant:<13}NO GRID")
                continue
            _, cands, results = solve_grid(grid, words)
            ok = 0
            for r, row in enumerate(rows):
                for c, ch in enumerate(row):
                    top = cands[r][c]
                    matrix[abc.index(ch), abc.index(top[0][0])] += 1
                    ok += top[0][0] == ch
                    if top[0][0] != ch:
                        errors.append([name, variant, r, c, ch] + [f"{a}:{b:.2f}" for a, b in top])
            found = [m.word for m in results if m.found]
            print(f"{name:<15}{variant:<13}accuracy={ok / len(rows) ** 2:.3f}  "
                  f"words={len(found)}/{len(words)}  false ROBOT={'ROBOT' in found}")
    out = ROOT / "results" / "t3"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "confusion.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred", *abc])
        w.writerows([[abc[i], *matrix[i]] for i in range(27)])
    with open(out / "errors.csv", "w", newline="") as f:
        csv.writer(f).writerows([["image", "variant", "row", "col", "true", "top1", "top2", "top3"], *errors])
    pairs = [(matrix[i, j], abc[i], abc[j]) for i in range(27) for j in range(27) if i != j and matrix[i, j]]
    print("errors:", len(errors), "top confusions (count,true,pred):",
          [(int(n), a, b) for n, a, b in sorted(pairs, reverse=True)[:8]])


if __name__ == "__main__":
    main()
