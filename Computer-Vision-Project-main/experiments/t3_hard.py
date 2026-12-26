"""T3: confusion matrix of the app's reader (with similar-letter features) on degraded sheets."""
import csv
import string
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from ar_wordsearch.app import process
from ar_wordsearch.preprocess import motion_blur
from ar_wordsearch.recognizers import latin
from ar_wordsearch.timing import StageTimer
from make_sheet import WORDS, make_grid, render


def damage(page, scale, blur, noise, rng):
    img = cv2.resize(page, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if blur:
        img = motion_blur(img, blur, 30)
    img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def main():
    rng = np.random.default_rng(0)
    abc = string.ascii_uppercase
    matrix = np.zeros((26, 27), int)
    for seed in range(1, 7):
        truth = make_grid(12, WORDS, seed)
        page = render(truth, WORDS)
        for scale, blur, noise in [(0.6, 0, 5), (0.4, 0, 8), (0.6, 7, 5), (0.6, 11, 8), (0.35, 5, 8)]:
            grid = process(damage(page, scale, blur, noise, rng), StageTimer(), "gaussian")["grid"]
            if grid is None or (grid.rows, grid.cols) != (12, 12):
                continue
            for r in range(12):
                for c in range(12):
                    read = latin(grid.cell(r, c))[0][0]
                    matrix[abc.index(truth[r][c]), abc.index(read) if read in abc else 26] += 1
    out = ROOT / "results" / "t3"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "confusion_hard.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\read", *abc, "?"])
        w.writerows([[abc[i], *matrix[i]] for i in range(26)])

    cell = 28
    img = np.full((cell * 27, cell * 28), 255, np.uint8)
    for j, ch in enumerate(abc + "?"):
        cv2.putText(img, ch, ((j + 1) * cell + 8, 20), 0, 0.6, 0, 2)
    for i, ch in enumerate(abc):
        cv2.putText(img, ch, (8, (i + 1) * cell + 20), 0, 0.6, 0, 2)
        for j in range(27):
            x, y = (j + 1) * cell, (i + 1) * cell
            share = matrix[i, j] / max(1, matrix[i].sum())
            shade = int(255 - 255 * min(1.0, share if i == j else share * 5))
            cv2.rectangle(img, (x, y), (x + cell, y + cell), shade, -1)
            cv2.rectangle(img, (x, y), (x + cell, y + cell), 180, 1)
            if matrix[i, j]:
                cv2.putText(img, str(matrix[i, j]), (x + 2, y + 18), 0, 0.33,
                            255 if shade < 128 else 0, 1)
    cv2.imwrite(str(out / "confusion_hard.png"), img)

    total = matrix.sum()
    correct = sum(matrix[i, i] for i in range(26))
    pairs = Counter({(abc[i], (abc + "?")[j]): int(matrix[i, j])
                     for i in range(26) for j in range(27) if i != j and matrix[i, j]})
    print("cells:", total, "accuracy:", round(correct / total, 4), "errors:", total - correct)
    print("top confusions (true, read):", pairs.most_common(10))


if __name__ == "__main__":
    main()
