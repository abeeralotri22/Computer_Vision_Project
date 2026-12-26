"""T1: effect of each denoising filter on letter reading (synthetic damage)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from ar_wordsearch import grid as gridmod
from ar_wordsearch import preprocess as pp
from ar_wordsearch.io_utils import imread
from ar_wordsearch.search import load_words
from t1_filters import gaussian_noise, salt_pepper, uneven_light
from t1_snapshots import read_and_solve


def main():
    rng = np.random.default_rng(0)
    page = pp.to_gray(imread(ROOT / "sheets" / "sheet_12_1.png"))
    truth = json.loads((ROOT / "sheets" / "sheet_12_1.json").read_text(encoding="utf-8"))
    words = load_words(ROOT / "sheets" / "words.txt")
    cases = {
        "clean": page,
        "gaussian_noise": gaussian_noise(page, rng, 40),
        "salt_pepper": salt_pepper(page, rng, 0.05),
        "motion_blur_15": pp.motion_blur(page, 15, 30),
        "uneven_light+noise": gaussian_noise(uneven_light(page), rng, 20),
    }
    rows = [["case", "filter", "accuracy"]]
    for case, bad in cases.items():
        for name in ["none", "gaussian", "median", "bilateral"]:
            gray = pp.denoise(bad, name)
            small, scale = pp.downscale(gray)
            grid = gridmod.detect(gray, pp.binarize(small, c=5), scale)
            if grid is None or (grid.rows, grid.cols) != (len(truth), len(truth[0])):
                rows.append([case, name, "no grid"])
                continue
            cands, _ = read_and_solve(grid, words)
            right = sum(cands[r][c][0][0] == ch
                        for r, row in enumerate(truth) for c, ch in enumerate(row))
            rows.append([case, name, round(right / (grid.rows * grid.cols), 3)])

    out = ROOT / "results" / "t1"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "reading.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    for row in rows:
        print(*row, sep="  ")


if __name__ == "__main__":
    main()
