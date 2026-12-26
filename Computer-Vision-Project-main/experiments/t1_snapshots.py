import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ar_wordsearch.app import process
from ar_wordsearch.io_utils import imread
from ar_wordsearch.reader import classify, extract_letter, rotate_index
from ar_wordsearch.search import load_words, solve
from ar_wordsearch.similar_letters import refine
from ar_wordsearch.timing import StageTimer


def read_and_solve(grid, words):
    best = None
    for turns in range(4):
        cands = [[None] * grid.cols for _ in range(grid.rows)]
        for r in range(grid.rows):
            for c in range(grid.cols):
                mask = extract_letter(np.ascontiguousarray(np.rot90(grid.cell(r, c), turns)))
                rr, cc = rotate_index(r, c, grid.rows, turns)
                cands[rr][cc] = refine(mask, classify(mask))
        results = solve(cands, words)
        key = (sum(m.found and not m.doubtful for m in results), sum(m.found for m in results),
               sum(cell[0][1] for row in cands for cell in row))
        if best is None or key > best[0]:
            best = (key, cands, results)
    return best[1], best[2]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--snapshots", default="snapshots")
    p.add_argument("--truth", required=True, help="json list of the rows printed on the sheet")
    p.add_argument("--words", required=True)
    a = p.parse_args()
    truth = json.loads(Path(a.truth).read_text(encoding="utf-8"))
    words = load_words(a.words)
    files = sorted(f for f in Path(a.snapshots).glob("*.png") if not f.stem.endswith("_ar"))
    if not files:
        sys.exit("no snapshots found (press s while the app is running)")

    rows, errors = [], []
    for name in ["none", "gaussian", "median", "bilateral"]:
        for f in files:
            timer = StageTimer()
            grid = process(imread(f), timer, name)["grid"]
            if grid is None or (grid.rows, grid.cols) != (len(truth), len(truth[0])):
                rows.append([name, f.name, "no grid", "", ""])
                continue
            cands, results = read_and_solve(grid, words)
            wrong = [[name, f.name, r, c, ch, cands[r][c][0][0], round(cands[r][c][0][1], 2)]
                     for r, row in enumerate(truth) for c, ch in enumerate(row)
                     if cands[r][c][0][0] != ch]
            errors += wrong
            accuracy = 1 - len(wrong) / (grid.rows * grid.cols)
            rows.append([name, f.name, round(accuracy, 3), sum(m.found for m in results),
                         round(timer.ms("denoise"), 2)])

    out = ROOT / "results" / "snapshots"
    out.mkdir(parents=True, exist_ok=True)
    for file, header, data in [
            ("accuracy.csv", ["filter", "image", "accuracy", "words_found", "filter_ms"], rows),
            ("errors.csv", ["filter", "image", "row", "col", "true", "read", "score"], errors)]:
        with open(out / file, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([header] + data)
    for row in rows:
        print(*row, sep="  ")
    print("top confusions (true, read):", Counter((e[4], e[5]) for e in errors).most_common(8))


if __name__ == "__main__":
    main()
