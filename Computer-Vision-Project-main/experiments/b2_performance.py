"""B2: زمن البحث بالمسار الحر على شبكات 8..16 وعشر كلمات (الحد: frame واحد = 66ms عند 15 FPS).
    python experiments/b2_performance.py   ->  results/b2/performance.csv
"""
import csv
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from ar_wordsearch.freepath import MAX_NODES, search, solve_free
from make_sheet import WORDS
from make_sheet_free import make_grid_free

TEN = WORDS + ["ROBOT", "MATRIX"]
FRAME_MS = 1000 / 15


def candidates(grid, uncertain, rng):
    """مصفوفة مرشحين: نسبة uncertain من الخلايا فيها بديلان متقاربان (يفعّل البحث المتسامح)."""
    out = []
    for row in grid:
        cells = []
        for ch in row:
            if rng.random() < uncertain:
                cells.append([(ch, 0.78), (rng.choice("ABCDEGKORSTX"), 0.74), ("#", 0.4)])
            else:
                cells.append([(ch, 0.95), ("#", 0.5)])
        out.append(cells)
    return out


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t) * 1000


def main():
    rows, rng = [], random.Random(0)
    for size in (8, 10, 12, 14, 16):
        for uncertain in (0.0, 0.10):
            times, found = [], []
            for seed in range(1, 11):
                grid, _ = make_grid_free(size, TEN, seed)
                result, ms = timed(lambda: solve_free(candidates(grid, uncertain, rng), TEN))
                times.append(ms)
                found.append(sum(m.found for m in result))
            rows.append([f"{size}x{size}", f"{int(uncertain * 100)}% uncertain cells", len(TEN),
                         round(statistics.median(times), 1), round(max(times), 1),
                         round(statistics.mean(found), 1), "yes" if max(times) < FRAME_MS else "NO"])
    # أسوأ حالة مصطنعة: شبكة بحرف واحد وكلمة من الحرف نفسه (كل المسارات صالحة)
    cands = [[[("A", 0.95), ("#", 0.5)] for _ in range(16)] for _ in range(16)]
    (hits, cut), ms = timed(lambda: search(cands, ["AAAAAAAAAA"], 0))
    rows.append(["16x16", "adversarial (all letters A)", 1, round(ms, 1), round(ms, 1),
                 f"cut={cut} after {MAX_NODES} nodes", "yes" if ms < FRAME_MS else "NO"])
    header = ["grid", "case", "words", "median_ms", "max_ms", "words_found", f"within_{FRAME_MS:.0f}ms"]
    out = ROOT / "results" / "b2"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "performance.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + rows)
    for r in [header] + rows:
        print(" | ".join(map(str, r)))


if __name__ == "__main__":
    main()
