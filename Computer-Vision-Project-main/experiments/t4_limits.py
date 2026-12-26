import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from ar_wordsearch.limits import cell_px
from synth import Camera, locked


def trial(**pose):
    pipeline = locked(Camera(), **pose)
    found = sum(m.found and not m.doubtful for m in pipeline.results)
    size = round(cell_px(pipeline.grid), 1) if pipeline.grid is not None else ""
    return pipeline.state, size, found


def main():
    rows = [("tilt", t, *trial(tilt=t)) for t in range(0, 76, 5)]
    rows += [("scale", s / 10, *trial(scale=s / 10)) for s in range(10, 2, -1)]
    out = ROOT / "results" / "t4" / "synthetic_limits.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "value", "state", "cell_px", "words_found"])
        w.writerows(rows)
    print(out.read_text())


if __name__ == "__main__":
    main()
