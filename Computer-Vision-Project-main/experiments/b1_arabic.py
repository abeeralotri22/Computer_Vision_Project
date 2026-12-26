"""B1: دقة قراءة الحروف العربية، Confusion Matrix، أصغر حجم خلية تبقى معه النقاط ظاهرة.
    python experiments/b1_arabic.py   ->  results/b1/*.csv
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from ar_wordsearch import arabic
from ar_wordsearch.arabic import DOT_COUNT, FAMILY_OF, LETTERS, cell_to_binary, dot_features, parts, read_cell
from ar_wordsearch.limits import cell_px
from ar_wordsearch.reader import _unit
from ar_wordsearch.timing import StageTimer
from ar_wordsearch.app import process
from make_sheet_ar import WORDS_AR, make_grid, render
from make_templates_ar import FONTS, build, glyph

OUT = ROOT / "results" / "b1"


def leave_one_font_out():
    """قوالب من 5 خطوط، واختبار على السادس (خط لم يُرَ). تقدير صادق للتعميم."""
    original, rows = arabic.load_templates, []
    for held in FONTS:
        bodies, letters, rel = build([f for f in FONTS if f != held])
        arabic.load_templates = lambda b=bodies, l=letters, r=rel: (
            _unit(b), l, {ch: float(v) for ch, v in zip(LETTERS, r)})
        wrong = [(ch, arabic.classify_binary(glyph(ch, held, 100))[0][0]) for ch in LETTERS]
        wrong = [(a, b) for a, b in wrong if a != b]
        rows.append([Path(held).name, 28 - len(wrong), " ".join(f"{a}->{b}" for a, b in wrong)])
    arabic.load_templates = original
    return rows


def frame_for(sheet, cell, rng, angle=5, blur=0.7, noise=3):
    f = cell / 80.0
    page = cv2.resize(sheet, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    h, w = page.shape
    canvas = np.full((720, 1280), 110, np.uint8)
    y0, x0 = max(0, (720 - h) // 2), max(0, (1280 - w) // 2)
    crop = page[:720, :1280]
    canvas[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    M = cv2.getRotationMatrix2D((640, 360), angle, 1.0)
    canvas = cv2.warpAffine(canvas, M, (1280, 720), borderValue=110)
    if blur:
        canvas = cv2.GaussianBlur(canvas, (0, 0), blur)
    canvas = np.clip(canvas + rng.normal(0, noise, canvas.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    cross = leave_one_font_out()
    print("leave-one-font-out (28 letters per held-out font):")
    for r in cross:
        print("  ", r[0], f"{r[1]}/28", r[2])

    abc = LETTERS + "?"
    confusion = np.zeros((29, 29), int)
    sweep, errors = [], []
    for size, seed in [(10, 1), (12, 2)]:
        grid = make_grid(size, WORDS_AR, seed)
        sheet = render(grid, WORDS_AR)
        for cell in (70, 56, 46, 38, 32, 27, 23, 19, 16, 13):
            frame = frame_for(sheet, cell, rng)
            g = process(frame, StageTimer(), "gaussian")["grid"]
            if g is None or g.rows != size:
                sweep.append([f"{size}x{size}", cell, "", "no grid", "", "", ""])
                continue
            ok = dotted = dot_ok = 0
            for r in range(size):
                for c in range(size):
                    truth = grid[r][c]
                    top = read_cell(g.cell(r, c))
                    pred = top[0][0]
                    ok += pred == truth
                    if DOT_COUNT.get(truth):
                        binary = cell_to_binary(g.cell(r, c))
                        body, dots = parts(binary) if binary is not None else (None, [])
                        seen = dot_features(body, dots)[0] if body is not None else 0
                        dotted += 1
                        dot_ok += seen == DOT_COUNT[truth]
                    if cell >= 32:                               # مصفوفة الالتباس من الأحجام المعقولة
                        confusion[abc.index(truth), abc.index(pred if pred in abc else "?")] += 1
                    if pred != truth:
                        cause = "different body family" if FAMILY_OF[truth] != FAMILY_OF.get(pred, "?") else (
                            "dots lost/merged" if DOT_COUNT.get(truth) and seen != DOT_COUNT[truth] else "dot position/count")
                        errors.append([f"{size}x{size}", cell, r, c, truth, pred, cause])
            sweep.append([f"{size}x{size}", cell, round(cell_px(g), 1), round(ok / size ** 2, 3),
                          round(dot_ok / max(1, dotted), 3), size ** 2 - ok, ""])
    header = ["grid", "target_cell_px", "measured_cell_px", "letter_accuracy", "dot_count_accuracy", "errors", ""]
    with open(OUT / "scale_sweep.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + sweep)
    with open(OUT / "confusion_ar.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred", *abc])
        w.writerows([[abc[i], *confusion[i]] for i in range(29)])
    with open(OUT / "errors.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["grid", "cell_px", "row", "col", "true", "pred", "cause"]] + errors)
    with open(OUT / "leave_one_font_out.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["held_out_font", "correct_of_28", "errors"]] + cross)

    print("\nscale sweep:")
    for r in sweep:
        print("  ", r[:6])
    pairs = sorted(((confusion[i, j], abc[i], abc[j]) for i in range(29) for j in range(29)
                    if i != j and confusion[i, j]), reverse=True)[:8]
    print("top confusions (count, true, pred):", [(int(n), a, b) for n, a, b in pairs])
    causes = {}
    for e in errors:
        causes[e[-1]] = causes.get(e[-1], 0) + 1
    print("error causes:", causes)
    eng = ROOT / "results" / "t3" / "confusion.csv"
    if eng.exists():
        rows = list(csv.reader(open(eng, encoding="utf-8")))[1:]
        m = np.array([[int(v) for v in r[1:]] for r in rows])
        print(f"English (T3) accuracy from its matrix: {np.trace(m) / m.sum():.3f}; Arabic (cells >= 32px): "
              f"{np.trace(confusion[:, :]) / max(1, confusion.sum()):.3f}")


if __name__ == "__main__":
    main()
