"""ورقة B1: شبكة حروف عربية منفصلة (28 حرفا) + ملف كلمات UTF-8 + الإجابة الصحيحة.
    python tools/make_sheet_ar.py --size 10 --seed 1
الحروف تُرسم بترتيب فيزيائي (يسار -> يمين في الصورة). الكلمة العربية تُقرأ من اليمين إلى اليسار فتظهر
على الورقة باتجاه (0, -1)، والبحث في الاتجاهات الثمانية يجدها كيفما وُضعت."""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_sheet import DIRS, put_centered
from ar_wordsearch.arabic import FONT, LETTERS
from ar_wordsearch.io_utils import imwrite

WORDS_AR = ["كاميرا", "حاسوب", "بكسل", "نظام", "صور", "لون", "حرف", "بحث", "ورق", "رسم"]


def make_grid(size, words, seed):
    """نفس خوارزمية الورقة الإنكليزية مع أبجدية عربية. يعيد الصفوف (كل صف نص فيزيائي يسار->يمين)."""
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
            raise ValueError(f"Cannot place {word}")
        for (y, x), ch in zip(rng.choice(options), word):
            grid[y][x] = ch
    return ["".join(ch or rng.choice(LETTERS) for ch in row) for row in grid]


def draw_isolated(page, text, cx, cy, size, rtl=True):
    """يرسم حروفا منفصلة متجاورة (يمين -> يسار لو rtl) متمركزة حول (cx, cy)."""
    font = ImageFont.truetype(str(FONT), size, layout_engine=ImageFont.Layout.BASIC)
    img = Image.fromarray(page)
    draw = ImageDraw.Draw(img)
    letters = list(text)[::-1] if rtl else list(text)
    boxes = [draw.textbbox((0, 0), ch, font=font) for ch in letters]
    widths = [b[2] - b[0] for b in boxes]
    gap = size * 0.25
    x = cx - (sum(widths) + gap * (len(letters) - 1)) / 2
    for ch, b, w in zip(letters, boxes, widths):
        draw.text((x - b[0], cy - (b[1] + b[3]) / 2), ch, font=font, fill=0)
        x += w + gap
    page[:] = np.array(img)


def render(grid, words, cell=80):
    n = len(grid)
    side, margin, top = n * cell, 100, 180
    height = top + side + 100 + 70 * ((len(words) + 1) // 2)
    page = np.full((height, side + 2 * margin), 255, np.uint8)
    put_centered(page, "WORD SEARCH", page.shape[1] / 2, 90, 2.0, 4)
    cv2.rectangle(page, (margin, top), (margin + side, top + side), 0, 5)
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            draw_isolated(page, ch, margin + (c + .5) * cell, top + (r + .5) * cell, int(cell * 0.5), rtl=False)
    for i, word in enumerate(words):
        draw_isolated(page, word, page.shape[1] * (0.3 + 0.4 * (i % 2)), top + side + 70 + 70 * (i // 2), 44)
    return page


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=10, choices=range(8, 17))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="sheets")
    a = p.parse_args()
    grid = make_grid(a.size, WORDS_AR, a.seed)
    out = Path(a.out)
    imwrite(out / f"sheet_ar_{a.size}_{a.seed}.png", render(grid, WORDS_AR))
    (out / "words_ar.txt").write_text("\n".join(WORDS_AR) + "\n", encoding="utf-8")
    (out / f"sheet_ar_{a.size}_{a.seed}.json").write_text(json.dumps(grid, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done:", out)


if __name__ == "__main__":
    main()
