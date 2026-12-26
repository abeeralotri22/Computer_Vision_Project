import sys
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch import arabic
from ar_wordsearch.arabic import DOT_COUNT, LETTERS, classify_binary, dot_features, normalize_word, parts, read_cell
from ar_wordsearch.search import solve
from ar_wordsearch.textrender import put_text, text_width

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
from make_sheet_ar import WORDS_AR, make_grid, render
from make_templates_ar import FONTS, build, glyph
from synth import Camera, feed, process, StageTimer
from ar_wordsearch.states import Pipeline


def test_normalize_word():
    assert normalize_word("أَكَادِيمِيَّة") == "اكاديميه"
    assert normalize_word("مدرسة") == "مدرسه" and normalize_word("على") == "علي"
    assert normalize_word("كلمة abc!") == "كلمه"


def test_body_and_dots_are_separated():
    for ch, count, side in [("ب", 1, "below"), ("ت", 2, "above"), ("ث", 3, "above"),
                            ("ح", 0, ""), ("خ", 1, "above"), ("ي", 2, "below")]:
        body, dots = parts(glyph(ch, str(arabic.FONT)))
        n, rel = dot_features(body, dots)
        assert n == count, ch
        if side == "above":
            assert rel < 0
        elif side == "below":
            assert rel > 0.5


def test_kaf_inner_stroke_is_not_mistaken_for_a_dot():
    assert classify_binary(glyph("ك", str(arabic.FONT), 100))[0][0] == "ك"


def test_clean_letters_are_read_in_known_font():
    wrong = [ch for ch in LETTERS if classify_binary(glyph(ch, str(arabic.FONT), 100))[0][0] != ch]
    assert len(wrong) <= 1


def test_unseen_fonts_generalise_reasonably():
    """قوالب من 5 خطوط واختبار على السادس: متوسط التعميم فوق 85%."""
    original, correct = arabic.load_templates, 0
    try:
        for held in FONTS:
            bodies, letters, rel = build([f for f in FONTS if f != held])
            arabic.load_templates = lambda b=bodies, l=letters, r=rel: (
                arabic._unit(b), l, {ch: float(v) for ch, v in zip(LETTERS, r)})
            correct += sum(classify_binary(glyph(ch, held, 100))[0][0] == ch for ch in LETTERS)
    finally:
        arabic.load_templates = original
    assert correct / (28 * len(FONTS)) > 0.85


def test_cells_cut_from_a_printed_sheet():
    grid = make_grid(10, WORDS_AR, 1)
    page = render(grid, WORDS_AR)
    ok = 0
    for r in range(10):
        for c in range(10):
            y, x = 180 + r * 80, 100 + c * 80
            ok += read_cell(page[y:y + 80, x:x + 80])[0][0] == grid[r][c]
    assert ok >= 95


def test_search_finds_words_written_right_to_left_and_any_direction():
    grid = make_grid(10, WORDS_AR, 1)
    cands = [[[(ch, 0.95), ("#", 0.4)] for ch in row] for row in grid]
    results = solve(cands, WORDS_AR)
    assert all(m.found and not m.doubtful for m in results)
    assert {m.direction for m in results} - {(0, 1)}            # بعضها يُقرأ يمين -> يسار أو عموديا/قطريا


def test_arabic_status_text_renders():
    image = np.zeros((60, 300, 3), np.uint8)
    assert text_width("كاميرا", 0.7) > text_width("كا", 0.7) > 0
    put_text(image, "كاميرا", (10, 40), 0.7, (255, 255, 255))
    assert image.any()
    ascii_img = np.zeros((60, 300, 3), np.uint8)
    put_text(ascii_img, "CAMERA", (10, 40), 0.7, (255, 255, 255))
    assert ascii_img.any()


def test_pipeline_reads_an_arabic_sheet_end_to_end():
    grid = make_grid(10, WORDS_AR, 1)
    camera = Camera()
    camera.page = cv2.cvtColor(render(grid, WORDS_AR), cv2.COLOR_GRAY2BGR)
    camera.h, camera.w = camera.page.shape[:2]
    camera.src = np.float32([[0, 0], [camera.w, 0], [camera.w, camera.h], [0, camera.h]])
    timer = StageTimer()
    pipeline = Pipeline(lambda f: process(f, timer, "gaussian")["grid"], WORDS_AR, "line", read_cell)
    for _ in range(120):
        feed(pipeline, camera.frame(angle=6, tilt=8))
    assert sum(m.found for m in pipeline.results) >= 8
