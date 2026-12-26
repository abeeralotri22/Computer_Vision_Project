import sys
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.freepath import Trie, search, solve_free, turns
from ar_wordsearch.overlay import Overlay
from ar_wordsearch.search import Match

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from make_sheet import WORDS, render
from make_sheet_free import make_grid_free
from synth import Camera, feed, new_pipeline
from ar_wordsearch.states import Pipeline


def matrix(*rows):
    return [[[(ch, 0.95), ("#", 0.5)] for ch in row] for row in rows]


def test_trie_prunes_and_marks_words():
    t = Trie(["CAT", "CAR"])
    node = t.children[0]["C"]
    assert set(t.children[t.children[node]["A"]]) == {"T", "R"} and "X" not in t.children[node]


def test_bending_word_found_and_cells_not_reused():
    m = matrix("CAX", "XMY", "ERA")                
    result = solve_free(m, ["CAMERA"])[0]
    assert result.found
    path = result.cells
    assert len(set(path)) == 6 and all(
        max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1 for a, b in zip(path, path[1:]))
    assert [m[r][c][0][0] for r, c in path] == list("CAMERA")


def test_word_that_would_reuse_a_cell_is_not_found():
    assert not solve_free(matrix("ABA"), ["ABAB"])[0].found     


def test_multiple_paths_and_palindrome_dedup():
    m = matrix("AB", "BA")
    ab = solve_free(m, ["AB"])[0]
    assert len(ab.paths) == 4                                      
    hits, _ = search(matrix("ABA"), ["ABA"], 0)
    from ar_wordsearch.freepath import distinct
    assert len(distinct(hits["ABA"], "ABA")) == 1                  


def test_tolerant_substitution_only_in_uncertain_cell():
    m = matrix("ED", "OE")
    assert not solve_free(m, ["EDGE"])[0].found
    m = matrix("EDG", "XXE")
    m[0][2] = [("O", 0.82), ("G", 0.80)]
    r = solve_free(m, ["EDGE"])[0]
    assert r.found and r.doubtful


def test_search_time_fits_one_frame_on_16x16_with_ten_words():
    import time
    grid, _ = make_grid_free(16, WORDS + ["ROBOT", "MATRIX"], 3)
    cands = [[[(ch, 0.95), ("#", 0.4)] for ch in row] for row in grid]
    start = time.perf_counter()
    result = solve_free(cands, WORDS + ["ROBOT", "MATRIX"])
    assert time.perf_counter() - start < 1 / 15 and all(m.found for m in result)


def test_turns_counts_direction_changes():
    assert turns([(0, 0), (0, 1), (0, 2)]) == 0
    assert turns([(0, 0), (0, 1), (1, 2), (2, 2)]) == 2


def test_pipeline_free_mode_end_to_end_and_overlay_path():
    grid, paths = make_grid_free(12, WORDS, 1)
    camera = Camera()
    camera.page = cv2.cvtColor(render(grid, WORDS), cv2.COLOR_GRAY2BGR)
    camera.h, camera.w = camera.page.shape[:2]
    camera.src = np.float32([[0, 0], [camera.w, 0], [camera.w, camera.h], [0, camera.h]])
    from synth import process, StageTimer
    timer = StageTimer()
    pipeline = Pipeline(lambda f: process(f, timer, "gaussian")["grid"], WORDS, "free")
    for _ in range(80):
        feed(pipeline, camera.frame())
    found = {m.word: m for m in pipeline.results if m.found}
    assert len(found) >= 7
    for word, m in found.items():
        assert any(p == [tuple(c) for c in paths[word]] for p in m.paths) or m.doubtful
    overlay = Overlay()
    _, alpha = overlay.layer(pipeline.grid, pipeline.results, pipeline.visible)
    assert alpha.any() and overlay.drawn_words == len(found)
    view = camera.frame()
    overlay.project(view, pipeline.grid, pipeline.results, pipeline.visible)      
    before = [m.cells for m in pipeline.results]
    pipeline.next_path()
    assert all((m.cells == b) or len(m.paths) > 1 for m, b in zip(pipeline.results, before))
