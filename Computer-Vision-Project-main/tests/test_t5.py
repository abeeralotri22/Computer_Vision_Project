import numpy as np
from ar_wordsearch.overlay import Overlay, PoseSmoother, WordColors
from synth import Camera, locked

def test_lines_are_drawn_on_the_frame_and_not_repainted():
    camera = Camera()
    pipeline = locked(camera)
    overlay = Overlay()
    frame = camera.frame()
    view = frame.copy()
    for _ in range(3):
        overlay.project(view, pipeline.grid, pipeline.results, pipeline.visible)
    assert overlay.redraws == 1 and np.any(view != frame)

def test_covered_cells_are_not_painted():
    pipeline = locked(Camera())
    overlay = Overlay()
    hidden = np.zeros_like(pipeline.visible)
    _, alpha = overlay.layer(pipeline.grid, pipeline.results, hidden)
    assert not alpha.any()


def test_smoothing_damps_jitter_but_follows_jumps():
    smoother = PoseSmoother()
    corners = np.float32([[0, 0], [400, 0], [400, 400], [0, 400]])
    smoother.update(corners)
    assert np.abs(smoother.update(corners + 0.5) - corners).max() < 0.2
    assert np.allclose(smoother.update(corners + 100), corners + 100)


def test_lines_follow_the_letters_when_rotated_and_tilted():
    camera = Camera()
    pipeline = locked(camera, angle=40, tilt=35)
    frame = camera.frame(angle=40, tilt=35)
    view = frame.copy()
    Overlay().project(view, pipeline.grid, pipeline.results, pipeline.visible)
    painted = np.any(view != frame, axis=2)
    for match in pipeline.results:
        if match.found:
            for r, c in match.cells:
                x, y = pipeline.grid.center(r, c)
                assert painted[int(round(float(y))), int(round(float(x)))]


def test_every_word_gets_its_own_color():
    words = locked(Camera()).words
    colors = WordColors()
    assert len({colors.get(w) for w in words}) == len(words)