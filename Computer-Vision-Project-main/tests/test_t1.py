import numpy as np

from ar_wordsearch import preprocess as pp
from ar_wordsearch.io_utils import imwrite
from ar_wordsearch.source import FrameSource
from ar_wordsearch.timing import StageTimer


def test_downscale_keeps_aspect():
    small, scale = pp.downscale(np.zeros((720, 1280, 3), np.uint8), 640)
    assert small.shape == (360, 640, 3) and scale == 0.5


def test_binarize_ink_is_white():
    img = np.full((100, 100), 220, np.uint8)
    img[45:55, 45:55] = 20
    for method in ("otsu", "adaptive"):
        out = pp.binarize(img, method)
        assert out[50, 50] == 255 and out[5, 5] == 0


def test_folder_source_order_and_end(tmp_path):
    folder = tmp_path / "صور"
    for name, value in [("b.png", 2), ("a.png", 1)]:
        imwrite(folder / name, np.full((4, 4, 3), value, np.uint8))
    with FrameSource(folder) as src:
        assert src.read()[0, 0, 0] == 1
        assert src.read()[0, 0, 0] == 2
        assert src.read() is None


def test_timer_uses_median():
    t = StageTimer()
    for s in (0.01, 0.02, 1.0):
        t.add("frame", s)
    assert round(t.fps()) == 50
