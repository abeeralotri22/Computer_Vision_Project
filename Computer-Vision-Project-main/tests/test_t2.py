import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch import preprocess as pp
from ar_wordsearch.grid import detect, order_corners

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from make_sheet import WORDS, make_grid, render


def run(image):
    small, scale = pp.downscale(image)
    binary = pp.binarize(pp.denoise(pp.to_gray(small)), c=5)
    return detect(pp.to_gray(image), binary, scale)


def scene(size, angle):
    page = render(make_grid(size, WORDS, 1), WORDS)
    h, w = page.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 640 / max(w, h))
    m[:, 2] += (640 - w / 2, 360 - h / 2)
    return cv2.warpAffine(page, m, (1280, 720), borderValue=110)


@pytest.mark.parametrize("size", [10, 12, 14])
@pytest.mark.parametrize("angle", [0, 25, 90, 200])
def test_finds_grid(size, angle):
    grid = run(scene(size, angle))
    assert grid is not None and (grid.rows, grid.cols) == (size, size)


def test_rejects_blank_and_text():
    blank = np.full((720, 1280), 200, np.uint8)
    text = blank.copy()
    cv2.rectangle(text, (300, 50), (900, 650), 0, 4)
    for y in range(90, 640, 35):
        cv2.putText(text, "this is a page of plain text only", (320, y), 0, 1, 0, 2)
    assert run(blank) is None and run(text) is None


def test_corner_order():
    pts = [(10, 10), (0, 0), (0, 10), (10, 0)]
    assert order_corners(pts).tolist() == [[0, 0], [10, 0], [10, 10], [0, 10]]


def test_low_contrast_webcam_like():
    dim = scene(12, 20).astype(np.float32) * 0.3 + 40
    noisy = np.clip(dim + np.random.default_rng(0).normal(0, 3, dim.shape), 0, 255)
    grid = run(cv2.GaussianBlur(noisy.astype(np.uint8), (3, 3), 1))
    assert grid is not None and grid.rows == 12
