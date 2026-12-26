import cv2
import numpy as np

MATCH = 0.6
SAME = 0.85
MARGIN = 0.12

HIDE, SHOW, SURE_HIDDEN = 0.55, 0.68, 0.35


def update_visibility(visible, low_count, scores):
    low_count = np.where(scores < HIDE, np.minimum(low_count + 1, 2), 0)
    hide = (scores < SURE_HIDDEN) | (low_count >= 2)
    return np.where(visible, ~hide, scores > SHOW), low_count


def normalize_light(warped):
    small = cv2.resize(warped, (160, 160), interpolation=cv2.INTER_AREA)
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    background = cv2.GaussianBlur(background, (0, 0), 3)
    background = cv2.resize(background, warped.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return cv2.divide(warped, background, scale=255)


def flatten_shadow(frame):
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    small = cv2.resize(gray, (320, max(1, round(320 * height / width))), interpolation=cv2.INTER_AREA)
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, background, scale=255)


def cell_box(grid, r, c, margin=0.0):
    hx = (grid.xs[1] - grid.xs[0]) * (0.5 - margin)
    hy = (grid.ys[1] - grid.ys[0]) * (0.5 - margin)
    h, w = grid.warped.shape
    x0, x1 = max(0, int(grid.xs[c] - hx)), min(w, int(grid.xs[c] + hx))
    y0, y1 = max(0, int(grid.ys[r] - hy)), min(h, int(grid.ys[r] + hy))
    return slice(y0, y1), slice(x0, x1)


def similarity(reference, current, grid, known):
    scores = np.ones((grid.rows, grid.cols), np.float32)
    for r, c in zip(*np.nonzero(known)):
        template = reference[cell_box(grid, r, c, MARGIN)]
        window = current[cell_box(grid, r, c)]
        scores[r, c] = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED).max()
    return scores
