from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

BOX = 32
TAIL = 0.07     


def holes(mask):
    _, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    return 0 if hierarchy is None else int(np.sum(hierarchy[0][:, 3] >= 0))


def normalize(mask):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return np.zeros((BOX, BOX), np.uint8)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = 28 / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    out = np.zeros((BOX, BOX), np.uint8)
    y, x = (BOX - nh) // 2, (BOX - nw) // 2
    out[y:y + nh, x:x + nw] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(out, (3, 3), 0.8)


def extract_letter(cell):
    if cell.size == 0:
        return None
    big = cv2.resize(cell, (96, 96), interpolation=cv2.INTER_CUBIC)
    if int(big.max()) - int(big.min()) < 30:
        return None
    big = cv2.addWeighted(big, 3.0, cv2.GaussianBlur(big, (0, 0), 3), -2.0, 0)
    _, binary = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(binary, 8)
    best, best_score = None, 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        dist = np.hypot(*(cents[i] - 48))
        if (w > 80 and h < 16) or (h > 80 and w < 16) or dist > 36:
            continue
        score = area / (1 + dist / 12)
        if score > best_score:
            best, best_score = i, score
    return None if best is None else ((labels == best) * 255).astype(np.uint8)


def _unit(stack):
    v = stack.reshape(len(stack), -1).astype(np.float32)
    v -= v.mean(axis=1, keepdims=True)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)


@lru_cache(maxsize=1)
def load_templates():
    data = np.load(Path(__file__).with_name("templates.npz"))
    images, letters = data["images"], data["letters"]
    n_holes = np.array([holes((t > 127).astype(np.uint8) * 255) for t in images])
    return _unit(images), letters, n_holes


def tail_score(norm):
    ink = norm > 100
    ys, xs = np.nonzero(ink)
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    extra = crop & ~crop[:, ::-1]
    return extra[crop.shape[0] // 2:, crop.shape[1] // 2:].sum() / crop.sum()


def classify(mask):
    if mask is None:
        return [("?", 0.0)]
    vectors, letters, n_holes = load_templates()
    norm = normalize(mask)
    scores = vectors @ _unit(norm[None])[0]
    scores = scores - 0.04 * np.abs(n_holes - holes((norm > 127).astype(np.uint8) * 255))
    top = []
    for i in np.argsort(scores)[::-1]:
        if str(letters[i]) not in [t[0] for t in top]:
            top.append((str(letters[i]), float(scores[i])))
        if len(top) == 3:
            break
    if top[0][0] in "OQ":
        right = "Q" if tail_score(norm) > TAIL else "O"
        if top[0][0] != right:
            other = dict(top).get(right, top[0][1] - 0.01)
            top = [(right, top[0][1]), (top[0][0], other)] + [t for t in top[1:] if t[0] != right]
    return top[:3]


def read_grid(grid, turns=0):
    masks = np.empty((grid.rows, grid.cols), dtype=object)
    for r in range(grid.rows):
        for c in range(grid.cols):
            cell = np.ascontiguousarray(np.rot90(grid.cell(r, c), turns))
            rr, cc = rotate_index(r, c, grid.rows, turns)
            masks[rr, cc] = classify(extract_letter(cell))
    return masks.tolist()


def rotate_index(r, c, n, turns):
    for _ in range(turns % 4):
        r, c = n - 1 - c, r
    return r, c
