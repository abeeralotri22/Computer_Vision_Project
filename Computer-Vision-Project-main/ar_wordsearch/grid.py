from dataclasses import dataclass

import cv2
import numpy as np

from . import preprocess as pp

SIZE = 640                
MIN_N, MAX_N = 8, 16


@dataclass
class Grid:
    corners: np.ndarray    
    H: np.ndarray           
    H_inv: np.ndarray      
    warped: np.ndarray     
    rows: int
    cols: int
    xs: np.ndarray          
    ys: np.ndarray         

    def center(self, r, c):
        p = np.float32([[[self.xs[c], self.ys[r]]]])
        return cv2.perspectiveTransform(p, self.H_inv)[0, 0]

    def neighbors(self, r, c):
        return [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (dr or dc) and 0 <= r + dr < self.rows and 0 <= c + dc < self.cols]

    def cell(self, r, c):
        hx, hy = (self.xs[1] - self.xs[0]) / 2, (self.ys[1] - self.ys[0]) / 2
        x0, x1 = max(0, int(self.xs[c] - hx)), min(SIZE, int(self.xs[c] + hx))
        y0, y1 = max(0, int(self.ys[r] - hy)), min(SIZE, int(self.ys[r] + hy))
        return self.warped[y0:y1, x0:x1]


def order_corners(pts):
    pts = np.float32(pts).reshape(4, 2)
    d = pts - pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(d[:, 1], d[:, 0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def find_quads(binary, min_area_ratio=0.03):
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_ratio * binary.size
    quads = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quads.append(approx.reshape(4, 2).astype(np.float32))
    return sorted(quads, key=cv2.contourArea)[::-1][:12]


def letter_mask(warped):
    binary = pp.binarize(warped, "adaptive", block=41, c=10)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    x, y, w, h, area = stats.T
    big = SIZE // MIN_N                          
    keep = ((area >= 12) & (w < big) & (h < big) & (h >= 7)
            & (x > 1) & (y > 1) & (x + w < SIZE - 1) & (y + h < SIZE - 1))
    keep[0] = False
    return (keep[labels] * 255).astype(np.uint8)


def profile_centers(profile):
    on = profile > 0.08 * np.percentile(profile, 95)
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
    runs = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 3]
    if not MIN_N <= len(runs) <= MAX_N:
        return None
    mids = np.array([(a + b - 1) / 2 for a, b in runs])
    i = np.arange(len(mids))
    pitch, start = np.polyfit(i, mids, 1)
    if np.abs(mids - (start + pitch * i)).max() > 0.25 * pitch:
        return None
    if pitch * len(mids) < 0.8 * SIZE:           
        return None
    return start + pitch * i


def framed(gray, corners, margin=12, need=0.85):
    lo, hi = margin, margin + SIZE - 1
    target = np.float32([[lo, lo], [hi, lo], [hi, hi], [lo, hi]])
    H = cv2.getPerspectiveTransform(np.float32(corners), target)
    size = SIZE + 2 * margin
    warped = cv2.warpPerspective(gray, H, (size, size), borderMode=cv2.BORDER_REPLICATE)
    ink = pp.binarize(warped, "adaptive", block=41, c=10) > 0
    band, inner = 2 * margin + 1, slice(2 * margin, size - 2 * margin)
    sides = (ink[:band, inner].any(axis=0), ink[-band:, inner].any(axis=0),
             ink[inner, :band].any(axis=1), ink[inner, -band:].any(axis=1))
    return all(side.mean() >= need for side in sides)


def analyse(gray, corners):
    target = np.float32([[0, 0], [SIZE - 1, 0], [SIZE - 1, SIZE - 1], [0, SIZE - 1]])
    H = cv2.getPerspectiveTransform(corners, target)
    warped = cv2.warpPerspective(gray, H, (SIZE, SIZE))
    mask = letter_mask(warped)
    xs = profile_centers(mask.sum(axis=0, dtype=np.float64))
    ys = profile_centers(mask.sum(axis=1, dtype=np.float64))
    if xs is None or ys is None or len(xs) != len(ys):
        return None
    half = int((xs[1] - xs[0]) / 4)
    filled = [mask[max(0, int(y) - half):int(y) + half + 1,
                   max(0, int(x) - half):int(x) + half + 1].any()
              for y in ys for x in xs]
    if np.mean(filled) < 0.9:
        return None
    return Grid(corners, H, np.linalg.inv(H), warped, len(ys), len(xs), xs, ys)


def refine(gray, corners):
    pts = corners.reshape(-1, 1, 2).copy()
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cv2.cornerSubPix(gray, pts, (5, 5), (-1, -1), criteria)
    pts = pts.reshape(4, 2)
    moved = np.linalg.norm(pts - corners, axis=1)
    return np.where((moved < 5)[:, None], pts, corners).astype(np.float32)


def detect(full_gray, binary_small, scale):
    best = None
    for quad in find_quads(binary_small):        
        corners = order_corners(quad / scale)
        grid = analyse(full_gray, corners) if framed(full_gray, corners) else None
        if grid is None:
            continue
        best = grid
        break
    if best is None:
        return None
    return analyse(full_gray, refine(full_gray, best.corners)) or best
