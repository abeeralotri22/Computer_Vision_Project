"""T6: مقارنة الوحدات المبنية من الصفر مع OpenCV على صور المشروع.
    python experiments/t6_compare.py        ->  results/t6/comparison.csv
"""
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from ar_wordsearch.io_utils import imread
from ar_wordsearch.scratch import (closing, connected_components, dilate, dlt, erode, ncc,
                                   opening, project, ransac_homography, ssd, warp_perspective)
from make_sheet import WORDS, make_grid, render


def timed(fn, repeat=3):
    best = 1e9
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return out, best * 1000


def canonical(labels):
    out, seen = np.zeros_like(labels), {}
    for v in np.unique(labels[labels > 0]):
        seen[v] = len(seen) + 1
    flat = labels.ravel()
    order = {}
    for v in flat:
        if v and v not in order:
            order[v] = len(order) + 1
    for v, k in order.items():
        out[labels == v] = k
    return out


def main():
    images = {}
    for name in ["example_1.png", "example_2.jpg"]:
        path = ROOT / "data" / name
        if path.exists():
            images[name] = cv2.cvtColor(imread(path), cv2.COLOR_BGR2GRAY)
    images["synthetic_12"] = render(make_grid(12, WORDS, 1), WORDS)
    rows = []
    rng = np.random.default_rng(0)
    for name, gray in images.items():
        gray = cv2.resize(gray, (640, int(640 * gray.shape[0] / gray.shape[1])))
        h, w = gray.shape
        src_quad = np.float32([[w * .1, h * .1], [w * .9, h * .15], [w * .95, h * .9], [w * .05, h * .85]])
        dst_quad = np.float32([[0, 0], [599, 0], [599, 599], [0, 599]])

        # 1) Homography: DLT و RANSAC (30% outliers) مقابل OpenCV
        pts = rng.random((60, 2)) * [w, h]
        H_cv = cv2.getPerspectiveTransform(src_quad, dst_quad)
        dst = project(pts, H_cv) + rng.normal(0, 0.3, (60, 2))
        dst[:18] = rng.random((18, 2)) * 600
        H_ours = dlt(src_quad, dst_quad)
        H_r, mask = ransac_homography(pts, dst, 2.0)
        H_cv_r, _ = cv2.findHomography(pts, dst, cv2.RANSAC, 2.0)
        err = lambda H: float(np.abs(project(pts[18:], H) - project(pts[18:], H_cv)).max())
        rows.append([name, "homography DLT (4 points)", "max corner diff px",
                     round(float(np.abs(project(src_quad, H_ours) - dst_quad).max()), 4), "", ""])
        rows.append([name, "homography RANSAC 30% outliers", "max diff on inliers px (ours / OpenCV)",
                     f"{err(H_r):.3f} / {err(H_cv_r):.3f}", "", ""])

        # 2) Inverse warping
        ours, t_ours = timed(lambda: warp_perspective(gray, H_cv, (600, 600)))
        ref, t_cv = timed(lambda: cv2.warpPerspective(gray, H_cv, (600, 600)))
        d = np.abs(ours.astype(int) - ref.astype(int))[2:-2, 2:-2]
        rows.append([name, "inverse warping bilinear", f"mean |diff| {d.mean():.3f}, max {d.max()}",
                     "", round(t_ours, 1), round(t_cv, 1)])

        # 3) Template matching: حرف من الصورة نفسها
        warped = ref
        tpl = warped[250:290, 250:290]
        ours, t_ours = timed(lambda: ncc(warped, tpl))
        ref_map, t_cv = timed(lambda: cv2.matchTemplate(warped, tpl, cv2.TM_CCOEFF_NORMED))
        # النوافذ المسطحة (تباين ~0، خلفية بيضاء) غير معرفة رياضيا: OpenCV بـ float32 يعطي قيما اعتباطية
        from ar_wordsearch.scratch.matching import _window_sums
        g, n_win = warped.astype(np.float64), tpl.size
        var = _window_sums(g * g, *tpl.shape) / n_win - (_window_sums(g, *tpl.shape) / n_win) ** 2
        textured = var > 25
        rows.append([name, "NCC vs TM_CCOEFF_NORMED", f"max |diff| on textured windows {np.abs(ours - ref_map)[textured].max():.2e} "
                     f"(all windows {np.abs(ours - ref_map).max():.1e})", "", round(t_ours, 1), round(t_cv, 1)])
        lit = warped.astype(float) + np.linspace(0, 120, 600)[None, :]
        rows.append([name, "NCC vs SSD under lighting ramp", "best location (true 250,250)",
                     "NCC {} / SSD {}".format(
                         tuple(int(v) for v in np.unravel_index(ncc(lit, tpl).argmax(), ours.shape)[::-1]),
                         tuple(int(v) for v in np.unravel_index(ssd(lit, tpl).argmin(), ours.shape)[::-1])), "", ""])

        # 4) Morphology + connected components
        binary = cv2.adaptiveThreshold(warped, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 10)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        for label, ours_fn, cv_fn in [
            ("erosion", lambda: erode(binary, k), lambda: cv2.erode(binary, k)),
            ("dilation", lambda: dilate(binary, k), lambda: cv2.dilate(binary, k)),
            ("opening", lambda: opening(binary, k), lambda: cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)),
            ("closing", lambda: closing(binary, k), lambda: cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k))]:
            a, t_ours = timed(ours_fn)
            b, t_cv = timed(cv_fn)
            rows.append([name, label, f"different pixels {int((a != b).sum())}", "", round(t_ours, 1), round(t_cv, 1)])
        (n, labels), t_ours = timed(lambda: connected_components(binary, 8))
        (n_cv, labels_cv), t_cv = timed(lambda: cv2.connectedComponents(binary, connectivity=8))
        same = n == n_cv and bool((canonical(labels) == canonical(labels_cv)).all())
        rows.append([name, "connected components", f"count {n - 1} vs {n_cv - 1}, identical partition: {same}",
                     "", round(t_ours, 1), round(t_cv, 1)])

    out = ROOT / "results" / "t6"
    out.mkdir(parents=True, exist_ok=True)
    header = ["image", "module", "result", "extra", "ours_ms", "opencv_ms"]
    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + rows)
    for r in rows:
        print(" | ".join(str(x) for x in r))


if __name__ == "__main__":
    main()
