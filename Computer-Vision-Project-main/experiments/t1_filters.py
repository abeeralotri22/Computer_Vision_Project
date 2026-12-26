import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from ar_wordsearch import preprocess as pp
from ar_wordsearch.io_utils import imwrite
from make_sheet import WORDS, make_grid, render

OUT = ROOT / "results" / "t1"


def uneven_light(img):
    ramp = np.linspace(1.0, 0.3, img.shape[1], dtype=np.float32)
    return (img * ramp).astype(np.uint8)


def gaussian_noise(img, rng, sigma=20):
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def salt_pepper(img, rng, p=0.02):
    out, r = img.copy(), rng.random(img.shape)
    out[r < p / 2] = 0
    out[r > 1 - p / 2] = 255
    return out


def ink_f1(pred, truth):
    tp = np.count_nonzero(pred & truth)
    total = np.count_nonzero(pred) + np.count_nonzero(truth)
    return 2 * tp / total if total else 1.0


def main():
    rng = np.random.default_rng(0)
    page = render(make_grid(12, WORDS, 1), WORDS)
    clean, _ = pp.downscale(page, 900)
    truth = pp.binarize(clean, "otsu")        
    lit = uneven_light(clean)

    cases = {
        "gaussian_noise": (gaussian_noise(clean, rng), clean),
        "salt_pepper": (salt_pepper(clean, rng), clean),
        "motion_blur_9": (pp.motion_blur(clean, 9, 30), clean),
        "uneven_light+noise": (gaussian_noise(lit, rng, 10), lit),
    }
    rows = []
    for case, (bad, ref) in cases.items():
        imwrite(OUT / f"{case}.png", bad)
        for filt in ["none", "gaussian", "median", "bilateral"]:
            times = []
            for _ in range(30):
                t = time.perf_counter()
                out = pp.denoise(bad, filt)
                times.append((time.perf_counter() - t) * 1000)
            for thr in ["otsu", "adaptive"]:
                binary = pp.binarize(out, thr)
                imwrite(OUT / f"{case}_{filt}_{thr}.png", binary)
                rows.append([case, filt, thr, round(cv2.PSNR(ref, out), 2),
                             round(float(np.median(times)), 3),
                             round(ink_f1(binary, truth), 3)])

    header = ["case", "filter", "threshold", "psnr_db", "filter_ms", "ink_f1"]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + rows)
    for row in [header] + rows:
        print("{:<20}{:<11}{:<10}{:<9}{:<11}{}".format(*map(str, row)))


if __name__ == "__main__":
    main()
