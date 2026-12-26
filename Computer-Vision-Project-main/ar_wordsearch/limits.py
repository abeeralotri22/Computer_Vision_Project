import csv
from pathlib import Path

import cv2
import numpy as np

FIELDS = ["state", "rows", "cols", "cell_px", "tilt_deg", "covered_pct", "brightness",
          "words_found", "words_total",
          "fps", "detect_pct", "points", "track_err_px", "reproj_px"]


def cell_px(grid):
    sides = np.linalg.norm(grid.corners - np.roll(grid.corners, -1, axis=0), axis=1)
    return float(sides.mean() / grid.cols)


def tilt_deg(grid, frame_shape):
    h, w = frame_shape[:2]
    camera = np.float64([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]])
    square = np.float64([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
    ok, rvec, _ = cv2.solvePnP(square, np.float64(grid.corners), camera, None,
                               flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return 0.0
    normal = cv2.Rodrigues(rvec)[0][:, 2]
    return float(np.degrees(np.arccos(min(1.0, abs(normal[2])))))


def measure(pipeline, frame, **extra):
    values = dict.fromkeys(FIELDS, "")
    values.update({k: v for k, v in extra.items() if k in FIELDS})
    values["state"] = pipeline.state
    values["words_total"] = len(pipeline.words)
    values["words_found"] = 0
    grid = pipeline.grid
    if grid is None:
        return values
    values.update(rows=grid.rows, cols=grid.cols,
                  cell_px=round(cell_px(grid), 1),
                  tilt_deg=round(tilt_deg(grid, frame.shape)),
                  covered_pct=round(100 * float(np.mean(~pipeline.visible))),
                  brightness=round(float(grid.warped.mean())),
                  words_found=sum(m.found for m in pipeline.results))
    return values


def log(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(values)
