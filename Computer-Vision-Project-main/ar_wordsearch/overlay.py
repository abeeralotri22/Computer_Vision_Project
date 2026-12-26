import cv2
import numpy as np

from .grid import SIZE
from .textrender import put_text, text_width
from .tracker import TARGET
from .visibility import cell_box

OPACITY = 0.45
DOUBTFUL = 0.55
SHOW_AFTER = 2
THICKNESS = 0.62
PALETTE = [(75, 25, 230), (216, 99, 67), (75, 180, 60), (49, 130, 245), (180, 30, 145),
           (128, 128, 0), (230, 50, 240), (36, 99, 154), (117, 0, 0), (0, 128, 255)]


class WordColors:
    def __init__(self):
        self._taken = {}

    def get(self, word):
        if word not in self._taken:
            used = set(self._taken.values())
            free = [i for i in range(len(PALETTE)) if i not in used]
            self._taken[word] = free[0] if free else len(self._taken) % len(PALETTE)
        return PALETTE[self._taken[word]]


class PoseSmoother:
    MIN_ALPHA, DEAD_ZONE, RESET_JUMP = 0.15, 0.8, 40.0

    def __init__(self):
        self.corners = None

    def reset(self):
        self.corners = None

    def peek(self, corners):
        corners = np.float32(corners)
        if self.corners is None:
            return corners
        move = float(np.linalg.norm(corners - self.corners, axis=1).max())
        if move > self.RESET_JUMP:
            return corners
        alpha = min(1.0, self.MIN_ALPHA + max(0.0, move - self.DEAD_ZONE) / 8.0)
        return alpha * corners + (1 - alpha) * self.corners

    def update(self, corners):
        self.corners = self.peek(corners)
        return self.corners

class Overlay:
    def __init__(self, colors=None):
        self.colors = colors or WordColors()
        self.pose = PoseSmoother()
        self.color_layer = np.zeros((SIZE, SIZE, 3), np.uint8)
        self.alpha_layer = np.zeros((SIZE, SIZE), np.uint8)
        self._key = None
        self._streak = None
        self._seen = None
        self.redraws = 0
        self.drawn_words = 0

    def reset(self):
        self.pose.reset()
        self._key = self._streak = self._seen = None

    def _shown(self, visible):
        if visible is None:
            return None
        if self._streak is None or self._streak.shape != visible.shape:
            self._streak = np.full(visible.shape, SHOW_AFTER, np.int8)
            self._seen = None
        if visible is not self._seen:
            self._seen = visible
            self._streak = np.where(visible, np.minimum(self._streak + 1, SHOW_AFTER), 0).astype(np.int8)
        return self._streak >= SHOW_AFTER

    def _paint_path(self, pts, color, alpha, width, pitch):
        """Polyline تمر بمراكز الخلايا بالترتيب، مع «1» عند البداية وسهم عند النهاية."""
        for layer, value in ((self.color_layer, color), (self.alpha_layer, alpha)):
            for p, q in zip(pts, pts[1:]):
                cv2.line(layer, p, q, value, width, cv2.LINE_AA)
            for p in pts:
                cv2.circle(layer, p, width // 2, value, -1, cv2.LINE_AA)
        tail, tip = np.float32(pts[-2]), np.float32(pts[-1])
        d = (tip - tail) / (np.linalg.norm(tip - tail) + 1e-6)
        n = np.float32([-d[1], d[0]])
        arrow = np.int32([tip + d * width * 0.85, tip - d * width * 0.1 + n * width * 0.75,
                          tip - d * width * 0.1 - n * width * 0.75])
        cv2.fillConvexPoly(self.color_layer, arrow, (255, 255, 255), cv2.LINE_AA)
        cv2.fillConvexPoly(self.alpha_layer, arrow, 255, cv2.LINE_AA)
        # علامة البداية: قرص أبيض ورقم «1» داكن
        cv2.circle(self.color_layer, pts[0], int(width * 0.62), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(self.alpha_layer, pts[0], int(width * 0.62), 255, -1, cv2.LINE_AA)
        scale = max(0.45, width / 24)
        (tw, th), _ = cv2.getTextSize("1", cv2.FONT_HERSHEY_SIMPLEX, scale, 3)
        org = (pts[0][0] - tw // 2, pts[0][1] + th // 2)
        cv2.putText(self.color_layer, "1", org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)

    def _paint(self, grid, results, shown):
        self.color_layer[:] = 0
        self.alpha_layer[:] = 0
        pitch = float(grid.xs[1] - grid.xs[0])
        width = max(3, int(THICKNESS * pitch))
        count = 0
        for m in results:
            if not m.found:
                continue
            strength = DOUBTFUL if m.doubtful else 1.0
            color = tuple(int(v * strength) for v in self.colors.get(m.word))
            alpha = int(255 * strength)
            pts = [(int(round(grid.xs[c])), int(round(grid.ys[r]))) for r, c in m.cells]
            if m.direction is None and len(pts) > 1:       # B2: مسار حر
                self._paint_path(pts, color, alpha, width, pitch)
            else:
                p0, p1 = pts[0], pts[-1]
                cv2.line(self.color_layer, p0, p1, color, width, cv2.LINE_AA)
                cv2.line(self.alpha_layer, p0, p1, alpha, width, cv2.LINE_AA)
                for p in (p0, p1):
                    cv2.circle(self.color_layer, p, width // 2, color, -1, cv2.LINE_AA)
                    cv2.circle(self.alpha_layer, p, width // 2, alpha, -1, cv2.LINE_AA)
            count += 1
        if shown is not None and not shown.all():
            for r, c in zip(*np.nonzero(~shown)):
                box = cell_box(grid, r, c)
                self.color_layer[box] = 0
                self.alpha_layer[box] = 0
        self.drawn_words = count
        self.redraws += 1

    def layer_key(self, grid, results, shown):
        words = tuple((m.word, m.found, m.doubtful, tuple(m.cells)) for m in results if m.found)
        return (words, grid.rows, grid.cols, float(grid.xs[0]), float(grid.xs[1]),
                None if shown is None else shown.tobytes())

    def layer(self, grid, results, visible):
        shown = self._shown(visible)
        key = self.layer_key(grid, results, shown)
        if key != self._key:
            self._paint(grid, results, shown)
            self._key = key
        return self.color_layer, self.alpha_layer

    def project(self, frame, grid, results, visible):
        corners = self.pose.update(grid.corners)
        color, alpha = self.layer(grid, results, visible)
        if not self.drawn_words:
            return corners
        h, w = frame.shape[:2]
        x0, y0 = np.floor(corners.min(axis=0)).astype(int) - 2
        x1, y1 = np.ceil(corners.max(axis=0)).astype(int) + 2
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            return corners
        H = cv2.getPerspectiveTransform(TARGET, corners)
        shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
        packed = np.dstack([color, alpha])
        warped = cv2.warpPerspective(packed, shift @ H, (x1 - x0, y1 - y0))
        roi = frame[y0:y1, x0:x1]
        keep = cv2.convertScaleAbs(warped[..., 3], alpha=-OPACITY, beta=255)
        tint = cv2.convertScaleAbs(warped[..., :3], alpha=OPACITY)
        roi[:] = cv2.add(cv2.multiply(roi, cv2.merge([keep] * 3), scale=1 / 255.0), tint)
        return corners

STATE_COLORS = {"SEARCH": (60, 60, 220), "LOCK": (0, 170, 255), "READ": (230, 150, 40),
                "TRACK": (80, 190, 60), "LOST": (40, 90, 240)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text_width(text, scale, thick=1):
    return text_width(text, scale, thick)


def word_chip(image, x, y, word, status, color, scale):
    box = int(18 * scale / 0.5)
    top = y - box + 4
    if status == "found":
        cv2.rectangle(image, (x, top), (x + box, top + box), color, -1, cv2.LINE_AA)
        text_color = (255, 255, 255)
    elif status == "doubtful":
        cv2.rectangle(image, (x, top), (x + box, top + box), color, 2, cv2.LINE_AA)
        cv2.rectangle(image, (x + 4, top + 4), (x + box - 4, top + box - 4), color, -1, cv2.LINE_AA)
        text_color = (210, 235, 255)
    else:
        cv2.rectangle(image, (x, top), (x + box, top + box), (150, 150, 150), 1, cv2.LINE_AA)
        text_color = (160, 160, 160)
    label = word + ("?" if status == "doubtful" else "")
    tx = x + box + 6
    put_text(image, label, (tx, y), scale, text_color, 1)
    width = _text_width(label, scale)
    if status == "missing":
        cv2.line(image, (tx, y - int(5 * scale / 0.5)), (tx + width, y - int(5 * scale / 0.5)), (150, 150, 150), 1, cv2.LINE_AA)
    return tx + width + 18


def status_bar(image, pipeline, colors, fps, scale=0.5):
    h, w = image.shape[:2]
    row = int(30 * scale / 0.5)
    verdict = pipeline.state == "TRACK"
    items = []
    for word in pipeline.words:
        match = next((m for m in pipeline.results if m.word == word), None)
        if match is not None and match.found:
            items.append((word, "doubtful" if match.doubtful else "found"))
        elif match is not None and verdict:
            items.append((word, "missing"))
        else:
            items.append((word, "pending"))

    pill = pipeline.state if pipeline.state != "READ" else f"READ {int(100 * pipeline.read_progress)}%"
    x0 = 10 + _text_width(pill, scale, 2) + 30
    info = f"{pipeline.grid.rows}x{pipeline.grid.cols}" if pipeline.grid is not None else ""
    if info:
        x0 += _text_width(info, scale) + 18
    right = f"FPS {fps:.0f}"
    limit = w - _text_width(right, scale) - 24
    layout, x, line = [], x0, 0
    for word, status in items:
        need = int(18 * scale / 0.5) + 6 + _text_width(word + "?", scale) + 18
        if x + need > limit and x > x0:
            x, line = 10, line + 1
        layout.append((word, status, x, line))
        x += need
    rows = 1 + (max(l for *_, l in layout) if layout else 0)

    bar = image[:row * rows + 6]
    cv2.addWeighted(np.zeros_like(bar), 0.62, bar, 0.38, 0, dst=bar)

    y = row - 8
    pad = int(6 * scale / 0.5)
    pw = _text_width(pill, scale, 2) + 16
    color = STATE_COLORS.get(pipeline.state, (200, 200, 200))
    cv2.rectangle(image, (8, y - int(20 * scale / 0.5) + pad), (8 + pw, y + pad + 2), color, -1, cv2.LINE_AA)
    cv2.putText(image, pill, (16, y), FONT, scale, (255, 255, 255), 2, cv2.LINE_AA)
    if info:
        cv2.putText(image, info, (8 + pw + 12, y), FONT, scale, (200, 200, 200), 1, cv2.LINE_AA)
    for word, status, x, line in layout:
        word_chip(image, x, y + line * row, word, status, colors.get(word), scale)
    cv2.putText(image, right, (w - _text_width(right, scale) - 12, y), FONT, scale, (120, 230, 120), 1, cv2.LINE_AA)
    return row * rows + 6
