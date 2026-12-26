from pathlib import Path
import cv2
import numpy as np
from ar_wordsearch import preprocess as pp
from ar_wordsearch.app import process
from ar_wordsearch.io_utils import imread
from ar_wordsearch.search import load_words
from ar_wordsearch.states import Pipeline
from ar_wordsearch.timing import StageTimer
ROOT = Path(__file__).resolve().parents[1]

class Camera:
    def __init__(self):
        self.page = imread(ROOT / "data" / "example_1.png")
        self.h, self.w = self.page.shape[:2]
        self.src = np.float32([[0, 0], [self.w, 0], [self.w, self.h], [0, self.h]])
        self.rng = np.random.default_rng(0)
        self.M = None

    def frame(self, tx=0, angle=0, tilt=0, scale=1.0):
        W, H = self.w * 620 / self.h * scale, 620 * scale
        p = np.float32([[-W / 2, -H / 2, 0], [W / 2, -H / 2, 0], [W / 2, H / 2, 0], [-W / 2, H / 2, 0]])
        a, t = np.radians(angle), np.radians(tilt)
        rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        ry = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
        q = p @ rz.T @ ry.T
        dst = np.float32(q[:, :2] * 1280 / (1280 + q[:, 2])[:, None] + [640 + tx, 360])
        self.M = cv2.getPerspectiveTransform(self.src, dst)
        img = np.full((720, 1280, 3), (90, 100, 110), np.uint8)
        img = cv2.warpPerspective(self.page, self.M, (1280, 720), dst=img, borderMode=cv2.BORDER_TRANSPARENT)
        img = cv2.GaussianBlur(img, (3, 3), 0.7)
        return np.clip(img + self.rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def new_pipeline():
    timer = StageTimer()
    return Pipeline(lambda f: process(f, timer, "gaussian")["grid"], load_words(ROOT / "words.txt"))


def feed(pipeline, frame):
    return pipeline.step(frame, pp.to_gray(frame))


def locked(camera, **pose):
    pipeline = new_pipeline()
    for _ in range(60):
        feed(pipeline, camera.frame(**pose))
    return pipeline
