import cv2
import numpy as np

from .grid import SIZE

TARGET = np.float32([[0, 0], [SIZE - 1, 0], [SIZE - 1, SIZE - 1], [0, SIZE - 1]])
LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 20, 0.03))
MAX_POINTS, MIN_POINTS = 250, 15
MAX_FB, MAX_ERROR = 1.0, 2.0


def features(gray, mask, count):
    pts = cv2.goodFeaturesToTrack(gray, count, 0.01, 7, mask=mask)
    return np.empty((0, 1, 2), np.float32) if pts is None else pts


def transform(pts, H):
    return cv2.perspectiveTransform(pts, H) if len(pts) else pts


class Tracker:
    def start(self, gray, grid):
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, grid.corners.astype(np.int32), 255)
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
        self.prev = gray
        self.pts = features(gray, mask, MAX_POINTS)
        self.ref = transform(self.pts, grid.H)
        self.initial = len(self.pts)
        self.H = grid.H_inv
        self.motion, self.error = 0.0, 0.0

    def update(self, gray):
        if gray.shape != self.prev.shape or len(self.pts) < MIN_POINTS:
            return None
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.pts, None, **LK)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, nxt, None, **LK)
        good = ((ok.ravel() == 1) & (ok_back.ravel() == 1)
                & (np.linalg.norm(back - self.pts, axis=2).ravel() < MAX_FB))
        if good.sum() < MIN_POINTS:
            return None
        H, inliers = cv2.findHomography(self.ref[good], nxt[good], cv2.RANSAC, 3.0)
        if H is None or inliers.sum() < MIN_POINTS:
            return None
        inliers = inliers.ravel() == 1
        ref, cur = self.ref[good][inliers], nxt[good][inliers]
        self.error = float(np.linalg.norm(transform(ref, H) - cur, axis=2).mean())
        corners = transform(TARGET[None], H)[0]
        if (self.error > MAX_ERROR or not cv2.isContourConvex(corners)
                or cv2.contourArea(corners, oriented=True) < 0.02 * gray.size):
            return None
        self.motion = float(np.median(np.linalg.norm(cur - self.pts[good][inliers], axis=2)))
        self.prev, self.pts, self.ref, self.H = gray, cur, ref, H
        return corners

    def refill(self, gray, visible_mask):
        if len(self.pts) >= 0.6 * self.initial:
            return
        mask = cv2.warpPerspective(visible_mask, self.H, gray.shape[::-1], flags=cv2.INTER_NEAREST)
        for x, y in self.pts.reshape(-1, 2):
            cv2.circle(mask, (int(x), int(y)), 7, 0, -1)
        new = features(gray, mask, MAX_POINTS - len(self.pts))
        if len(new):
            self.pts = np.concatenate([self.pts, new])
            self.ref = np.concatenate([self.ref, transform(new, np.linalg.inv(self.H))])

    def rotate(self, turns):
        for _ in range(turns % 4):
            x, y = self.ref[..., 0].copy(), self.ref[..., 1].copy()
            self.ref = np.stack([y, SIZE - 1 - x], axis=-1).astype(np.float32)
        self.H = cv2.findHomography(self.ref, self.pts)[0]
