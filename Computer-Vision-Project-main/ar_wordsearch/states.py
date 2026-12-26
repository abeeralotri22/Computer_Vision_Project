import time
from dataclasses import replace

import cv2
import numpy as np

from .visibility import (MATCH, SAME, cell_box, flatten_shadow, normalize_light, similarity,
                         update_visibility)
from .recognizers import latin
from .grid import SIZE
from .reader import classify, extract_letter, rotate_index
from .search import solve
from .tracker import TARGET, Tracker
from .letter_voting import PASSES, VoteBoard

SEARCH, LOCK, READ, TRACK, LOST = "SEARCH", "LOCK", "READ", "TRACK", "LOST"

STABLE_FRAMES = 5
MAX_MOTION = 3.0
SHARP_RATIO = 0.5
READ_BUDGET = 0.025
READ_GAP = 3
RETRY_GAP = 30
CHECK_EVERY = 3
VERIFY_EVERY = 40
LOST_LIMIT = 45
ORIENT_TRIES = 3


def with_corners(grid, gray, corners):
    H = cv2.getPerspectiveTransform(np.float32(corners), TARGET)
    warped = cv2.warpPerspective(gray, H, (SIZE, SIZE))
    return replace(grid, corners=np.float32(corners), H=H, H_inv=np.linalg.inv(H), warped=warped)


def turn_axes(grid, turns):
    xs, ys = grid.xs, grid.ys
    for _ in range(turns % 4):
        xs, ys = ys, (SIZE - 1 - xs)[::-1]
    return replace(grid, xs=xs, ys=ys)


class Pipeline:
    def __init__(self, detector, words=(), mode="line", recognizer=None):
        self.recognizer = recognizer or latin       # خلية -> أفضل 3 مرشحين (B1: عربي)
        self.detector = detector
        self.mode = mode                      # line: خط مستقيم، free: مسار حر (B2)
        self.words = list(words)
        self.tracker = Tracker()
        self.frames = self.detections = 0
        self.verified = self.verify_tracked = None
        self.verify_id = 0
        self._verify_now = False
        self.reset()

    def reset(self):
        self.state = SEARCH
        self.grid = None
        self._forget()

    def verify_now(self):
        self._verify_now = True

    @property
    def read_progress(self):
        return 0.0 if self.board is None else float(np.mean(self.board.reads > 0))

    def _forget(self):
        self.board = self.reference = self.visible = None
        self._low = 0
        self.oriented = False
        self.results, self._letters, self._jobs = [], None, []
        self._orient_tries = self._mismatch = 0

    def _detect(self, frame):
        self.detections += 1
        return self.detector(frame)

    def step(self, frame, gray):
        self.frames += 1
        if self.state in (SEARCH, LOST):
            self._acquire(frame, gray)
        else:
            self._follow(frame, gray)
        return self.state

    def _acquire(self, frame, gray):
        found = self._detect(frame)
        if found is None and self.frames % 3 == 1:
            found = self._detect(flatten_shadow(frame))
        if found is None:
            if self.state == LOST:
                self._lost += 1
                if self._lost >= LOST_LIMIT:
                    self.state = SEARCH
            return
        self.grid = self._match_sheet(found, gray)
        self.tracker.start(gray, self.grid)
        self.state = LOCK
        self._stable, self._best_sharp, self._last_read = 0, 0.0, -RETRY_GAP

    def _match_sheet(self, found, gray):
        if self.oriented and (found.rows, found.cols) == self.board.reads.shape:
            known = self.board.reads > 0
            best = (0.0, None)
            for turns in range(4):
                grid = turn_axes(with_corners(found, gray, np.roll(found.corners, -turns, axis=0)), turns)
                scores = similarity(self.reference, normalize_light(grid.warped), grid, known)
                ratio = float(np.mean(scores[known] > SAME))
                if ratio > best[0]:
                    best = (ratio, grid)
            if best[0] > 0.6:
                self.visible, self._low = np.ones(known.shape, bool), 0
                return best[1]
        self._forget()
        self.board = VoteBoard(found.rows, found.cols)
        self.reference = np.zeros((SIZE, SIZE), np.uint8)
        self.visible = np.ones((found.rows, found.cols), bool)
        return found

    def _lose(self):
        self.state, self.grid, self._jobs, self._lost = LOST, None, [], 0

    def _follow(self, frame, gray):
        corners = self.tracker.update(gray)
        if corners is None:
            self._lose()
            return
        self.grid = with_corners(self.grid, gray, corners)
        sharpness = cv2.Laplacian(self.grid.warped, cv2.CV_32F).var()
        self._best_sharp = max(sharpness, 0.98 * self._best_sharp)
        sharp = sharpness > SHARP_RATIO * self._best_sharp
        steady = sharp and self.tracker.motion < MAX_MOTION

        if self.state == LOCK:
            self._stable = self._stable + 1 if steady else 0
            if self._stable >= STABLE_FRAMES:
                self.state = TRACK if self.oriented and self.board.reads.all() else READ
        elif self.state == READ:
            self._read(steady)
        elif self.state == TRACK and sharp and self.frames % CHECK_EVERY == 0:
            self._check(gray)

        if (self.state in (LOCK, TRACK) and sharp and self.visible.all()
                and (self.frames % VERIFY_EVERY == 0 or self._verify_now)):
            self._verify_now = False
            self._verify(frame, gray)

    def _read(self, steady):
        if not self._jobs:
            if not steady or self.frames - self._last_read < READ_GAP:
                return
            self._start_pass()
        deadline = time.perf_counter() + READ_BUDGET
        while self._jobs and time.perf_counter() < deadline:
            turns, r, c = self._jobs.pop()
            cell = np.ascontiguousarray(np.rot90(self.grid_at_read.cell(r, c), turns))
            rr, cc = rotate_index(r, c, self.grid_at_read.rows, turns)
            self._reads[turns][rr, cc] = self.recognizer(cell)
        if not self._jobs:
            self._finish_pass()

    def _start_pass(self):
        self.grid_at_read = replace(self.grid, warped=normalize_light(self.grid.warped))
        turns = [0] if self.oriented else [0, 1, 2, 3]
        wanted = np.ones(self.board.reads.shape, bool)
        if self.oriented:
            known = self.board.reads > 0
            scores = similarity(self.reference, self.grid_at_read.warped, self.grid_at_read, known)
            wanted = (self.board.reads < PASSES) & (scores > MATCH)
        self._reads = {t: {} for t in turns}
        self._jobs = [(t, r, c) for t in turns for r, c in zip(*np.nonzero(wanted))]

    def _pick_turns(self):
        rows, cols = self.board.reads.shape
        best = None
        for turns, reads in self._reads.items():
            board = VoteBoard(rows, cols)
            for (r, c), top in reads.items():
                board.add(r, c, top)
            results = solve(board.candidates(), self.words, self.mode)
            key = (sum(m.found and not m.doubtful for m in results),
                   sum(m.found for m in results),
                   sum(top[0][1] for top in reads.values()))
            if best is None or key > best[0]:
                best = (key, turns)
        return best[1], best[0][1]

    def _finish_pass(self):
        self._last_read = self.frames
        snapshot, turns = self.grid_at_read.warped, 0
        if not self.oriented:
            turns, found = self._pick_turns()
            self._orient_tries += 1
            if self.words and not found and self._orient_tries < ORIENT_TRIES:
                return
            self.oriented = True
            snapshot = np.ascontiguousarray(np.rot90(snapshot, turns))
            self.grid = turn_axes(self.grid, turns)
            corners = np.roll(self.grid.corners, -turns, axis=0)
            H = cv2.getPerspectiveTransform(corners, TARGET)
            self.grid = replace(self.grid, corners=corners, H=H, H_inv=np.linalg.inv(H),
                                warped=np.ascontiguousarray(np.rot90(self.grid.warped, turns)))
            self.grid_at_read = turn_axes(self.grid_at_read, turns)
            self.tracker.rotate(turns)

        progressed = False
        for (r, c), top in self._reads[turns if turns in self._reads else 0].items():
            first = self.board.reads[r, c] == 0
            if self.board.add(r, c, top):
                progressed = True
                if first:
                    box = cell_box(self.grid_at_read, r, c)
                    self.reference[box] = snapshot[box]

        letters = self.board.letters()
        if letters != self._letters:
            self._letters = letters
            self.results = self._solve(self.board.candidates())

        unfinished = (self.board.reads > 0) & (self.board.reads < PASSES)
        if not unfinished.any() or not progressed:
            self.state = TRACK

    def _solve(self, cands):
        results = solve(cands, self.words, self.mode)
        old = {m.word: m for m in self.results}
        for m in results:                      # نحافظ على المسار الذي اختاره المستخدم بمفتاح n
            before = old.get(m.word)
            if before is not None and before.cells in m.paths:
                m.index = m.paths.index(before.cells)
                m.cells = before.cells
        return results

    def next_path(self):
        """B2: ينتقل إلى المسار البديل التالي لكل كلمة لها أكثر من مسار."""
        for m in self.results:
            if len(m.paths) > 1:
                m.index = (m.index + 1) % len(m.paths)
                m.cells = m.paths[m.index]

    def _check(self, gray):
        known = self.board.reads > 0
        current = normalize_light(self.grid.warped)
        scores = similarity(self.reference, current, self.grid, known)
        self.visible, self._low = update_visibility(self.visible, self._low, scores)
        if known.any() and np.mean(scores[known] < SAME) > 0.6:
            self._mismatch += 1
            if self._mismatch >= 5:
                self._lose()
            return
        self._mismatch = 0
        mask = np.zeros((SIZE, SIZE), np.uint8)
        for r, c in zip(*np.nonzero(self.visible)):
            mask[cell_box(self.grid, r, c)] = 255
        self.tracker.refill(gray, mask)
        unread = (~known).any() and self.frames - self._last_read >= RETRY_GAP
        if unread and self.tracker.motion < MAX_MOTION:
            self.state = READ

    def _verify(self, frame, gray):
        found = self._detect(frame)
        if found is None or (found.rows, found.cols) != (self.grid.rows, self.grid.cols):
            return
        shifts = [np.roll(found.corners, -k, axis=0) for k in range(4)]
        errors = [np.linalg.norm(s - self.grid.corners, axis=1).max() for s in shifts]
        k = int(np.argmin(errors))
        if errors[k] < 20:
            self.verified, self.verify_id = shifts[k], self.verify_id + 1
            self.verify_tracked = self.grid.corners.copy()
        if 1.5 < errors[k] < 8:
            self.grid = with_corners(self.grid, gray, (self.grid.corners + shifts[k]) / 2)
            self.tracker.start(gray, self.grid)
