import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from . import grid as gridmod
from . import limits
from . import preprocess as pp
from .io_utils import imwrite
from . import recognizers
from .arabic import normalize_word
from .overlay import Overlay, WordColors, status_bar
from .states import Pipeline
from .search import load_words
from .source import FrameSource
from .timing import StageTimer

WINDOW = "AR Word Search"


def process(frame, timer, denoise_method):
    with timer.stage("downscale"):
        small, scale = pp.downscale(frame)
    with timer.stage("gray"):
        full_gray = pp.to_gray(frame)     
        small_gray = pp.to_gray(small)     
    with timer.stage("denoise"):
        clean = pp.denoise(small_gray, denoise_method)
    with timer.stage("threshold"):
        binary = pp.binarize(clean, c=5)   
    with timer.stage("grid"):
        grid = gridmod.detect(full_gray, binary, scale)
    return {"full_gray": full_gray, "binary": binary, "scale": scale, "grid": grid}


def draw_grid(image, grid, visible=None):
    if grid is None:
        return
    cv2.polylines(image, [grid.corners.astype(int)], True, (0, 255, 0), 2, cv2.LINE_AA)
    for i, p in enumerate(grid.corners.astype(int)):
        cv2.putText(image, str(i + 1), tuple(int(v) for v in p),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    for r in range(grid.rows):
        for c in range(grid.cols):
            x, y = grid.center(r, c)
            covered = visible is not None and not visible[r, c]
            cv2.circle(image, (int(x), int(y)), 4 if covered else 2,
                       (0, 0, 255) if covered else (0, 140, 255), -1)


def outlined(image, text, org, scale, color, thick):
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)):
        cv2.putText(image, text, (org[0] + dx, org[1] + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_debug(image, pipeline):
    if pipeline.grid is None:
        return
    for x, y in pipeline.tracker.pts.reshape(-1, 2):
        cv2.circle(image, (int(x), int(y)), 2, (255, 0, 255), -1)
    ratio = 100 * pipeline.detections / max(1, pipeline.frames)
    text = (f"points {len(pipeline.tracker.pts)}  error {pipeline.tracker.error:.2f}px  "
            f"detect {ratio:.1f}%")
    outlined(image, text, (10, image.shape[0] - 50), 0.6, (255, 0, 255), 1)


def draw_hud(image, timer, paused):
    lines = [f"FPS (median): {timer.fps():.1f}"]
    lines += [f"{n}: {timer.ms(n):.1f} ms" for n in timer.names() if n != "frame"]
    if paused:
        lines.append("PAUSED")
    for i, text in enumerate(lines):
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
        org = (image.shape[1] - width - 10, image.shape[0] - 10 - 22 * (len(lines) - 1 - i))
        outlined(image, text, org, 0.55, (0, 255, 0), 1)


def report(pipeline, rtl=False):
    rows, cols = pipeline.board.reads.shape
    print(f"\nboard {rows} x {cols}")
    print("\n".join(row[::-1] if rtl else row for row in pipeline.board.letters()))
    for m in pipeline.results:
        state = "not found" if not m.found else ("found (doubtful)" if m.doubtful else "found")
        print(f"{m.word:<10}{state}")


def clean_words(words):
    seen = []
    for w in words:
        w = "".join(ch for ch in w.upper() if ch.isalpha())
        if len(w) >= 2 and w not in seen:
            seen.append(w)
    return seen[:10]


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="ar_wordsearch")
    p.add_argument("--source", default="0", help="camera index, video file, or image folder")
    p.add_argument("--words", required=True, help="words file, one word per line")
    p.add_argument("--denoise", default="gaussian",
                   choices=["none", "gaussian", "median", "bilateral"])
    p.add_argument("--snapshots", default="snapshots")
    p.add_argument("--no-display", action="store_true", help="benchmark without a window")
    p.add_argument("--mirror", action="store_true",
                   help="flip the image horizontally (for webcams that mirror the picture)")
    p.add_argument("--scale", type=float, default=0.6, help="display window scale")
    p.add_argument("--lang", default="en", choices=["en", "ar"],
                   help="en: English letters, ar: Arabic letters in separated form (B1)")
    p.add_argument("--mode", default="line", choices=["line", "free"],
                   help="line: straight words, free: bending words (Wasla style, key n cycles paths)")
    p.add_argument("--max-frames", type=int, default=0)
    return p.parse_args(argv)


class Reprojection:
    def __init__(self):
        self.values, self.seen = [], 0

    def reset(self):
        self.values, self.seen = [], 0

    def update(self, pipeline, pose):
        if pipeline.verify_id == self.seen:
            return
        self.seen = pipeline.verify_id
        if pipeline.verified is None:
            return
        drawn = pose.peek(pipeline.verify_tracked)
        err = float(np.linalg.norm(pipeline.verified - drawn, axis=1).mean())
        if err < 30:
            self.values.append(err)

    def summary(self):
        v = self.values
        return {"last": v[-1] if v else 0.0, "mean": float(np.mean(v)) if v else 0.0, "n": len(v)}


def main(argv=None):
    args = parse_args(argv)
    timer = StageTimer()
    paused, debug, count = False, False, 0
    show_binary = False
    frame = printed = None
    words = clean_words(load_words(args.words))
    if args.lang == "ar":
        words = clean_words(normalize_word(w) for w in words)
    pipeline = Pipeline(lambda f: process(f, timer, args.denoise)["grid"], words, args.mode,
                        recognizers.get(args.lang))
    colors = WordColors()
    overlay, reproj = Overlay(colors), Reprojection()
    track = {"frames": 0, "detections": 0, "last": 0}

    if not args.no_display:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    with FrameSource(args.source) as source:
        delay = 500 if source.kind == "folder" else 1
        while True:
            start = time.perf_counter()
            if not paused:
                with timer.stage("read"):
                    new_frame = source.read()
                if new_frame is None:
                    break
                frame = cv2.flip(new_frame, 1) if args.mirror else new_frame
                with timer.stage("pipeline"):
                    pipeline.step(frame, pp.to_gray(frame))
                if pipeline.results is not printed and pipeline.results:
                    printed = pipeline.results
                    report(pipeline, args.lang == "ar")
                reproj.update(pipeline, overlay.pose)
                if pipeline.state == "TRACK":
                    track["frames"] += 1
                    track["detections"] += pipeline.detections - track["last"]
                track["last"] = pipeline.detections
                count += 1

            key = -1
            if not args.no_display and frame is not None:
                with timer.stage("ui"):
                    view = frame.copy()
                    if show_binary:
                        clean = pp.denoise(pp.to_gray(frame), args.denoise)
                        view = cv2.cvtColor(pp.binarize(clean, c=5), cv2.COLOR_GRAY2BGR)
                    if pipeline.grid is None:
                        overlay.reset()
                    else:
                        if pipeline.oriented and pipeline.results:
                            overlay.project(view, pipeline.grid, pipeline.results, pipeline.visible)
                        else:
                            overlay.pose.update(pipeline.grid.corners)
                    if debug:
                        draw_grid(view, pipeline.grid, pipeline.visible)
                        draw_debug(view, pipeline)
                    status_bar(view, pipeline, colors, timer.fps(), 0.7)
                    draw_hud(view, timer, paused)
                    disp = view if args.scale == 1.0 else cv2.resize(
                        view, (0, 0), fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
                cv2.imshow(WINDOW, disp)
                key = cv2.waitKey(30 if paused else 1) & 0xFF

            if not paused:
                timer.add("frame", time.perf_counter() - start)
            if delay > 1 and not paused and not args.no_display and key == 255:
                key = cv2.waitKey(delay) & 0xFF  

            if key in (ord("q"), 27):
                break
            if key == ord("p"):
                paused = not paused
            elif key in (ord("r"), ord("R")):
                pipeline.reset()
                overlay.reset()
                reproj.reset()
                track.update(frames=0, detections=0)
                printed = None
            elif key == ord("n"):
                pipeline.next_path()
            elif key == ord("b"):
                show_binary = not show_binary
            elif key == ord("v"):
                pipeline.verify_now()
            elif key == ord("l") and pipeline.grid is not None:
                values = limits.measure(
                    pipeline, frame, fps=round(timer.fps(), 1), detect_pct=round(100 * track["detections"] / max(1, track["frames"]), 1),
                    points=len(pipeline.tracker.pts), track_err_px=round(pipeline.tracker.error, 2),
                    reproj_px=round(reproj.summary()["mean"], 2) if reproj.values else "")
                limits.log("results/t4/live_log.csv", values)
                print("logged measurement to results/t4/live_log.csv")
            elif key == ord("d"):
                debug = not debug
            elif key == ord("s") and frame is not None:
                stamp = time.time_ns()
                if imwrite(Path(args.snapshots) / f"snap_{stamp}.png", frame):
                    print("saved", Path(args.snapshots) / f"snap_{stamp}.png")
                if not args.no_display:
                    imwrite(Path(args.snapshots) / f"snap_{stamp}_ar.png", view)
            if args.max_frames and count >= args.max_frames:
                break

    cv2.destroyAllWindows()
    summary = reproj.summary()
    print(f"frames={count} median_fps={timer.fps():.1f} state={pipeline.state} "
          f"detections={pipeline.detections}")
    if summary["n"]:
        print(f"reprojection error: mean {summary['mean']:.2f}px over {summary['n']} checks")
    for name in timer.names():
        print(f"  {name}: {timer.ms(name):.2f} ms")
