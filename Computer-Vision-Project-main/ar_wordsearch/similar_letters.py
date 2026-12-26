import cv2
import numpy as np

from .reader import normalize, tail_score

TAIL_MIN = 0.052
D_STEM = 0.93
K_LEFT = 0.3
G_BAR = 0.18


def shape(mask):
    ys, xs = np.nonzero(mask)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return cv2.resize(crop, (24, 24), interpolation=cv2.INTER_LINEAR) > 110


def left_column(ink):
    return float(ink[:, :8].mean(axis=0).max())


def left_waist(ink):
    return float(ink[9:15, :7].mean())


def left_corners(ink):
    return float(min(ink[:2, :3].mean(), ink[-2:, :3].mean()))


def inner_bar(ink):
    return float(ink[10:16, 13:21].mean())


def decide(letter, mask):
    if letter in ("K", "X"):
        return "K" if left_waist(shape(mask)) > K_LEFT else "X"
    if letter in ("C", "G"):
        return "G" if inner_bar(shape(mask)) > G_BAR else "C"
    if letter in ("O", "Q", "D"):
        ink = shape(mask)
        if left_column(ink) > D_STEM and (letter == "D" or left_corners(ink) > 0):
            return "D"
        return "Q" if tail_score(normalize(mask)) > TAIL_MIN else "O"
    return letter


def refine(mask, top):
    if mask is None or top[0][0] == "?":
        return top
    first, score = top[0]
    right = decide(first, mask)
    if right == first:
        return top
    other = (first, dict(top).get(right, score - 0.01))
    rest = [t for t in top[1:] if t[0] != right]
    return ([(right, score), other] + rest)[:3]
