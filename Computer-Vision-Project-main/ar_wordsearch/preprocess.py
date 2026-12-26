import cv2
import numpy as np


def downscale(frame, max_width=640):
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame, 1.0
    scale = max_width / w
    small = cv2.resize(frame, (max_width, round(h * scale)), interpolation=cv2.INTER_AREA)
    return small, scale


def to_gray(frame):
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def denoise(gray, method="gaussian"):
    if method == "none":
        return gray
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (3, 3), 0)
    if method == "median":
        return cv2.medianBlur(gray, 3)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, 7, 50, 50)
    raise ValueError(f"Unknown method: {method}")


def binarize(gray, method="adaptive", block=31, c=10):
    if method == "otsu":
        _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return out
    if method == "adaptive":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, block, c)
    raise ValueError(f"Unknown method: {method}")


def motion_blur(image, length=9, angle=0.0):
    if length <= 1:
        return image.copy()
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1
    center = ((length - 1) / 2, (length - 1) / 2)
    rot = cv2.getRotationMatrix2D(center, angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (length, length))
    kernel /= kernel.sum()
    return cv2.filter2D(image, -1, kernel)
