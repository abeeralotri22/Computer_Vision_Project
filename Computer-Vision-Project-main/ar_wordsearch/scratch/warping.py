"""Inverse Warping مع Bilinear Interpolation، بتجميع NumPy (دون Loops على البكسلات)."""
import numpy as np


def bilinear_sample(image, xs, ys):
    """قيمة الصورة عند إحداثيات كسرية. البكسلات خارج الصورة تعد صفرا (Constant border)."""
    h, w = image.shape[:2]
    x0, y0 = np.floor(xs).astype(np.int64), np.floor(ys).astype(np.int64)
    fx, fy = xs - x0, ys - y0
    if image.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]

    def at(x, y):
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        out = image[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)].astype(np.float64)
        return out * (inside[..., None] if image.ndim == 3 else inside)

    return ((1 - fx) * (1 - fy) * at(x0, y0) + fx * (1 - fy) * at(x0 + 1, y0)
            + (1 - fx) * fy * at(x0, y0 + 1) + fx * fy * at(x0 + 1, y0 + 1))


def warp_perspective(image, H, size):
    """size = (width, height). H تحول من المصدر إلى الهدف كما في cv2.warpPerspective.
    Inverse warping: لكل بكسل في الهدف نسأل «من أين يأتي في المصدر؟» فلا تبقى ثقوب."""
    width, height = size
    inv = np.linalg.inv(np.asarray(H, np.float64))
    gx, gy = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    denom = inv[2, 0] * gx + inv[2, 1] * gy + inv[2, 2]
    sx = (inv[0, 0] * gx + inv[0, 1] * gy + inv[0, 2]) / denom
    sy = (inv[1, 0] * gx + inv[1, 1] * gy + inv[1, 2]) / denom
    out = bilinear_sample(image, sx, sy)
    if np.issubdtype(image.dtype, np.integer):
        out = np.clip(np.rint(out), 0, np.iinfo(image.dtype).max)
    return out.astype(image.dtype)
