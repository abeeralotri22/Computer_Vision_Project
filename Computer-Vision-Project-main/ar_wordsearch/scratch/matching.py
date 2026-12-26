"""Template Matching: Normalized Cross-Correlation (مكافئ TM_CCOEFF_NORMED) و SSD للمقارنة."""
import numpy as np


def _window_sums(image, h, w):
    """مجاميع نوافذ h×w بالـ Integral Image."""
    ii = np.pad(image, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]


def _correlate(image, template):
    """Cross-correlation عبر FFT (صالحة فقط حيث يوجد تداخل كامل)."""
    H, W = image.shape
    h, w = template.shape
    fh, fw = H + h - 1, W + w - 1
    f = np.fft.rfft2(image, (fh, fw)) * np.conj(np.fft.rfft2(template, (fh, fw)))
    full = np.fft.irfft2(f, (fh, fw))
    return full[:H - h + 1, :W - w + 1]


def ncc(image, template):
    """خريطة NCC بقيم في [-1, 1]. تطرح المتوسط وتقسم على الانحراف المعياري، فلا تتأثر
    بتغير السطوع (I -> aI + b)."""
    image, template = np.asarray(image, np.float64), np.asarray(template, np.float64)
    h, w = template.shape
    n = h * w
    t0 = template - template.mean()
    numerator = _correlate(image, t0)            # مجموع t0 = 0 فلا نحتاج متوسط النافذة
    s1 = _window_sums(image, h, w)
    s2 = _window_sums(image * image, h, w)
    var = np.maximum(s2 - s1 * s1 / n, 0)
    denominator = np.sqrt(var * (t0 * t0).sum())
    out = np.zeros_like(numerator)
    ok = denominator > 1e-9
    out[ok] = numerator[ok] / denominator[ok]
    return out


def ssd(image, template):
    """مجموع مربعات الفروق: sum (I - T)^2 = sum I^2 - 2 sum I·T + sum T^2. (الأقل أفضل)"""
    image, template = np.asarray(image, np.float64), np.asarray(template, np.float64)
    h, w = template.shape
    return _window_sums(image * image, h, w) - 2 * _correlate(image, template) + (template ** 2).sum()
