"""عرض نص غير لاتيني (عربي) على الصورة: cv2.putText لا يعرف الحروف العربية.
الحروف تُرسم منفصلة من اليمين إلى اليسار بخط DejaVu المرفق، وهو نفس شكل حروف الشبكة المطبوعة."""
import cv2
import numpy as np

from .arabic import FONT

_fonts = {}


def is_ascii(text):
    return text.isascii()


def _font(size):
    from PIL import ImageFont
    if size not in _fonts:
        _fonts[size] = ImageFont.truetype(str(FONT), size, layout_engine=ImageFont.Layout.BASIC)
    return _fonts[size]


def _letters(text):
    return list(text)[::-1]


def _pixel_size(scale):
    return max(8, int(round(34 * scale)))


def text_width(text, scale, thick=1):
    if is_ascii(text):
        return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]
    font = _font(_pixel_size(scale))
    gap = _pixel_size(scale) * 0.12
    return int(sum(font.getlength(ch) for ch in text) + gap * (len(text) - 1))


def put_text(image, text, org, scale, color, thick=1):
    """مثل cv2.putText: org هو الركن السفلي الأيسر (خط الأساس)."""
    if is_ascii(text):
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
        return
    from PIL import Image, ImageDraw
    size = _pixel_size(scale)
    font = _font(size)
    width = text_width(text, scale)
    x0, y0 = int(org[0]), int(org[1] - size)
    h, w = image.shape[:2]
    x1, y1 = min(w, x0 + width + 4), min(h, y0 + int(size * 1.4))
    x0, y0 = max(0, x0), max(0, y0)
    if x1 <= x0 or y1 <= y0:
        return
    mask = Image.new("L", (x1 - x0, y1 - y0), 0)
    draw = ImageDraw.Draw(mask)
    x = 0.0
    for ch in _letters(text):
        draw.text((x, 0), ch, font=font, fill=255)
        x += font.getlength(ch) + size * 0.12
    alpha = (np.asarray(mask, np.float32) / 255.0)[..., None]
    roi = image[y0:y1, x0:x1]
    roi[:] = (roi * (1 - alpha) + np.float32(color) * alpha).astype(np.uint8)
