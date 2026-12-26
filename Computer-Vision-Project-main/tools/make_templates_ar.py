"""يولد ar_wordsearch/ar_templates.npz: أجسام الحروف العربية الـ28 (بلا نقاط) من عدة خطوط + موضع نقاطها النسبي.
أداة تطوير (تحتاج Pillow)؛ التطبيق يقرأ الملف الناتج بـ NumPy فقط."""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ar_wordsearch.arabic import FONT, LETTERS, dot_features, parts
from ar_wordsearch.reader import normalize

D = "/usr/share/fonts/truetype/"
FONTS = [str(FONT), D + "dejavu/DejaVuSans-Bold.ttf", D + "dejavu/DejaVuSansCondensed.ttf",
         D + "freefont/FreeSerif.ttf", D + "freefont/FreeSerifBold.ttf", D + "freefont/FreeMono.ttf"]


def glyph(ch, path, size=120):
    # BASIC: يرسم الحرف المنفصل بلا تشكيل متقدم (نتيجة ثابتة مهما كانت مكتبات الجهاز)
    font = ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)
    img = Image.new("L", (240, 240), 0)
    ImageDraw.Draw(img).text((50, 30), ch, font=font, fill=255)
    return (np.array(img) > 127).astype(np.uint8) * 255


def build(fonts=FONTS):
    bodies, letters, rels = [], [], {ch: [] for ch in LETTERS}
    for path in fonts:
        for ch in LETTERS:
            body, dots = parts(glyph(ch, path))
            count, rel = dot_features(body, dots)
            bodies.append(normalize(body))
            letters.append(ch)
            if count:
                rels[ch].append(rel)
    rel = np.array([np.mean(rels[ch]) if rels[ch] else 0.0 for ch in LETTERS], np.float32)
    return np.stack(bodies), np.array(letters), rel


def main():
    bodies, letters, rel = build()
    out = ROOT / "ar_wordsearch" / "ar_templates.npz"
    np.savez_compressed(out, bodies=bodies, letters=letters, rel=rel)
    print(len(letters), "templates ->", out)


if __name__ == "__main__":
    main()
