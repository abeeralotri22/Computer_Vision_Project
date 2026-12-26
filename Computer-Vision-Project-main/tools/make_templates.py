import string
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.reader import normalize

D = "/usr/share/fonts/truetype/"
FONTS = [D + f for f in [
    "liberation/LiberationSans-Bold.ttf", "liberation/LiberationSans-Regular.ttf",
    "dejavu/DejaVuSans-Bold.ttf", "dejavu/DejaVuSans.ttf",
    "freefont/FreeSansBold.ttf", "crosextra/Carlito-Regular.ttf",
    "google-fonts/Poppins-Medium.ttf", "liberation/LiberationSerif-Bold.ttf"]]


def main():
    templates, letters = [], []
    for path in FONTS:
        font = ImageFont.truetype(path, 96)
        for ch in string.ascii_uppercase:
            img = Image.new("L", (160, 160), 0)
            ImageDraw.Draw(img).text((30, 20), ch, font=font, fill=255)
            templates.append(normalize((np.array(img) > 127).astype(np.uint8) * 255))
            letters.append(ch)
    out = Path(__file__).resolve().parents[1] / "ar_wordsearch" / "templates.npz"
    np.savez_compressed(out, images=np.stack(templates), letters=np.array(letters))
    print(len(letters), "templates ->", out)


if __name__ == "__main__":
    main()
