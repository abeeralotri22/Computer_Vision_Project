"""B1: الحروف العربية بخطوتين: (1) شكل الجسم بـ Template Matching، (2) النقاط عددا وموضعا.

الحروف المنفصلة (28) تتشابه بأجسامها وتتميز بالنقاط فقط (ب ت ث ن ي، ج ح خ، ...). نفصل الجسم عن النقاط
بـ Connected Components، نطابق الجسم لنحدد «عائلة» الحرف، ثم نحسم الحرف من عدد النقاط وموضعها فوق الجسم أو تحته.
"""
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .reader import _unit, normalize

LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
FAMILIES = ["بتثني", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ", "فق", "ك", "ل", "م", "ه", "و", "ا"]
FAMILY_OF = {ch: group for group in FAMILIES for ch in group}
# عدد النقاط القياسي (لا نقيسه من الخطوط لأن بعضها يلصق نقطتين ببعض)
DOT_COUNT = dict(zip("بتثجخذزشضظغفقني", (1, 2, 3, 1, 1, 1, 1, 3, 1, 1, 1, 1, 2, 1, 2)))
TASHKEEL = re.compile("[\u064B-\u0652\u0670\u0640]")
ALEF_FORMS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})

MAX_DOT = 0.36          # أكبر بعد للنقطة نسبة لأكبر بعد في الجسم
MIN_DOT_AREA = 0.004    # أصغر مساحة للنقطة نسبة لمربع أكبر بعد في الجسم
ALT_MARGIN = 0.05       # كم يجب أن يتفوق «كل الحبر جسم» على «نقاط منفصلة» لنعتمده
POS_TOLERANCE = 0.35    # فرق الموضع النسبي المقبول مع القالب
FONT = Path(__file__).with_name("fonts") / "DejaVuSans.ttf"


def normalize_word(word):
    """يزيل التشكيل والتطويل ويوحد الألف والياء والتاء المربوطة ويحذف ما ليس من الحروف الـ28."""
    word = TASHKEEL.sub("", word).translate(ALEF_FORMS)
    return "".join(ch for ch in word if ch in LETTERS)


def parts(binary):
    """يفصل صورة ثنائية (الحبر 255) إلى (جسم، نقاط). الجسم mask بحجم الصورة، والنقاط قائمة (cx, cy, w, h).
    النقطة: مكون صغير ومستدير تقريبا. الباقي (حتى لو منفصل مثل شرطة ك) يعد جزءا من الجسم."""
    n, labels, stats, cents = cv2.connectedComponentsWithStats(binary, 8)
    if n < 2:
        return None, []
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    size = max(stats[main, cv2.CC_STAT_WIDTH], stats[main, cv2.CC_STAT_HEIGHT])
    body_ids, dots = [main], []
    for i in range(1, n):
        if i == main:
            continue
        x, y, w, h, area = stats[i]
        round_enough = max(w, h) / max(1, min(w, h)) < 2.6
        if round_enough and max(w, h) <= MAX_DOT * size and area >= MIN_DOT_AREA * size * size:
            dots.append((cents[i][0], cents[i][1], w, h))
        elif area >= MIN_DOT_AREA * size * size:
            body_ids.append(i)
    return np.isin(labels, body_ids).astype(np.uint8) * 255, dots


def dot_features(body, dots):
    """(عدد النقاط، الموضع النسبي): 0 = أعلى الجسم تماما، 1 = أسفله. سالب = فوقه، أكبر من 1 = تحته."""
    if not dots:
        return 0, 0.0
    ys, _ = np.nonzero(body)
    top, height = ys.min(), max(1, ys.max() - ys.min() + 1)
    count = 0
    for _, _, w, h in dots:
        count += 2 if max(w, h) / max(1, min(w, h)) > 1.6 else 1     # نقطتان ملتصقتان تظهران كمكون واحد مستطيل
    return count, float(np.mean([(cy - top) / height for _, cy, _, _ in dots]))


@lru_cache(maxsize=1)
def load_templates():
    data = np.load(Path(__file__).with_name("ar_templates.npz"))
    bodies = _unit(data["bodies"])
    letters = [str(c) for c in data["letters"]]
    rel = {ch: float(r) for ch, r in zip(LETTERS, data["rel"])}
    return bodies, np.array(letters), rel


def body_scores(norm):
    """أفضل NCC للجسم مع كل حرف من الـ28 (القالب الأفضل بين الخطوط)."""
    bodies, letters, _ = load_templates()
    sims = bodies @ _unit(norm[None])[0]
    return {ch: float(sims[letters == ch].max()) for ch in LETTERS}


def dots_factor(letter, count, rel, templates_rel):
    """مدى توافق النقاط المرصودة مع حرف: 1 تام، وأقل عند الاختلاف."""
    want = DOT_COUNT.get(letter, 0)
    if count == want:
        if want and abs(rel - templates_rel[letter]) > POS_TOLERANCE:
            return 0.9
        return 1.0
    if count == 0:                       # ربما ضاعت النقاط (blur): غير مؤكد لا خطأ قاطع
        return 0.93
    return 0.85 if abs(count - want) == 1 else 0.7


def classify_binary(binary):
    """أفضل 3 [(حرف, score)] لصورة ثنائية فيها حرف واحد."""
    body, dots = parts(binary)
    if body is None:
        return [("?", 0.0)]
    scores = body_scores(normalize(body))
    if dots:
        # فرضية بديلة: المكونات الصغيرة جزء من الجسم لا نقاط (شرطة ك الداخلية). نختارها إن طابقت قالبا أفضل بوضوح
        everything = body | (binary > 0).astype(np.uint8) * 255
        alt = body_scores(normalize(everything))
        if max(alt.values()) > max(scores.values()) + ALT_MARGIN:
            scores, dots = alt, []
    count, rel = dot_features(body, dots)
    best = max(scores, key=scores.get)
    family = FAMILY_OF[best]
    _, _, templates_rel = load_templates()
    family_body = max(scores[ch] for ch in family)         # الخطوة 1: العائلة من الجسم
    ranked = {ch: family_body * dots_factor(ch, count, rel, templates_rel) for ch in family}  # الخطوة 2: النقاط
    for ch, s in scores.items():
        if ch not in ranked:
            ranked[ch] = s * 0.9
    top = sorted(ranked.items(), key=lambda t: -t[1])[:3]
    return [(ch, float(s)) for ch, s in top]


CELL_SIZE = 128         # دقة تكبير الخلية قبل العزل (النقاط صغيرة، والتكبير يحفظ شكلها)
OTSU_SCALE = 1.1        # رفع عتبة Otsu 10% يبقي النقاط الباهتة (تجربة: 79% -> 84% دقة)


def cell_to_binary(cell):
    """صورة خلية رمادية -> ثنائية بالحرف ونقاطه (دون المكونات الطويلة الرفيعة الملاصقة للحافة، أي الإطار)."""
    if cell.size == 0:
        return None
    size, k = CELL_SIZE, CELL_SIZE / 96
    big = cv2.resize(cell, (size, size), interpolation=cv2.INTER_CUBIC)
    if int(big.max()) - int(big.min()) < 30:
        return None
    big = cv2.addWeighted(big, 3.0, cv2.GaussianBlur(big, (0, 0), 3), -2.0, 0)
    otsu, _ = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, binary = cv2.threshold(big, otsu * OTSU_SCALE, 255, cv2.THRESH_BINARY_INV)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(binary, 8)
    keep, best, best_score = [], 0, 0.0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if (w > 80 * k and h < 16 * k) or (h > 80 * k and w < 16 * k) or area < 6 * k * k:
            continue                                        # خط الإطار
        keep.append(i)
        score = area / (1 + np.hypot(*(cents[i] - size / 2)) / (12 * k))
        if score > best_score:
            best, best_score = i, score
    if not best:
        return None
    x, y, w, h, _ = stats[best]
    pad = 0.7 * max(w, h)                                    # النقاط تقع قرب الجسم الرئيسي
    near = [i for i in keep if (stats[i][0] + stats[i][2] > x - pad and stats[i][0] < x + w + pad
                                and stats[i][1] + stats[i][3] > y - pad and stats[i][1] < y + h + pad)]
    return (np.isin(labels, near) * 255).astype(np.uint8)


def read_cell(cell):
    """واجهة القراءة نفسها للأحرف الإنكليزية: خلية رمادية -> أفضل 3 مرشحين."""
    binary = cell_to_binary(cell)
    return [("?", 0.0)] if binary is None else classify_binary(binary)
