"""Erosion / Dilation / Opening / Closing و Connected Components Labeling من الصفر."""
import numpy as np


def _offsets(kernel):
    ky, kx = kernel.shape
    return [(y - ky // 2, x - kx // 2) for y in range(ky) for x in range(kx) if kernel[y, x]]


def _shifted(image, dy, dx, fill):
    """الصورة مزاحة بحيث out[y, x] = image[y+dy, x+dx]، والخارج يملأ بـ fill."""
    h, w = image.shape
    out = np.full_like(image, fill)
    ys, ye = max(0, -dy), min(h, h - dy)
    xs, xe = max(0, -dx), min(w, w - dx)
    if ys < ye and xs < xe:
        out[ys:ye, xs:xe] = image[ys + dy:ye + dy, xs + dx:xe + dx]
    return out


def erode(image, kernel):
    """الحد الأدنى تحت النواة. الخارج يعد 'خلفية' لثنائية، و+inf لرمادية (مثل OpenCV)."""
    big = np.iinfo(image.dtype).max if np.issubdtype(image.dtype, np.integer) else np.inf
    out = np.full_like(image, big)
    for dy, dx in _offsets(kernel):
        out = np.minimum(out, _shifted(image, dy, dx, big))
    return out


def dilate(image, kernel):
    low = np.iinfo(image.dtype).min if np.issubdtype(image.dtype, np.integer) else -np.inf
    out = np.full_like(image, low)
    for dy, dx in _offsets(kernel[::-1, ::-1]):     # الانعكاس: dilation تلف حول النواة
        out = np.maximum(out, _shifted(image, dy, dx, low))
    return out


def opening(image, kernel):
    """erosion ثم dilation: يحذف الضوضاء الصغيرة دون تغيير حجم الأجسام الكبيرة."""
    return dilate(erode(image, kernel), kernel)


def closing(image, kernel):
    """dilation ثم erosion: يسد الثقوب والفجوات الصغيرة."""
    return erode(dilate(image, kernel), kernel)


class _UnionFind:
    def __init__(self):
        self.parent = []

    def make(self):
        self.parent.append(len(self.parent))
        return len(self.parent) - 1

    def find(self, a):
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def connected_components(binary, connectivity=8):
    """Two-pass مع Union-Find على الـ runs (مقاطع أفقية متصلة) بدل البكسلات.
    يعيد (n_labels شاملا الخلفية، مصفوفة labels). الترتيب حسب أول ظهور (raster)."""
    img = np.asarray(binary) > 0
    h, w = img.shape
    uf = _UnionFind()
    runs, row_runs = [], []                       # (y, x0, x1, id)
    for y in range(h):
        padded = np.concatenate([[0], img[y].astype(np.int8), [0]])
        edges = np.flatnonzero(np.diff(padded))
        current = []
        for x0, x1 in zip(edges[::2], edges[1::2]):
            rid = uf.make()
            runs.append((y, x0, x1, rid))
            current.append((x0, x1, rid))
        row_runs.append(current)
    slack = 1 if connectivity == 8 else 0
    for y in range(1, h):                         # الباس الأول: ربط runs المتجاورة
        above, j = row_runs[y - 1], 0
        for x0, x1, rid in row_runs[y]:
            while j < len(above) and above[j][1] + slack <= x0:
                j += 1
            k = j
            while k < len(above) and above[k][0] < x1 + slack:
                uf.union(rid, above[k][2])
                k += 1
    labels = np.zeros((h, w), np.int32)           # الباس الثاني: ترقيم نهائي
    names = {}
    for y, x0, x1, rid in runs:
        root = uf.find(rid)
        names.setdefault(root, len(names) + 1)
        labels[y, x0:x1] = names[root]
    return len(names) + 1, labels
