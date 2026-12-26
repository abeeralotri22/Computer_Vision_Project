"""Homography: خوارزمية DLT مع Coordinate Normalization، ونسخة RANSAC تتحمل الـ Outliers."""
import numpy as np


def normalization(pts):
    """مصفوفة T: تنقل المركز إلى (0,0) وتجعل متوسط البعد عن المركز sqrt(2) (Hartley).
    بدونها تصبح أعمدة A بأحجام مختلفة جدا (x*x ~ 1e6 مقابل 1) فيسوء شرط المصفوفة."""
    pts = np.asarray(pts, np.float64)
    c = pts.mean(axis=0)
    d = np.linalg.norm(pts - c, axis=1).mean()
    s = np.sqrt(2) / d if d > 0 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def to_h(pts):
    pts = np.asarray(pts, np.float64)
    return np.hstack([pts, np.ones((len(pts), 1))])


def project(pts, H):
    q = to_h(pts) @ np.asarray(H, np.float64).T
    return q[:, :2] / q[:, 2:3]


def dlt(src, dst, normalize=True):
    """يحل dst ~ H·src من 4 نقاط أو أكثر. كل نقطة تعطي معادلتين، والحل هو أصغر singular vector."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if len(src) < 4:
        raise ValueError("DLT needs at least 4 correspondences")
    T1, T2 = (normalization(src), normalization(dst)) if normalize else (np.eye(3), np.eye(3))
    p, q = project(src, T1), project(dst, T2)
    x, y, u, v = p[:, 0], p[:, 1], q[:, 0], q[:, 1]
    zeros, ones = np.zeros(len(x)), np.ones(len(x))
    rows_u = np.stack([-x, -y, -ones, zeros, zeros, zeros, u * x, u * y, u], axis=1)
    rows_v = np.stack([zeros, zeros, zeros, -x, -y, -ones, v * x, v * y, v], axis=1)
    A = np.vstack([rows_u, rows_v])
    h = np.linalg.svd(A)[2][-1]
    H = np.linalg.inv(T2) @ h.reshape(3, 3) @ T1
    return H / H[2, 2]


def _degenerate(pts):
    """ثلاث نقاط على استقامة واحدة تجعل المسألة غير محددة."""
    for i in range(4):
        a, b, c = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
        if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 1e-6:
            return True
    return False


def ransac_homography(src, dst, threshold=3.0, confidence=0.995, max_iters=2000, seed=0):
    """يعيد (H, inlier_mask). عدد التكرارات يتكيف: N = log(1-p) / log(1-w^4)."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    n = len(src)
    rng = np.random.default_rng(seed)
    best_H, best_mask, best_count = None, np.zeros(n, bool), 0
    iters, i = max_iters, 0
    while i < iters:
        i += 1
        idx = rng.choice(n, 4, replace=False)
        if _degenerate(src[idx]) or _degenerate(dst[idx]):
            continue
        H = dlt(src[idx], dst[idx])
        with np.errstate(all="ignore"):
            err = np.linalg.norm(project(src, H) - dst, axis=1)
        mask = err < threshold
        if mask.sum() > best_count:
            best_H, best_mask, best_count = H, mask, int(mask.sum())
            w = best_count / n
            if w >= 1.0:
                break
            iters = min(max_iters, int(np.ceil(np.log(1 - confidence) / np.log(1 - w ** 4 + 1e-12))))
    if best_H is None or best_count < 4:
        return None, best_mask
    # تحسين نهائي: نعيد الحل على كل الـ inliers (least squares)
    H = dlt(src[best_mask], dst[best_mask])
    with np.errstate(all="ignore"):
        mask = np.linalg.norm(project(src, H) - dst, axis=1) < threshold
    return H, mask
