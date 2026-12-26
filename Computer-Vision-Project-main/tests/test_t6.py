import cv2
import numpy as np
import pytest

from ar_wordsearch.scratch import (closing, connected_components, dilate, dlt, erode, ncc,
                                   opening, project, ransac_homography, ssd, warp_perspective)


def scene():
    rng = np.random.default_rng(1)
    img = (rng.random((120, 160)) * 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (0, 0), 1.5)


H_TRUE = np.array([[1.1, 0.2, 10.0], [-0.15, 0.95, 5.0], [0.0006, 0.0003, 1.0]])


def test_dlt_matches_opencv():
    rng = np.random.default_rng(0)
    src = rng.random((30, 2)) * 400
    dst = project(src, H_TRUE) + rng.normal(0, 0.3, (30, 2))
    ours = dlt(src, dst)
    cv = cv2.findHomography(src, dst, 0)[0]
    assert np.abs(project(src, ours) - project(src, cv)).max() < 0.1


def design_matrix_condition(src, dst, normalize):
    from ar_wordsearch.scratch.homography import normalization
    T1, T2 = (normalization(src), normalization(dst)) if normalize else (np.eye(3), np.eye(3))
    p, q = project(src, T1), project(dst, T2)
    x, y, u, v = p[:, 0], p[:, 1], q[:, 0], q[:, 1]
    z, o = np.zeros(len(x)), np.ones(len(x))
    A = np.vstack([np.stack([-x, -y, -o, z, z, z, u * x, u * y, u], 1),
                   np.stack([z, z, z, -x, -y, -o, v * x, v * y, v], 1)])
    s = np.linalg.svd(A, compute_uv=False)
    return s[0] / s[-2]


def test_dlt_normalization_is_needed():
    rng = np.random.default_rng(0)
    src = rng.random((8, 2)) * 1500 + 3000          # إحداثيات بعيدة عن الأصل
    dst = project(src, H_TRUE) + rng.normal(0, 2.0, (8, 2))
    assert design_matrix_condition(src, dst, False) > 1e4 * design_matrix_condition(src, dst, True)
    good = np.abs(project(src, dlt(src, dst)) - dst).mean()
    bad = np.abs(project(src, dlt(src, dst, normalize=False)) - dst).mean()
    assert good < bad


def test_ransac_survives_outliers():
    rng = np.random.default_rng(2)
    src = rng.random((100, 2)) * 400
    dst = project(src, H_TRUE) + rng.normal(0, 0.3, (100, 2))
    dst[:35] = rng.random((35, 2)) * 500
    H, mask = ransac_homography(src, dst, threshold=2.0)
    assert mask[35:].mean() > 0.95 and mask[:35].mean() < 0.1
    assert np.abs(project(src[35:], H) - project(src[35:], H_TRUE)).max() < 1.5


def test_warp_matches_opencv():
    img = scene()
    ours = warp_perspective(img, H_TRUE, (200, 150))
    cv = cv2.warpPerspective(img, H_TRUE, (200, 150), flags=cv2.INTER_LINEAR)
    diff = np.abs(ours.astype(int) - cv.astype(int))[2:-2, 2:-2]
    assert diff.mean() < 0.3 and diff.max() <= 3


def test_warp_color_shape():
    out = warp_perspective(np.dstack([scene()] * 3), H_TRUE, (80, 60))
    assert out.shape == (60, 80, 3)


def test_ncc_matches_opencv_and_is_light_invariant():
    img = scene()
    tpl = img[40:70, 50:90]
    ours = ncc(img, tpl)
    cv = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    assert ours.shape == cv.shape and np.abs(ours - cv).max() < 1e-3
    # إضاءة غير متجانسة (تدرج من الداكن إلى الفاتح): NCC يثبت و SSD يضيع
    lit = img + np.linspace(0, 150, img.shape[1])[None, :]
    assert np.unravel_index(ncc(lit, tpl).argmax(), ours.shape) == (40, 50)
    assert np.unravel_index(ssd(lit, tpl).argmin(), ours.shape) != (40, 50)


@pytest.mark.parametrize("shape", [cv2.MORPH_RECT, cv2.MORPH_ELLIPSE, cv2.MORPH_CROSS])
def test_morphology_matches_opencv(shape):
    rng = np.random.default_rng(3)
    binary = ((cv2.GaussianBlur(rng.random((90, 90)).astype(np.float32), (0, 0), 2) > 0.5) * 255).astype(np.uint8)
    gray = scene()
    k = cv2.getStructuringElement(shape, (5, 5))
    for image in (binary, gray):
        assert (erode(image, k) == cv2.erode(image, k)).all()
        assert (dilate(image, k) == cv2.dilate(image, k)).all()
        assert (opening(image, k) == cv2.morphologyEx(image, cv2.MORPH_OPEN, k)).all()
        assert (closing(image, k) == cv2.morphologyEx(image, cv2.MORPH_CLOSE, k)).all()


def canonical(labels):
    """إعادة ترقيم حسب أول ظهور لمقارنة تقسيمين بغض النظر عن أسماء الـ labels."""
    out, seen = np.zeros_like(labels), {}
    for v in labels.ravel():
        if v and v not in seen:
            seen[v] = len(seen) + 1
    for v, k in seen.items():
        out[labels == v] = k
    return out


@pytest.mark.parametrize("connectivity", [4, 8])
def test_connected_components_match_opencv(connectivity):
    rng = np.random.default_rng(4)
    binary = ((rng.random((60, 80)) > 0.62) * 255).astype(np.uint8)
    n, labels = connected_components(binary, connectivity)
    n_cv, labels_cv = cv2.connectedComponents(binary, connectivity=connectivity)
    assert n == n_cv and (canonical(labels) == canonical(labels_cv)).all()
