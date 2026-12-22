"""Augmentation that mimics (and extends) the Chatty robot camera pipeline.

The archive ships the real camera model in build/robot_camera.py; at training time we
re-degrade the already-degraded crops with randomized parameters, drawn wider than the
public `candidate` profile so the model is robust to the hidden profile too.
"""
import cv2
import numpy as np


def sample(rng, lo_hi):
    return float(rng.uniform(*lo_hi))


_GRID = {}


def _grid(h, w):
    key = (h, w)
    if key not in _GRID:
        ys, xs = np.mgrid[0:h, 0:w]
        _GRID[key] = ys.astype(np.float32), xs.astype(np.float32)
    return _GRID[key]


def camera_degrade(img, rng, strength=1.0):
    """img: BGR uint8 (any size). Returns BGR uint8, same size."""
    h, w = img.shape[:2]
    x = img.astype(np.float32)

    # 1. slight barrel distortion around the face centre
    k1 = sample(rng, (-0.25, 0.02)) * strength
    if abs(k1) > 0.02:
        f = np.hypot(w, h) / 2
        cx, cy = (w - 1) / 2, (h - 1) / 2
        ys, xs = _grid(h, w)
        xn, yn = (xs - cx) / f, (ys - cy) / f
        r2 = xn * xn + yn * yn
        s = 1 - k1 * r2
        mapx = (xn * s * f + cx).astype(np.float32)
        mapy = (yn * s * f + cy).astype(np.float32)
        x = cv2.remap(x, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # 2. focus blur + motion smear
    sigma = sample(rng, (0.0, 1.6)) * strength
    if sigma > 0.1:
        x = cv2.GaussianBlur(x, (0, 0), sigma)
    L = int(round(sample(rng, (0, 4)) * strength))
    if L >= 2:
        k = np.zeros((L, L), np.float32)
        k[L // 2, :] = 1.0 / L
        ang = sample(rng, (0, 180))
        rot = cv2.getRotationMatrix2D(((L - 1) / 2, (L - 1) / 2), ang, 1.0)
        k = cv2.warpAffine(k, rot, (L, L))
        k /= max(k.sum(), 1e-6)
        x = cv2.filter2D(x, -1, k)

    # 3. exposure / white balance
    gain = sample(rng, (0.6, 1.5))
    x *= gain
    wb = sample(rng, (0.85, 1.15))
    x[..., 0] *= wb
    x[..., 2] *= 2.0 - wb
    clip = sample(rng, (0.85, 1.0))
    x = np.minimum(x / clip, 255.0)

    # 4. sensor noise
    sig = sample(rng, (0.0, 7.0)) * strength
    if sig > 0.1:
        n = rng.standard_normal(x.shape, dtype=np.float32)
        x = x + n * sig * np.sqrt(np.clip(x, 4, 255) / 127.5)
    x = np.clip(x, 0, 255).astype(np.uint8)

    # 5. JPEG
    q = int(sample(rng, (40, 95)))
    ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def geometric(img, rng, max_rot=8.0, max_shift=0.05, scale=(0.92, 1.08)):
    h, w = img.shape[:2]
    ang = sample(rng, (-max_rot, max_rot))
    sc = sample(rng, scale)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[0, 2] += sample(rng, (-max_shift, max_shift)) * w
    M[1, 2] += sample(rng, (-max_shift, max_shift)) * h
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
