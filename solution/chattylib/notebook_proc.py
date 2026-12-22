"""Notebook sheet processing: ink mask, deskew, line segmentation, arithmetic parsing."""
import re

import cv2
import numpy as np

NORM_MAP = {"×": "*", "·": "*", "x": "*", "X": "*", "−": "-", "–": "-", "÷": ":", "/": ":"}


def ink_mask(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    m = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 18)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    h = m.shape[0]
    for i in range(1, n):
        x, y, w, hh, area = stats[i]
        if hh > 0.5 * h and w < 12:           # red margin / vertical rule
            m[lab == i] = 0
        elif area < 8:
            m[lab == i] = 0
    return m


def deskew(mask):
    small = cv2.resize(mask, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
    best, best_a = -1.0, 0.0
    h, w = small.shape
    for a in np.arange(-12, 12.5, 0.5):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0)
        r = cv2.warpAffine(small, M, (w, h), flags=cv2.INTER_NEAREST)
        score = float(np.var(np.diff(r.sum(axis=1).astype(np.float64))))
        if score > best:
            best, best_a = score, float(a)
    return best_a


def segment_lines(mask, min_chars=2):
    """Cluster connected components into text lines by vertical centre.

    Returns list of (y0, y1, x0, x1) sorted top to bottom.
    """
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 12 or h < 4 or w < 2:
            continue
        comps.append((float(cent[i][1]), x, y, w, h))
    if not comps:
        return []
    comps.sort()
    heights = [c[4] for c in comps]
    med_h = float(np.median(heights))
    lines = []
    cur = [comps[0]]
    for c in comps[1:]:
        if c[0] - np.mean([q[0] for q in cur]) > 0.65 * med_h:
            lines.append(cur)
            cur = [c]
        else:
            cur.append(c)
    lines.append(cur)
    out = []
    for ln in lines:
        if len(ln) < min_chars:
            continue
        ys0 = min(c[2] for c in ln)
        ys1 = max(c[2] + c[4] for c in ln)
        xs0 = min(c[1] for c in ln)
        xs1 = max(c[1] + c[3] for c in ln)
        out.append((ys0, ys1, xs0, xs1))
    out.sort()
    return out


def prepare_sheet(bgr):
    """Returns (deskewed image, mask, line boxes)."""
    mask = ink_mask(bgr)
    a = deskew(mask)
    h, w = mask.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
    img = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    rmask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
    return img, rmask, segment_lines(rmask)


def normalize_text(s):
    for k, v in NORM_MAP.items():
        s = s.replace(k, v)
    return re.sub(r"\s+", "", s)


_SAFE = re.compile(r"^[0-9+\-*:()]+$")


def parse_and_check(text):
    """'a+b=c' -> (normalized text, 0/1 correct or 0 if unparseable)."""
    t = normalize_text(text)
    if t.count("=") != 1:
        return t, 0
    lhs, rhs = t.split("=")
    if not _SAFE.match(lhs) or not rhs.isdigit() or not lhs:
        return t, 0
    try:
        val = eval(lhs.replace(":", "//"), {"__builtins__": {}}, {})
    except Exception:
        return t, 0
    return t, int(int(val) == int(rhs))
