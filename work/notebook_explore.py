"""Explore the notebook sheets: ink mask, deskew, line segmentation, save line crops.

  python work/notebook_explore.py            # dev sheets
Writes /w/work/nb_lines/<sheet>_<line>.png and prints segmentation stats.
"""
import csv
import os

import cv2
import numpy as np

DATA = "/data_local/chatty-cv-test"
OUT = "/w/work/nb_lines"


def ink_mask(bgr):
    """Dark/coloured pen strokes, ignoring the pale blue grid and the red margin."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    s = hsv[..., 1]
    h = hsv[..., 0]
    # grid: light blue/cyan (high V, moderate S, hue ~90-110 in OpenCV)
    grid = (v > 170) & (s < 160) & (h > 75) & (h < 115)
    # red margin line: hue near 0/180, fairly saturated
    red = ((h < 12) | (h > 168)) & (s > 80)
    pale = (v > 185) & (s < 120)
    mask = ~(grid | red | pale)
    # remove very light leftovers
    mask &= v < 190
    mask = mask.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return mask


def deskew(mask):
    best, best_a = -1, 0.0
    small = cv2.resize(mask, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    for a in np.arange(-12, 12.5, 0.5):
        M = cv2.getRotationMatrix2D((small.shape[1] / 2, small.shape[0] / 2), a, 1.0)
        r = cv2.warpAffine(small, M, (small.shape[1], small.shape[0]), flags=cv2.INTER_NEAREST)
        proj = r.sum(axis=1).astype(np.float64)
        score = float(np.var(np.diff(proj)))
        if score > best:
            best, best_a = score, a
    return best_a


def lines(mask, min_h=18):
    proj = (mask > 0).sum(axis=1)
    thr = max(3, proj.max() * 0.06)
    bands = []
    inb = False
    for y, v in enumerate(proj):
        if v > thr and not inb:
            y0, inb = y, True
        elif v <= thr and inb:
            if y - y0 >= min_h:
                bands.append((y0, y))
            inb = False
    if inb:
        bands.append((y0, len(proj)))
    return bands


def main():
    os.makedirs(OUT, exist_ok=True)
    d = os.path.join(DATA, "data", "notebook", "dev")
    labels = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    by_sheet = {}
    for r in labels:
        by_sheet.setdefault(r["sheet"], []).append(r)
    stats = []
    for sheet, rows in sorted(by_sheet.items()):
        img = cv2.imread(os.path.join(d, "input", "img", sheet + ".jpg"))
        mask = ink_mask(img)
        a = deskew(mask)
        h, w = mask.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        rot = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rmask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
        bands = lines(rmask)
        stats.append((sheet, round(a, 1), len(bands), len(rows)))
        for i, (y0, y1) in enumerate(bands):
            xs = np.where(rmask[y0:y1].sum(axis=0) > 0)[0]
            if len(xs) < 5:
                continue
            x0, x1 = max(0, xs[0] - 5), min(w, xs[-1] + 6)
            cv2.imwrite(os.path.join(OUT, f"{sheet}_{i + 1}.png"), rot[max(0, y0 - 3):y1 + 3, x0:x1])
    print("sheets", len(stats), "mean angle", np.mean([s[1] for s in stats]))
    print("lines found vs labels (first 10):", stats[:10])
    tot_found = sum(s[2] for s in stats)
    tot_lab = sum(s[3] for s in stats)
    print("total lines found", tot_found, "labelled", tot_lab)


if __name__ == "__main__":
    main()
