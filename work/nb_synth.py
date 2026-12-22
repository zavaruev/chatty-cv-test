"""Synthetic notebook lines for training the notebook CRNN-CTC reader.

Renders handwritten-style arithmetic expressions with Google Fonts on grid paper,
then applies photo-like degradations. Labels are the exact expression strings.
"""
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = "/w/work/fonts"
CHARS = "0123456789+-*:="
FONTS = [os.path.join(FONT_DIR, f) for f in os.listdir(FONT_DIR) if f.endswith(".ttf")] if os.path.isdir(FONT_DIR) else []


def make_expression(rng):
    op = rng.choice(["+", "-", "*", ":"])
    a = rng.randint(1, 99)
    b = rng.randint(1, 99) if op != ":" else rng.randint(2, 99)
    if op == "+":
        res = a + b
    elif op == "-":
        if a < b:
            a, b = b, a
        res = a - b
    elif op == "*":
        a, b = rng.randint(2, 9), rng.randint(2, 99) if rng.random() < 0.2 else rng.randint(2, 9)
        res = a * b
    else:
        b = rng.randint(2, 12)
        res = rng.randint(2, 99)
        a = b * res
    wrong = rng.random() < 0.3
    if wrong:
        how = rng.random()
        shown = res + rng.choice([-10, -1, 1, 10]) if how < 0.5 else res + rng.choice([-1, 1]) * rng.randint(1, 9)
        if rng.random() < 0.15:
            shown = int(str(res)[::-1]) if res > 9 else res + 1
        shown = max(0, shown)
    else:
        shown = res
    sep = "" if rng.random() < 0.5 else " "
    return f"{a}{sep}{op}{sep}{b}={shown}"


def render_line(text, rng, height=48, max_w=640):
    font_path = rng.choice(FONTS)
    fsize = rng.randint(int(height * 0.7), int(height * 1.1))
    font = ImageFont.truetype(font_path, fsize)
    img = Image.new("L", (max_w, height * 2), 255)
    dr = ImageDraw.Draw(img)
    x = rng.randint(4, 16)
    baseline = int(height * 1.15)
    tilt = rng.uniform(-0.08, 0.08)
    for ch in text:
        y = baseline - int((x) * tilt) + rng.randint(-2, 2)
        dr.text((x, y), ch, font=font, fill=0, anchor="ls" if hasattr(font, "getbbox") else None)
        w = dr.textlength(ch, font=font)
        x += int(w + rng.uniform(-0.12, 0.18) * fsize)
        if ch in "+-*:=":
            x += rng.randint(0, 4)
    arr = np.array(img)
    ys, xs = np.where(arr < 128)
    if len(xs) < 5:
        return None
    crop = arr[max(0, ys.min() - 4):ys.max() + 6, max(0, xs.min() - 4):xs.max() + 6]
    return crop


def paper_background(w, h, rng):
    bg = np.full((h, w, 3), 245, np.uint8)
    step = rng.choice([28, 32, 36])
    grid = (215, 235, 235)  # BGR pale blue
    for x in range(rng.randint(0, step), w, step):
        cv2.line(bg, (x, 0), (x, h), grid, 1)
    for y in range(rng.randint(0, step), h, step):
        cv2.line(bg, (0, y), (w, y), grid, 1)
    if rng.random() < 0.7:
        mx = int(w * rng.uniform(0.55, 0.95))
        cv2.line(bg, (mx, 0), (mx, h), (150, 150, 220), 2)
    return bg


def degrade_line(line_gray, rng):
    """Line crop -> photo-like RGB crop with paper, pen colour, distortions."""
    h, w = line_gray.shape
    paper = paper_background(w + 40, h + 30, rng)
    ink = 255 - line_gray
    colour = rng.choice([(160, 70, 25), (60, 60, 60), (90, 90, 120), (40, 90, 160)])  # BGR
    alpha = ink.astype(np.float32) / 255.0 * rng.uniform(0.6, 1.0)
    y0, x0 = rng.randint(0, 20), rng.randint(0, 20)
    roi = paper[y0:y0 + h, x0:x0 + w].astype(np.float32)
    for c in range(3):
        roi[..., c] = roi[..., c] * (1 - alpha) + colour[c] * alpha
    paper[y0:y0 + h, x0:x0 + w] = roi.astype(np.uint8)
    # lighting gradient + shadow
    yy, xx = np.mgrid[0:paper.shape[0], 0:paper.shape[1]].astype(np.float32)
    g = rng.uniform(0.75, 1.05) + rng.uniform(-0.15, 0.15) * xx / paper.shape[1] + rng.uniform(-0.1, 0.1) * yy / paper.shape[0]
    paper = np.clip(paper.astype(np.float32) * g[..., None], 0, 255).astype(np.uint8)
    # perspective
    ph, pw = paper.shape[:2]
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    j = lambda: rng.uniform(-0.04, 0.04) * min(pw, ph)
    dst = src + np.float32([[j(), j()], [j(), j()], [j(), j()], [j(), j()]])
    M = cv2.getPerspectiveTransform(src, dst)
    paper = cv2.warpPerspective(paper, M, (pw, ph), borderMode=cv2.BORDER_REPLICATE)
    a = rng.uniform(-3, 3)
    M = cv2.getRotationMatrix2D((pw / 2, ph / 2), a, 1.0)
    paper = cv2.warpAffine(paper, M, (pw, ph), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.8:
        paper = cv2.GaussianBlur(paper, (0, 0), rng.uniform(0.3, 1.2))
    n = rng.uniform(1, 6)
    noise = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(paper.shape)
    paper = np.clip(paper + noise * n, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", paper, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(60, 90)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


class SynthLines:
    def __init__(self, size=48, seed=0):
        self.rng = random.Random(seed)
        self.size = size

    def __getitem__(self, i):
        rng = self.rng
        for _ in range(20):
            text = make_expression(rng)
            line = render_line(text, rng)
            if line is not None:
                break
        img = degrade_line(line, rng)
        h, w = img.shape[:2]
        nw = max(8, int(round(w * self.size / h)))
        img = cv2.resize(img, (nw, self.size), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        target = [CHARS.index(c) + 1 for c in text if c in CHARS]
        return img[None], target


if __name__ == "__main__":
    os.makedirs("/w/work/nb_synth", exist_ok=True)
    d = SynthLines()
    for i in range(20):
        img, t = d[i]
        txt = "".join(CHARS[c - 1] for c in t)
        safe = txt.replace(":", "div").replace("*", "mul")
        cv2.imwrite("/w/work/nb_synth/%02d_%s.png" % (i, safe), (img[0] * 255).astype(np.uint8))
    print("wrote 20 samples")
