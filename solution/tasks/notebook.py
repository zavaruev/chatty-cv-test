"""notebook: read handwritten arithmetic lines from a photographed sheet.

For every sheet: ink mask, deskew, line segmentation, CRNN+CTC recognition,
then parse each line and check whether the written answer is correct.
"""
import os

import cv2
import numpy as np

from chattylib import common, nn, notebook_proc

CHARS = "0123456789+-*:="
H = 48
MAXW = 900


def read_line(img, y0, y1, x0, x1):
    pad = 3
    crop = img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    if crop.size == 0:
        return ""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h, w = gray.shape
    nw = max(8, min(MAXW, int(round(w * H / h))))
    x = cv2.resize(gray, (nw, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    logits = nn.run("nb_crnn.onnx", {"input": x[None, None]}, threads=2)[0][0]
    idx = logits.argmax(-1)
    out, prev = [], -1
    for k in idx:
        if k != prev and k != 0 and k <= len(CHARS):
            out.append(CHARS[k - 1])
        prev = k
    return "".join(out)


def main(inp, out, variant="av"):
    common.read_meta(inp)
    names = common.list_images(inp)
    rows = []
    for name in names:
        sheet = common.image_id(name)
        img = common.read_image(os.path.join(inp, "img", name))
        dimg, mask, lines = notebook_proc.prepare_sheet(img)
        if not lines:
            continue
        texts = [read_line(dimg, *ln) for ln in lines]
        # merge fragments: a band without "=" right next to another without "="
        merged = []
        i = 0
        while i < len(lines):
            y0, y1, x0, x1 = lines[i]
            txt = texts[i]
            j = i
            while "=" not in txt and j + 1 < len(lines) and "=" not in texts[j + 1] and lines[j + 1][0] - y1 < 0.8 * (y1 - y0):
                j += 1
                y1 = lines[j][1]
                x0 = min(x0, lines[j][2])
                x1 = max(x1, lines[j][3])
                txt = read_line(dimg, y0, y1, x0, x1)
            if len(txt) >= 2:
                merged.append((y0, y1, x0, x1, txt))
            i = j + 1
        for ln, (y0, y1, x0, x1, txt) in enumerate(merged, 1):
            t, ok = notebook_proc.parse_and_check(txt)
            rows.append([sheet, ln, t, ok])
    common.write_csv(out, ["sheet", "line", "text", "correct"], rows)
    return 0
