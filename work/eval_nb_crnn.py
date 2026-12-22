"""Evaluate the notebook CRNN on the real dev sheets (line segmentation + recognition)."""
import csv
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/w/work")
from train_nb_crnn import CHARS, CRNN, decode  # noqa: E402
sys.path.insert(0, "/w/solution")
from chattylib import notebook_proc  # noqa: E402

DATA = "/data_local/chatty-cv-test"
H = 48
ckpt = sys.argv[1] if len(sys.argv) > 1 else "/w/work/nb_crnn.pt"
model = CRNN()
model.load_state_dict(torch.load(ckpt, map_location="cpu"))
model.eval()


def read_line(img, y0, y1, x0, x1):
    pad = 3
    crop = img[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
    if crop.size == 0:
        return ""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    nw = max(8, int(round(w * H / h)))
    x = cv2.resize(gray, (nw, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    with torch.no_grad():
        logits = model(torch.from_numpy(x)[None, None])[0].numpy()
    return "".join(CHARS[k - 1] for k in decode(logits) if k <= len(CHARS))


def norm(s):
    return notebook_proc.normalize_text(s)


d = os.path.join(DATA, "data", "notebook", "dev")
labels = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
by = {}
for r in labels:
    by.setdefault(r["sheet"], []).append(r)
tot = exact = 0
sheet_ok = 0
for sheet, rows in sorted(by.items()):
    img = cv2.imread(os.path.join(d, "input", "img", sheet + ".jpg"))
    dimg, mask, lines = notebook_proc.prepare_sheet(img)
    got = [read_line(dimg, *ln) for ln in lines]
    if len(got) == len(rows):
        sheet_ok += 1
    for r, g in zip(rows, got):
        tot += 1
        exact += norm(g) == norm(r["text"])
print(f"sheets with matching line count {sheet_ok}/{len(by)}; lines exact {exact}/{tot}")
