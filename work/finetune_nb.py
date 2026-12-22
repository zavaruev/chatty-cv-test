"""Fine-tune the notebook CRNN on the real dev lines (labels available) + synthetic lines.

  python work/finetune_nb.py --steps 800
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/w/work")
sys.path.insert(0, "/w/solution")
from nb_synth import CHARS, SynthLines  # noqa: E402
from train_nb_crnn import CRNN, collate  # noqa: E402
from chattylib import notebook_proc  # noqa: E402

DATA = "/data_local/chatty-cv-test"
H = 48


def real_lines():
    d = os.path.join(DATA, "data", "notebook", "dev")
    labels = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    by = {}
    for r in labels:
        by.setdefault(r["sheet"], []).append(r)
    out = []
    for sheet, rows in sorted(by.items()):
        img = cv2.imread(os.path.join(d, "input", "img", sheet + ".jpg"))
        dimg, mask, lines = notebook_proc.prepare_sheet(img)
        if len(lines) != len(rows):
            continue
        for (y0, y1, x0, x1), r in zip(lines, rows):
            pad = 3
            crop = dimg[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
            if crop.size == 0:
                continue
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            h, w = g.shape
            nw = max(8, int(round(w * H / h)))
            g = cv2.resize(g, (nw, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            txt = notebook_proc.normalize_text(r["text"])
            tgt = [CHARS.index(c) + 1 for c in txt if c in CHARS]
            if tgt:
                out.append((g, tgt))
    return out


class MixDS(Dataset):
    def __init__(self, reals, n, seed=5):
        self.reals = reals
        self.syn = SynthLines(48, seed)
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.reals and i % 2 == 0:
            g, t = self.reals[(i // 2) % len(self.reals)]
            return g[None], t
        return self.syn[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--init", default="/w/work/nb_crnn.pt")
    ap.add_argument("--out", default="/w/work/nb_crnn.onnx")
    ap.add_argument("--ckpt", default="/w/work/nb_crnn_ft.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    reals = real_lines()
    print("real lines", len(reals), flush=True)
    ds = MixDS(reals, 100000)
    dl = DataLoader(ds, batch_size=a.batch, num_workers=4, collate_fn=collate, persistent_workers=True)
    model = CRNN()
    model.load_state_dict(torch.load(a.init))
    model.to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    step = 0
    model.train()
    while step < a.steps:
        for x, ilen, t, tl in dl:
            x, t = x.to(a.device), t.to(a.device)
            opt.zero_grad()
            lp = model(x).log_softmax(-1).permute(1, 0, 2)
            loss = ctc(lp, t, ilen, tl)
            loss.backward()
            opt.step()
            step += 1
            if step % 100 == 0:
                print("step", step, "loss", round(loss.item(), 4), flush=True)
            if step >= a.steps:
                break
    torch.save(model.state_dict(), a.ckpt)
    model.cpu().eval()
    torch.onnx.export(model, torch.randn(1, 1, 48, 320), a.out, opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch", 3: "width"}, "logits": {0: "batch", 1: "time"}})
    print("saved", a.out)


if __name__ == "__main__":
    main()
