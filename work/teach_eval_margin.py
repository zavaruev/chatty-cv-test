"""Evaluate unknown-rejection rules for the fine-tuned teach embedding (dev/test).

  python work/teach_eval_margin.py
"""
import csv
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/w/work")
from train_teach_embed import Net, SIZE, MEAN, STD  # noqa: E402

DATA = "/data_local/chatty-cv-test"
dev = "cuda" if torch.cuda.is_available() else "cpu"
net = Net(12).to(dev)
net.load_state_dict(torch.load("/w/work/teach_embed_ft.pt"))
net.eval()


@torch.no_grad()
def embed(paths):
    out = []
    for i in range(0, len(paths), 32):
        batch = []
        for p in paths[i:i + 32]:
            im = cv2.imread(p)
            if im is None:
                im = np.zeros((SIZE, SIZE, 3), np.uint8)
            im = cv2.cvtColor(cv2.resize(im, (SIZE, SIZE)), cv2.COLOR_BGR2RGB).astype(np.float32)
            batch.append(((im - MEAN) / STD).transpose(2, 0, 1))
        out.append(net.embed(torch.from_numpy(np.stack(batch)).to(dev)).cpu().numpy())
    z = np.concatenate(out)
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)


for split in ["dev", "test"]:
    d = os.path.join(DATA, "data", "teach", split)
    train = {}
    for lab in sorted(os.listdir(os.path.join(d, "input", "train"))):
        train[lab] = [os.path.join(d, "input", "train", lab, f) for f in sorted(os.listdir(os.path.join(d, "input", "train", lab)))]
    labels = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    q = [(r["id"], os.path.join(d, "input", "img", r["id"] + ".jpg"), r["label"]) for r in labels]
    P, plab = [], []
    for lab, paths in train.items():
        z = embed(paths).mean(0)
        P.append(z / np.linalg.norm(z))
        plab.append(lab)
    P = np.stack(P)
    Z = embed([p for _, p, _ in q])
    sim = Z @ P.T
    srt = np.sort(sim, axis=1)
    best, second = srt[:, -1], srt[:, -2]
    pred = [plab[i] for i in sim.argmax(1)]
    truth = [t for _, _, t in q]
    known = np.array([t != "unknown" for t in truth])
    print(f"== {split}: top1 no rejection known {np.mean([p == t for p, t, k in zip(pred, truth, known) if k]):.3f}",
          flush=True)
    print("  abs thr rule:")
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        acc = np.array([(p if b >= t else "unknown") == tr for p, tr, b in zip(pred, truth, best)])
        ka = acc[known].mean()
        ua = np.mean([b >= t for b, k in zip(best, known) if not k])
        print(f"    t {t}: known {ka:.3f} unknown accepted {ua:.3f}")
    print("  margin rule (best-second):")
    for m in [0.02, 0.05, 0.1, 0.15, 0.2]:
        acc = np.array([(p if (b - s) >= m else "unknown") == tr for p, tr, b, s in zip(pred, truth, best, second)])
        ka = acc[known].mean()
        ua = np.mean([(b - s) >= m for b, s, k in zip(best, second, known) if not k])
        print(f"    m {m}: known {ka:.3f} unknown accepted {ua:.3f}")
