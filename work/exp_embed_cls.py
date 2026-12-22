"""Frozen-backbone features + linear head experiments for the image classification tasks.

  python work/exp_embed_cls.py gestures
  python work/exp_embed_cls.py teach
"""
import csv
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

DATA = "/data_local/chatty-cv-test"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def backbone(name="mobilenet_v3_small", size=224):
    m = getattr(tvm, name)(weights="DEFAULT")
    feats = nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1))

    class B(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = feats
            self.size = size

        def forward(self, x):
            return self.f(x).flatten(1)

    return B().eval()


@torch.no_grad()
def embed_paths(model, paths, size):
    out = []
    for i in range(0, len(paths), 32):
        batch = []
        for p in paths[i:i + 32]:
            im = cv2.imread(p)
            if im is None:
                im = np.zeros((size, size, 3), np.uint8)
            im = cv2.resize(im, (size, size)).astype(np.float32) / 255.0
            batch.append(((im - MEAN) / STD).transpose(2, 0, 1))
        out.append(model(torch.from_numpy(np.stack(batch).astype(np.float32))).numpy())
    return np.concatenate(out)


def gestures_exp():
    classes = ["call", "dislike", "fist", "like", "no_gesture", "ok", "one", "palm", "peace", "point"]
    res = {}
    for split in ["dev", "test"]:
        d = os.path.join(DATA, "data", "gestures", split)
        rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
        res[split] = [(r["id"], os.path.join(d, "input", "img", r["id"] + ".jpg"), r["gesture"]) for r in rows]
    model = backbone(size=224)
    for size in [224]:
        Xd = embed_paths(model, [p for _, p, _ in res["dev"]], size)
        Xt = embed_paths(model, [p for _, p, _ in res["test"]], size)
        yd = [y for _, _, y in res["dev"]]
        yt = [y for _, _, y in res["test"]]
        for C in [0.003, 0.01, 0.1, 1.0]:
            clf = LogisticRegression(C=C, max_iter=4000).fit(Xd, yd)
            pt = clf.predict(Xt)
            gest = [c for c in classes if c != "no_gesture"]
            f1 = f1_score(yt, pt, labels=gest, average="macro")
            palm = f1_score(yt, pt, labels=["palm"], average="micro")
            nog = [i for i, t in enumerate(yt) if t == "no_gesture"]
            false = sum(pt[i] != "no_gesture" for i in nog) / len(nog)
            print(f"size {size} C {C}: macroF1 {f1:.4f} palmF1 {palm:.4f} falseNoGesture {false:.4f}")


def teach_exp():
    d = os.path.join(DATA, "data", "teach", "dev", "input")
    train = {}
    for lab in sorted(os.listdir(os.path.join(d, "train"))):
        train[lab] = [os.path.join(d, "train", lab, f) for f in sorted(os.listdir(os.path.join(d, "train", lab)))]
    labels = list(csv.DictReader(open(os.path.join(DATA, "data", "teach", "dev", "labels.csv"), encoding="utf-8")))
    img = [(r["id"], os.path.join(d, "img", r["id"] + ".jpg"), r["label"]) for r in labels]
    model = backbone(size=224)
    P, plab = [], []
    for lab, paths in train.items():
        z = embed_paths(model, paths, 224).mean(0)
        P.append(z / np.linalg.norm(z))
        plab.append(lab)
    P = np.stack(P)
    Z = embed_paths(model, [p for _, p, _ in img], 224)
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    sim = Z @ P.T
    truth = [t for _, _, t in img]
    pred = [plab[i] for i in sim.argmax(1)]
    best = sim.max(1)
    for thr in [0.2, 0.3, 0.4, 0.5, 0.6]:
        ka = np.mean([p == t for p, t, b in zip(pred, truth, best) if t != "unknown" and b >= thr])
        ua = np.mean([b >= thr for p, t, b in zip(pred, truth, best) if t == "unknown"])
        print(f"thr {thr}: known acc {ka:.3f} unknown accepted {ua:.3f}")


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "gestures":
        gestures_exp()
    elif task == "teach":
        teach_exp()
