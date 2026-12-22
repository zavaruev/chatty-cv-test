"""Train the gesture classifier on the public dev split and export ONNX."""
import argparse
import csv
import os
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision.models as tvm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_aug import camera_degrade, geometric  # noqa: E402

ROOT = os.environ.get("CHATTY_DATA", "/w/data/chatty-cv-test-v1/chatty-cv-test")
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def load_split(split):
    d = os.path.join(ROOT, "data", "gestures", split)
    rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    return [(os.path.join(d, "input", "img", r["id"] + ".jpg"), r["gesture"]) for r in rows]


class GestDS(Dataset):
    def __init__(self, items, classes, size, train):
        self.items, self.classes, self.size, self.train = items, classes, size, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, lab = self.items[i]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.resize(img, tuple(self.size), interpolation=cv2.INTER_AREA)
        rng = np.random.default_rng(random.randrange(1 << 30) + i)
        if self.train:
            if rng.random() < 0.5:
                img = img[:, ::-1]
            img = geometric(img, rng, max_rot=10, max_shift=0.08, scale=(0.85, 1.15))
            if rng.random() < 0.7:
                img = camera_degrade(img, rng, strength=float(rng.uniform(0.4, 1.0)))
            img = img.astype(np.float32)
            img *= float(rng.uniform(0.8, 1.2))
            img += float(rng.uniform(-15, 15))
            img = np.clip(img, 0, 255)
        img = img.astype(np.float32)
        img = (img - MEAN) / STD
        return torch.from_numpy(img.transpose(2, 0, 1).copy()), self.classes.index(lab)


def make_model(arch, ncls):
    m = getattr(tvm, arch)(weights="DEFAULT")
    if arch.startswith("mobilenet_v3"):
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, ncls)
    elif arch.startswith("efficientnet_b0"):
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, ncls)
    elif arch.startswith("resnet"):
        m.fc = nn.Linear(m.fc.in_features, ncls)
    return m


def macro_f1(y, p, n):
    f1s = []
    for c in range(n):
        tp = sum(1 for t, q in zip(y, p) if t == c and q == c)
        fp = sum(1 for t, q in zip(y, p) if t != c and q == c)
        fn = sum(1 for t, q in zip(y, p) if t == c and q != c)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f1s)), f1s


def evaluate(model, dl, dev, n):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in dl:
            ys += y.tolist()
            ps += model(x.to(dev)).argmax(1).tolist()
    return macro_f1(ys, ps, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mobilenet_v3_small")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--height", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="/w/work/gestures.onnx")
    ap.add_argument("--ckpt", default="/w/work/gestures.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "16")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    items = load_split("dev")
    classes = sorted(set(c for _, c in items))
    rng = random.Random(123)
    rng.shuffle(items)
    nval = int(0.1 * len(items))
    val_items, tr_items = items[:nval], items[nval:]
    print(f"train {len(tr_items)} val {len(val_items)} classes {classes}")

    tr = GestDS(tr_items, classes, (a.width, a.height), True)
    va = GestDS(val_items, classes, (a.width, a.height), False)
    tr_dl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    va_dl = DataLoader(va, batch_size=128, shuffle=False, num_workers=0)

    model = make_model(a.arch, len(classes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best = -1
    for ep in range(a.epochs):
        model.train()
        tot = n = 0
        for x, y in tr_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        mf, f1s = evaluate(model, va_dl, dev, len(classes))
        print(f"epoch {ep + 1}: loss {tot / n:.4f} val macroF1 {mf:.4f}", flush=True)
        if mf > best:
            best = mf
            torch.save(model.state_dict(), a.ckpt)
    model.load_state_dict(torch.load(a.ckpt))
    print("best val macroF1", best)

    model.cpu().eval()
    dummy = torch.randn(1, 3, a.height, a.width)
    torch.onnx.export(model, dummy, a.out, opset_version=17, dynamo=False, input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    print("saved", a.out)


if __name__ == "__main__":
    main()
