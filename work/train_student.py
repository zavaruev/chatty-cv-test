"""Train a tiny CNN student for age/mood, optionally distilled from a teacher's soft labels.

  python work/train_student.py --task age --size 96 --epochs 30
  python work/train_student.py --task mood --size 96 --epochs 30 --teacher /w/work/hse_mood_128.npz --lr-head /w/work/mood_head.pkl

The teacher file is an hse_<task>_<size>.npz; a logistic head trained on its dev features
provides soft targets for the training images (matched by id).
"""
import argparse
import csv
import os
import pickle
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_aug import camera_degrade, geometric  # noqa: E402

DATA = "/data_local/chatty-cv-test"
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
CFG = {
    "age": (["child", "teen", "adult"], "age_group"),
    "mood": (["calm", "happy", "sad", "angry"], "mood"),
}


def load_items(task, split):
    classes, col = CFG[task]
    d = os.path.join(DATA, "data", task, split)
    rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    return [(r["id"], os.path.join(d, "input", "img", r["id"] + ".jpg"), classes.index(r[col])) for r in rows]


class DS(Dataset):
    def __init__(self, items, size, train, teacher=None):
        self.items, self.size, self.train = items, size, train
        self.teacher = teacher

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        iid, path, y = self.items[i]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        rng = np.random.default_rng(random.randrange(1 << 30) + i)
        if self.train:
            if rng.random() < 0.5:
                img = img[:, ::-1]
            img = geometric(img, rng, max_rot=8, max_shift=0.04, scale=(0.9, 1.1))
            if rng.random() < 0.8:
                img = camera_degrade(img, rng, strength=float(rng.uniform(0.4, 1.0)))
            img = img.astype(np.float32)
            img *= float(rng.uniform(0.85, 1.15))
            img += float(rng.uniform(-12, 12))
            img = np.clip(img, 0, 255)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA).astype(np.float32)
        img = (img - MEAN) / STD
        t = self.teacher.get(iid) if self.teacher is not None else np.zeros(1, np.float32)
        return torch.from_numpy(img.transpose(2, 0, 1).copy()), y, torch.from_numpy(t)


def block(cin, cout):
    return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.MaxPool2d(2)]


class Tiny(nn.Module):
    def __init__(self, ncls):
        super().__init__()
        self.f = nn.Sequential(*block(3, 24), *block(24, 48), *block(48, 96), *block(96, 128),
                              nn.AdaptiveAvgPool2d(1))
        self.h = nn.Sequential(nn.Flatten(), nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Linear(64, ncls))

    def forward(self, x):
        return self.h(self.f(x))


def bal_acc(y, p, n):
    rec = []
    for c in range(n):
        idx = [i for i, t in enumerate(y) if t == c]
        rec.append(sum(p[i] == c for i in idx) / len(idx) if idx else float("nan"))
    return float(np.nanmean(rec)), rec


def macro_f1(y, p, n):
    f1s = []
    for c in range(n):
        tp = sum(1 for t, q in zip(y, p) if t == c and q == c)
        fp = sum(1 for t, q in zip(y, p) if t != c and q == c)
        fn = sum(1 for t, q in zip(y, p) if t == c and q != c)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f1s)), f1s


def evaluate(model, dl):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y, _ in dl:
            ys += y.tolist()
            ps += model(x).argmax(1).tolist()
    n = max(ys) + 1
    return bal_acc(ys, ps, n), macro_f1(ys, ps, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["age", "mood"], required=True)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("TORCH_THREADS", "24")))
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--lr-head", default=None)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)

    teacher = None
    if a.teacher and a.alpha > 0:
        z = np.load(a.teacher)
        teacher = {i: p.astype(np.float32) for i, p in zip(z["ids"], z["probs"])}

    items = load_items(a.task, "dev")
    rng = random.Random(123)
    rng.shuffle(items)
    nval = int(0.1 * len(items))
    val_items, tr_items = items[:nval], items[nval:]
    tr = DS(tr_items, a.size, True, teacher)
    va = DS(val_items, a.size, False, None)
    ncls = len(CFG[a.task][0])
    counts = np.bincount([y for _, _, y in tr_items], minlength=ncls)
    w = (counts.sum() / (ncls * counts)) ** 0.5
    sampler = WeightedRandomSampler([w[y] for _, _, y in tr_items], num_samples=len(tr_items), replacement=True)
    tr_dl = DataLoader(tr, batch_size=a.batch, sampler=sampler, num_workers=0, drop_last=True)
    va_dl = DataLoader(va, batch_size=128, num_workers=0)

    model = Tiny(ncls)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    ckpt = a.ckpt or f"/w/work/{a.task}_student.pt"
    best = -1
    for ep in range(a.epochs):
        model.train()
        tot = n = 0
        for x, y, t in tr_dl:
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            if a.alpha > 0 and t.shape[1] > 1:
                logp = F.log_softmax(logits, 1)
                tp = t.clamp_min(1e-6)
                loss = loss + a.alpha * F.kl_div(logp, tp, reduction="batchmean")
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        (ba, rec), (mf, f1s) = evaluate(model, va_dl), evaluate(model, va_dl)
        print(f"epoch {ep + 1}: loss {tot / n:.4f} val bal_acc {ba:.4f} macroF1 {mf:.4f}", flush=True)
        if ba > best:
            best = ba
            torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt))
    print("best", best)
    model.cpu().eval()
    dummy = torch.randn(1, 3, a.size, a.size)
    out = a.out or f"/w/work/{a.task}_student.onnx"
    torch.onnx.export(model, dummy, out, opset_version=17, dynamo=False, input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    print("saved", out)


if __name__ == "__main__":
    main()
