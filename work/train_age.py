"""Train the age-group classifier (child/teen/adult) on the public dev split and export ONNX.

Usage (inside the dev container):
  python work/train_age.py --epochs 30 --arch mobilenet_v3_small --size 112
"""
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
CLASSES = ["child", "teen", "adult"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def load_split(split):
    d = os.path.join(ROOT, "data", "age", split)
    rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    return [(os.path.join(d, "input", "img", r["id"] + ".jpg"), CLASSES.index(r["age_group"]), r["race"])
            for r in rows]


class AgeDS(Dataset):
    def __init__(self, items, size, train, teacher=None):
        self.items, self.size, self.train = items, size, train
        self.teacher = teacher

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y, _ = self.items[i]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        rng = np.random.default_rng(random.randrange(1 << 30) + i)
        if self.train:
            if rng.random() < 0.5:
                img = img[:, ::-1]
            img = geometric(img, rng, max_rot=8, max_shift=0.04, scale=(0.92, 1.08))
            if rng.random() < 0.7:
                img = camera_degrade(img, rng, strength=float(rng.uniform(0.4, 1.0)))
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
            # photometric jitter
            img = img.astype(np.float32)
            img *= float(rng.uniform(0.85, 1.15))
            img += float(rng.uniform(-12, 12))
            img = np.clip(img, 0, 255)
        else:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA).astype(np.float32)
        img = (img - MEAN) / STD
        iid = os.path.basename(path).rsplit(".", 1)[0]
        t = self.teacher.get(iid) if self.teacher else None
        if t is None:
            t = np.zeros(3, np.float32)
        return torch.from_numpy(img.transpose(2, 0, 1).copy()), y, torch.from_numpy(t)


def make_model(arch, ncls):
    m = getattr(tvm, arch)(weights="DEFAULT")
    if arch.startswith("mobilenet_v3"):
        in_f = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_f, ncls)
    elif arch.startswith("efficientnet_b0"):
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, ncls)
    elif arch.startswith("resnet"):
        m.fc = nn.Linear(m.fc.in_features, ncls)
    return m


def bal_acc(y, p, n=3):
    rec = []
    for c in range(n):
        idx = [i for i, t in enumerate(y) if t == c]
        rec.append(sum(p[i] == c for i in idx) / len(idx) if idx else float("nan"))
    return float(np.nanmean(rec)), rec


def evaluate(model, dl, dev):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y, _ in dl:
            out = model(x.to(dev))
            ys += y.tolist()
            ps += out.argmax(1).tolist()
    return bal_acc(ys, ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mobilenet_v3_small")
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default="/w/work/age.onnx")
    ap.add_argument("--ckpt", default="/w/work/age.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="checkpoint to start from")
    ap.add_argument("--teacher", default=None, help="npz with ids/probs soft labels")
    ap.add_argument("--alpha", type=float, default=0.0)
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "16")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    items = load_split("dev")
    rng = random.Random(123)
    rng.shuffle(items)
    nval = int(0.1 * len(items))
    val_items, tr_items = items[:nval], items[nval:]
    print(f"train {len(tr_items)} val {len(val_items)}")

    teacher = None
    if a.teacher and a.alpha > 0:
        z = np.load(a.teacher)
        teacher = {i: p.astype(np.float32) for i, p in zip(z["ids"], z["probs"])}
    tr = AgeDS(tr_items, a.size, True, teacher)
    va = AgeDS(val_items, a.size, False)
    counts = np.bincount([y for _, y, _ in tr_items], minlength=3)
    print("class counts", counts)
    w = (counts.sum() / (3 * counts)) ** 0.5
    sampler = WeightedRandomSampler([w[y] for _, y, _ in tr_items], num_samples=len(tr_items), replacement=True)
    tr_dl = DataLoader(tr, batch_size=a.batch, sampler=sampler, num_workers=a.workers, drop_last=True,
                       persistent_workers=a.workers > 0,
                       prefetch_factor=4 if a.workers > 0 else None)
    va_dl = DataLoader(va, batch_size=128, shuffle=False, num_workers=a.workers)

    model = make_model(a.arch, 3).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init))
        print("initialized from", a.init)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best = -1
    for ep in range(a.epochs):
        model.train()
        tot = n = 0
        for x, y, t in tr_dl:
            x, y, t = x.to(dev), y.to(dev), t.to(dev)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            if a.alpha > 0 and t.shape[1] > 1:
                loss = loss + a.alpha * torch.nn.functional.kl_div(
                    torch.log_softmax(logits, 1), t.clamp_min(1e-6), reduction="batchmean")
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        ba, rec = evaluate(model, va_dl, dev)
        print(f"epoch {ep + 1}: loss {tot / n:.4f} val bal_acc {ba:.4f} recalls {['%.3f' % r for r in rec]}", flush=True)
        if ba > best:
            best = ba
            torch.save(model.state_dict(), a.ckpt)
    model.load_state_dict(torch.load(a.ckpt))
    print("best val bal_acc", best)

    model.cpu().eval()
    dummy = torch.randn(1, 3, a.size, a.size)
    torch.onnx.export(model, dummy, a.out, opset_version=17, dynamo=False, input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    print("saved", a.out)


if __name__ == "__main__":
    main()
