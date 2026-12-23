"""Train the age classifier on the full FairFace train split (the assignment test = FairFace val is never used).

  python work/train_age_full.py --epochs 8 --size 112
"""
import argparse
import os
import random
import sys

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, "/w/work")
from camera_aug import camera_degrade, geometric  # noqa: E402
from train_age import CLASSES, MEAN, STD, bal_acc, make_model  # noqa: E402

FILES = ["/data_local/fairface/train-00000-of-00002.parquet", "/data_local/fairface/train-00001-of-00002.parquet"]
BINMAP = np.array([0, 0, 1, 2, 2, 2, 2, 2, 2])


def load_all():
    imgs, labels = [], []
    for f in FILES:
        t = pq.read_table(f, columns=["img_bytes", "age"])
        imgs += t.column("img_bytes").to_pylist()
        labels += [int(BINMAP[a]) for a in t.column("age").to_pylist()]
    return imgs, np.array(labels, np.int64)


class DS(Dataset):
    def __init__(self, imgs, labels, size, train):
        self.imgs, self.labels, self.size, self.train = imgs, labels, size, train

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = cv2.imdecode(np.frombuffer(self.imgs[i], np.uint8), cv2.IMREAD_COLOR)
        y = int(self.labels[i])
        rng = np.random.default_rng(random.randrange(1 << 30) + i)
        if self.train:
            if rng.random() < 0.5:
                img = img[:, ::-1]
            img = geometric(img, rng, max_rot=10, max_shift=0.05, scale=(0.85, 1.15))
            if rng.random() < 0.8:
                img = camera_degrade(img, rng, strength=float(rng.uniform(0.4, 1.0)))
            img = img.astype(np.float32)
            img *= float(rng.uniform(0.8, 1.2))
            img += float(rng.uniform(-15, 15))
            img = np.clip(img, 0, 255)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA).astype(np.float32)
        img = (img - MEAN) / STD
        return torch.from_numpy(img.transpose(2, 0, 1).copy()), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--ckpt", default="/w/work/age_full.pt")
    ap.add_argument("--out", default="/w/work/age_full.onnx")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None)
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "8")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    imgs, labels = load_all()
    idx = np.arange(len(labels))
    rng = np.random.default_rng(0)
    rng.shuffle(idx)
    nval = int(0.05 * len(idx))
    va_idx, tr_idx = idx[:nval], idx[nval:]
    print("images", len(labels), "train", len(tr_idx), "val", len(va_idx), "counts", np.bincount(labels), flush=True)
    tr = DS([imgs[i] for i in tr_idx], labels[tr_idx], a.size, True)
    va = DS([imgs[i] for i in va_idx], labels[va_idx], a.size, False)
    counts = np.bincount(labels[tr_idx], minlength=3)
    w = (counts.sum() / (3 * counts)) ** 0.5
    sampler = WeightedRandomSampler([w[y] for y in labels[tr_idx]], num_samples=len(tr_idx), replacement=True)
    tr_dl = DataLoader(tr, batch_size=a.batch, sampler=sampler, num_workers=a.workers, drop_last=True,
                       persistent_workers=a.workers > 0)
    va_dl = DataLoader(va, batch_size=256, num_workers=a.workers)
    model = make_model(a.arch, 3).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init))
        print("init from", a.init, flush=True)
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
        ys, ps = [], []
        with torch.no_grad():
            for x, y in va_dl:
                ps += model(x.to(dev)).argmax(1).tolist()
                ys += y.tolist()
        ba, rec = bal_acc(ys, ps)
        print(f"epoch {ep + 1}: loss {tot / n:.4f} val bal_acc {ba:.4f} recalls {['%.3f' % r for r in rec]}", flush=True)
        if ba > best:
            best = ba
            torch.save(model.state_dict(), a.ckpt)
    model.load_state_dict(torch.load(a.ckpt))
    print("best val", best, flush=True)
    model.cpu().eval()
    torch.onnx.export(model, torch.randn(1, 3, a.size, a.size), a.out, opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    print("saved", a.out)


if __name__ == "__main__":
    main()
