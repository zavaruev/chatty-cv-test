"""Train a lip-reading model on the GRID dev clips (6-word command, fixed grammar slots).

  python work/train_lips.py --epochs 60
Exports /w/work/lips.onnx. The vocabulary of each of the 6 slots is taken from the
training labels, and the container reads it from meta.json at runtime.
"""
import argparse
import csv
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

DATA = "/data_local/chatty-cv-test/data/lips"
NSLOT = 6


def load(split):
    rows = list(csv.DictReader(open(f"{DATA}/{split}/labels.csv", encoding="utf-8")))
    out = []
    for r in rows:
        p = f"{DATA}/{split}/mouth/{r['id']}.npz"
        if os.path.exists(p):
            out.append((p, r["text"].lower().split()))
    return out


def slot_vocab(items):
    voc = [set() for _ in range(NSLOT)]
    for _, words in items:
        for i, w in enumerate(words[:NSLOT]):
            voc[i].add(w)
    return [sorted(v) for v in voc]


class LipsDS(Dataset):
    def __init__(self, items, voc, train=False):
        self.items, self.voc, self.train = items, voc, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, words = self.items[i]
        f = np.load(p)["frames"].astype(np.float32) / 255.0
        if self.train:
            rng = np.random.default_rng(i * 7919 + random.randrange(1 << 20))
            # random temporal crop/scale to 72 frames + brightness
            n = len(f)
            k = int(n * rng.uniform(0.92, 1.0))
            s = rng.integers(0, max(1, n - k))
            idx = np.linspace(s, s + k - 1, 72).astype(int)
            f = f[idx]
            f = np.clip(f * rng.uniform(0.85, 1.15) + rng.uniform(-0.1, 0.1), 0, 1)
        else:
            idx = np.linspace(0, len(f) - 1, 72).astype(int)
            f = f[idx]
        y = np.array([self.voc[i].index(w) if w in self.voc[i] else 0 for i, w in enumerate(words[:NSLOT])],
                     dtype=np.int64)
        return torch.from_numpy(f[:, None]), torch.from_numpy(y)


def blk(ci, co, pool=True):
    layers = [nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return layers


class LipsNet(nn.Module):
    def __init__(self, vocsz, hidden=128):
        super().__init__()
        self.cnn = nn.Sequential(*blk(1, 32), *blk(32, 64), *blk(64, 96), *blk(96, 128), nn.AdaptiveAvgPool2d(1))
        self.gru = nn.GRU(128, hidden, num_layers=1, bidirectional=True, batch_first=True)
        self.q = nn.Parameter(torch.randn(NSLOT, 2 * hidden) * 0.1)
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(2 * hidden, 128), nn.ReLU(inplace=True),
                                                 nn.Linear(128, n)) for n in vocsz])

    def forward(self, x):
        b, t = x.shape[:2]
        z = self.cnn(x.reshape(b * t, 1, x.shape[3], x.shape[4])).reshape(b, t, -1)
        z, _ = self.gru(z)
        att = torch.einsum("btd,kd->bkt", z, self.q).softmax(-1)
        ctx = torch.einsum("bkt,btd->bkd", att, z)
        return [h(ctx[:, k]) for k, h in enumerate(self.heads)]


def wer(ref, hyp):
    d = np.zeros((len(ref) + 1, len(hyp) + 1), int)
    d[:, 0] = np.arange(len(ref) + 1)
    d[0, :] = np.arange(len(hyp) + 1)
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    return d[-1, -1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="/w/work/lips.onnx")
    ap.add_argument("--ckpt", default="/w/work/lips.pt")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    items = load("dev")
    voc = slot_vocab(items)
    print("vocab sizes", [len(v) for v in voc], flush=True)
    json.dump(voc, open("/w/work/lips_vocab.json", "w"))
    rng = random.Random(123)
    rng.shuffle(items)
    nval = int(0.15 * len(items))
    val, tr = items[:nval], items[nval:]
    tr_dl = DataLoader(LipsDS(tr, voc, True), batch_size=a.batch, shuffle=True, num_workers=2, drop_last=True)
    va_dl = DataLoader(LipsDS(val, voc, False), batch_size=64, num_workers=2)

    model = LipsNet([len(v) for v in voc]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    crit = nn.CrossEntropyLoss()
    best = 1e9
    for ep in range(a.epochs):
        model.train()
        tot = n = 0
        for x, y in tr_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            outs = model(x)
            loss = sum(crit(o, y[:, k]) for k, o in enumerate(outs))
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        model.eval()
        err = words = 0
        with torch.no_grad():
            for x, y in va_dl:
                outs = model(x.to(dev))
                pred = torch.stack([o.argmax(1) for o in outs], 1).cpu().numpy()
                for p, t in zip(pred, y.numpy()):
                    err += wer([voc[k][v] for k, v in enumerate(t)], [voc[k][v] for k, v in enumerate(p)])
                    words += NSLOT
        w = err / words if words else 1
        print(f"epoch {ep + 1}: loss {tot / n:.4f} val WER {w:.4f}", flush=True)
        if w < best:
            best = w
            torch.save(model.state_dict(), a.ckpt)
    model.load_state_dict(torch.load(a.ckpt))
    print("best val WER", best)
    model.cpu().eval()
    torch.onnx.export(model, torch.randn(1, 72, 1, 64, 64), a.out, opset_version=17, dynamo=False,
                      input_names=["frames"], output_names=[f"slot{k}" for k in range(NSLOT)])
    print("saved", a.out)


if __name__ == "__main__":
    main()
