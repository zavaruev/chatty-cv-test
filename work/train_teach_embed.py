"""Fine-tune the teach embedding on the dev objects (classification + cosine head) and export.

  python work/train_teach_embed.py --epochs 30 --device cuda
Then it evaluates the exported embedding on the test split with prototype kNN.
Run after 11:00 MSK (GPU).
"""
import argparse
import csv
import os
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

DATA = "/data_local/chatty-cv-test"
SIZE = 160
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def items(split):
    d = os.path.join(DATA, "data", "teach", split)
    lab = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    known = {r["label"] for r in lab if r["label"] != "unknown"}
    out = []
    for tr_lab in sorted(os.listdir(os.path.join(d, "input", "train"))):
        for f in sorted(os.listdir(os.path.join(d, "input", "train", tr_lab))):
            out.append((os.path.join(d, "input", "train", tr_lab, f), tr_lab, "train"))
    for r in lab:
        out.append((os.path.join(d, "input", "img", r["id"] + ".jpg"), r["label"], "img"))
    return out, sorted(known)


class DS(torch.utils.data.Dataset):
    def __init__(self, rows, classes, train):
        self.rows = [r for r in rows if r[1] != "unknown"]
        self.classes = classes
        self.train = train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        p, lab, _ = self.rows[i]
        im = cv2.imread(p)
        if im is None:
            im = np.zeros((SIZE, SIZE, 3), np.uint8)
        rng = np.random.default_rng(random.randrange(1 << 30) + i)
        if self.train:
            if rng.random() < 0.5:
                im = im[:, ::-1]
            a = rng.uniform(-10, 10)
            M = cv2.getRotationMatrix2D((im.shape[1] / 2, im.shape[0] / 2), a, rng.uniform(0.85, 1.15))
            im = cv2.warpAffine(im, M, (im.shape[1], im.shape[0]), borderMode=cv2.BORDER_REFLECT)
            im = im.astype(np.float32)
            im *= rng.uniform(0.8, 1.2)
            im += rng.uniform(-15, 15)
            im = np.clip(im, 0, 255).astype(np.uint8)
        im = cv2.cvtColor(cv2.resize(im, (SIZE, SIZE)), cv2.COLOR_BGR2RGB).astype(np.float32)
        x = ((im - MEAN) / STD).transpose(2, 0, 1)
        return torch.from_numpy(x), self.classes.index(lab) if lab in self.classes else -1


class Net(nn.Module):
    def __init__(self, ncls):
        super().__init__()
        m = tvm.efficientnet_b0(weights="DEFAULT")
        self.backbone = nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.proj = nn.Linear(1280, 128)
        self.cls = nn.Parameter(torch.randn(ncls, 128) * 0.05)

    def embed(self, x):
        z = self.proj(self.backbone(x))
        return F.normalize(z, dim=1)

    def forward(self, x):
        return self.embed(x) @ F.normalize(self.cls, dim=1).T * 10.0


def evaluate(embed_fn, split):
    rows, classes = items(split)
    P, plab = [], []
    for lab in classes:
        fs = [p for p, l, s in rows if l == lab and s == "train"]
        z = embed_fn(fs).mean(0)
        P.append(z / (np.linalg.norm(z) + 1e-9))
        plab.append(lab)
    P = np.stack(P)
    q = [(p, l) for p, l, s in rows if s == "img"]
    Z = embed_fn([p for p, _ in q])
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    sim = Z @ P.T
    truth = [l for _, l in q]
    best = sim.max(1)
    pred = [plab[i] for i in sim.argmax(1)]
    out = []
    for thr in [0.3, 0.4, 0.5, 0.6]:
        ka = np.mean([(p if b >= thr else "unknown") == t for p, t, b in zip(pred, truth, best) if t != "unknown"])
        ua = np.mean([b >= thr for p, t, b in zip(pred, truth, best) if t == "unknown"])
        out.append((thr, ka, ua))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="/w/work/teach_embed_ft.onnx")
    ap.add_argument("--ckpt", default="/w/work/teach_embed_ft.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    dev = a.device
    rows, classes = items("dev")
    ds = DS(rows, classes, True)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=2, drop_last=True)
    net = Net(len(classes)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    for ep in range(a.epochs):
        net.train()
        tot = n = 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            keep = y >= 0
            if not keep.any():
                continue
            opt.zero_grad()
            loss = F.cross_entropy(net(x)[keep], y[keep], label_smoothing=0.1)
            loss.backward()
            opt.step()
            tot += loss.item() * keep.sum().item()
            n += keep.sum().item()
        sched.step()
        print("epoch", ep + 1, "loss", round(tot / max(n, 1), 4), flush=True)
    torch.save(net.state_dict(), a.ckpt)

    @torch.no_grad()
    def embed_fn(paths):
        net.eval()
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
        return np.concatenate(out)

    for split in ["dev", "test"]:
        for thr, ka, ua in evaluate(embed_fn, split):
            print(f"{split} thr {thr}: known acc {ka:.3f} unknown accepted {ua:.3f}", flush=True)

    net.cpu().eval()
    export = nn.Sequential(net.backbone, net.proj, nn.LayerNorm(128)).eval()
    torch.onnx.export(export, torch.randn(1, 3, SIZE, SIZE), a.out, opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["embed"],
                      dynamic_axes={"input": {0: "batch"}, "embed": {0: "batch"}})
    print("saved", a.out)


if __name__ == "__main__":
    main()
