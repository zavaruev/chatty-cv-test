"""CRNN + CTC line reader for the notebook module.

  python work/train_nb_crnn.py --steps 3000 --device cuda
Trains on synthetic lines (nb_synth) and exports ONNX logits (B,T,16).
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nb_synth import CHARS, SynthLines  # noqa: E402

NCLS = len(CHARS) + 1  # + CTC blank


class CRNN(nn.Module):
    def __init__(self, ncls=NCLS, hid=128):
        super().__init__()

        def blk(ci, co, pool):
            layers = [nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True)]
            if pool:
                layers.append(nn.MaxPool2d((2, 2)))
            return layers

        self.cnn = nn.Sequential(*blk(1, 32, True), *blk(32, 64, True), *blk(64, 128, True), *blk(128, 256, False))
        self.rnn = nn.LSTM(256 * 6, hid, num_layers=2, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hid * 2, ncls)

    def forward(self, x):
        z = self.cnn(x)                 # B,256,H',W'
        b, c, h, w = z.shape
        z = z.permute(0, 3, 1, 2).reshape(b, w, c * h)
        z, _ = self.rnn(z)
        return self.fc(z)


class SynthDS(Dataset):
    def __init__(self, n=200000, seed=1, size=48):
        self.gen = SynthLines(size, seed)
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.gen[i]


def collate(batch):
    imgs, tgs = zip(*batch)
    maxw = max(x.shape[2] for x in imgs)
    x = np.zeros((len(imgs), 1, imgs[0].shape[1], maxw), np.float32)
    for i, im in enumerate(imgs):
        x[i, :, :, :im.shape[2]] = im
    ilen = np.array([min(max(1, im.shape[2] // 8), maxw // 8) for im in imgs], np.int64)
    tl = np.array([len(t) for t in tgs], np.int64)
    t = np.concatenate(tgs).astype(np.int64) if tgs else np.zeros(0, np.int64)
    return torch.from_numpy(x), torch.from_numpy(ilen), torch.from_numpy(t), torch.from_numpy(tl)


def decode(logits):
    idx = logits.argmax(-1)
    out, prev = [], -1
    for k in idx:
        if k != prev and k != 0:
            out.append(int(k))
        prev = k
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="/w/work/nb_crnn.onnx")
    ap.add_argument("--ckpt", default="/w/work/nb_crnn.pt")
    a = ap.parse_args()
    dev = a.device
    ds = SynthDS()
    dl = DataLoader(ds, batch_size=a.batch, num_workers=4, collate_fn=collate, persistent_workers=True)
    model = CRNN().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    step = 0
    model.train()
    while step < a.steps:
        for x, ilen, t, tl in dl:
            x, t = x.to(dev), t.to(dev)
            opt.zero_grad()
            logits = model(x)
            lp = logits.log_softmax(-1).permute(1, 0, 2)
            loss = ctc(lp, t, ilen, tl)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0:
                print(f"step {step} loss {loss.item():.4f}", flush=True)
            if step % 1000 == 0:
                torch.save(model.state_dict(), a.ckpt)
            if step >= a.steps:
                break
    torch.save(model.state_dict(), a.ckpt)
    model.eval()
    x = torch.randn(1, 1, 48, 320).to(dev)
    torch.onnx.export(model, x, a.out, opset_version=17, dynamo=False, input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch", 3: "width"}, "logits": {0: "batch", 1: "time"}})
    print("saved", a.out)


if __name__ == "__main__":
    main()
