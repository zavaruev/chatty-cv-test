"""Evaluate an age checkpoint on the test split (GPU) without re-running the whole solution.

  python work/eval_age_ckpt.py --ckpt /w/work/age128.pt --size 128
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "/w/work")
import train_age as ta  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    m = ta.make_model(a.arch, 3)
    m.load_state_dict(torch.load(a.ckpt))
    m.to(dev).eval()
    items = ta.load_split("test")
    ds = ta.AgeDS(items, a.size, False)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.workers)
    ys, ps = [], []
    with torch.no_grad():
        for i, (x, y) in enumerate(dl):
            ps += m(x.to(dev)).argmax(1).tolist()
            ys += y.tolist()
            if i % 20 == 0:
                print(i, flush=True)
    rec = {}
    for c in range(3):
        idx = [i for i, t in enumerate(ys) if t == c]
        rec[ta.CLASSES[c]] = sum(ps[i] == c for i in idx) / len(idx)
    print(a.ckpt, "size", a.size, "recalls", {k: round(v, 3) for k, v in rec.items()},
          "BA", round(float(np.mean(list(rec.values()))), 4))


if __name__ == "__main__":
    main()
