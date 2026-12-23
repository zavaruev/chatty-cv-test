"""Train the causal ASD model on the extracted dev features and export ONNX.

  python work/train_asd.py --variant av
  python work/train_asd.py --variant v
"""
import argparse
import glob
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asd_model import ASDNet  # noqa: E402

ROOT = "/w/data/chatty-cv-test-v1/chatty-cv-test"


def load_features(split, feats_dir=None):
    d = feats_dir or os.path.join(ROOT, "data", "asd", split, "features")
    mouth, face, mel, keys, faces, clip = [], [], [], [], [], []
    for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(p)
        n = len(z["keys"])
        mouth.append(z["mouth"])
        face.append(z["face"])
        mel.append(z["mel"])
        keys.append(z["keys"])
        faces += [f.decode() if isinstance(f, bytes) else str(f) for f in z["faces"]]
        clip += [os.path.basename(p)[:-4]] * n
    return (np.concatenate(mouth), np.concatenate(face), np.concatenate(mel), np.concatenate(keys),
            np.array(faces), np.array(clip))


class ASDDS(Dataset):
    def __init__(self, mouth, face, mel, y, train=False, video_only=False):
        self.mouth, self.face, self.mel, self.y = mouth, face, mel, y
        self.train, self.video_only = train, video_only

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        m = self.mouth[i].astype(np.float32) / 255.0
        f = self.face[i].astype(np.float32)[None] / 255.0
        a = self.mel[i].astype(np.float32)
        if self.train:
            rng = np.random.default_rng(i * 7919 + random.randrange(1 << 20))
            # mouth: random temporal shift + erasing
            if rng.random() < 0.5:
                k = int(rng.integers(1, 3))
                m = np.roll(m, k, axis=0)
                m[:k] = m[k]
            if rng.random() < 0.3:
                h0, w0 = rng.integers(0, 32, 2)
                m[:, h0:h0 + 16, w0:w0 + 16] = 0
            # mel: spec-augment + gain
            if not self.video_only:
                for _ in range(2):
                    w0 = int(rng.integers(0, 32))
                    a[w0:w0 + int(rng.integers(2, 8))] = a.mean()
                for _ in range(2):
                    t0 = int(rng.integers(0, 50))
                    a[:, t0:t0 + int(rng.integers(2, 8))] = a.mean()
                a = a + float(rng.normal(0, 0.5))
            f = f + rng.normal(0, 0.02, f.shape).astype(np.float32)
        return torch.from_numpy(m), torch.from_numpy(f), torch.from_numpy(a), int(self.y[i])


def bal_acc(y, p):
    recalls = []
    for c in (0, 1):
        idx = [i for i, t in enumerate(y) if t == c]
        recalls.append(sum(p[i] == c for i in idx) / len(idx) if idx else float("nan"))
    return float(np.nanmean(recalls))


def ap_score(scores, labels):
    order = np.argsort(-scores)
    s, l = scores[order], labels[order]
    tp = np.cumsum(l)
    fp = np.cumsum(1 - l)
    prec = tp / np.maximum(tp + fp, 1e-9)
    rec = tp / max(l.sum(), 1)
    out, prev = 0.0, 0.0
    for i in range(len(s)):
        if i + 1 < len(s) and s[i + 1] == s[i]:
            continue
        out += (rec[i] - prev) * prec[i]
        prev = rec[i]
    return out


def auc_score(scores, labels):
    order = np.argsort(scores)
    s, l = scores[order], labels[order]
    ranks = np.arange(1, len(s) + 1)
    # average ranks for ties
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + 1 + j + 1) / 2
        i = j + 1
    pos = l.sum()
    neg = len(l) - pos
    return (ranks[l == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)


def evaluate(model, dl, dev, video_only):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for m, f, a, y in dl:
            out = torch.sigmoid(model(m.to(dev), f.to(dev), None if video_only else a.to(dev))).flatten()
            ys += y.tolist()
            ps += out.tolist()
    ys, ps = np.array(ys), np.array(ps)
    dec = (ps > 0.5).astype(int)
    return {"BA": bal_acc(ys.tolist(), dec.tolist()), "AP": ap_score(ps, ys), "AUC": auc_score(ps, ys)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["av", "v"], default="av")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", action="store_true", help="also train on the extra AVA features")
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(16)
    vo = a.variant == "v"
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    mouth, face, mel, keys, faces, clip = load_features("dev")
    if a.extra:
        em, ef, eau, ek, efac, eclip = load_features("extra", feats_dir="/w/data/extra/split/features")
        mouth = np.concatenate([mouth, em])
        face = np.concatenate([face, ef])
        mel = np.concatenate([mel, eau])
        keys = np.concatenate([keys, ek])
        faces = np.concatenate([faces, efac])
        clip = np.concatenate([clip, eclip])
    y = keys[:, 1].astype(int)
    tracks = np.array([f"{c}|{f}" for c, f in zip(clip, faces)], dtype=object)
    uniq = np.array(sorted(set(tracks)))
    rng = random.Random(123)
    rng.shuffle(list(uniq))
    val_tracks = set(uniq[:int(0.2 * len(uniq))])
    is_val = np.array([t in val_tracks for t in tracks])
    print(f"rows {len(y)} pos {y.mean():.3f} tracks {len(uniq)} val rows {is_val.sum()}")

    tr = ASDDS(mouth[~is_val], face[~is_val], mel[~is_val], y[~is_val], train=True, video_only=vo)
    va = ASDDS(mouth[is_val], face[is_val], mel[is_val], y[is_val], train=False, video_only=vo)
    tr_dl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=0, drop_last=True)
    va_dl = DataLoader(va, batch_size=512, shuffle=False, num_workers=0)

    model = ASDNet(use_audio=not vo).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    pw = torch.tensor((1 - y[~is_val].mean()) / max(y[~is_val].mean(), 1e-3)).to(dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)

    best = -1
    ckpt = f"/w/work/asd_{a.variant}.pt"
    for ep in range(a.epochs):
        model.train()
        tot = n = 0
        for m, f, au, yy in tr_dl:
            m, f, au, yy = m.to(dev), f.to(dev), au.to(dev), yy.to(dev)
            opt.zero_grad()
            logits = model(m, f, None if vo else au)
            loss = crit(logits.flatten(), yy.float())
            loss.backward()
            opt.step()
            tot += loss.item() * len(yy)
            n += len(yy)
        sched.step()
        r = evaluate(model, va_dl, dev, vo)
        print(f"epoch {ep + 1}: loss {tot / n:.4f} " + " ".join(f"{k} {v:.4f}" for k, v in r.items()), flush=True)
        if r["BA"] > best:
            best = r["BA"]
            torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt))
    print("best val BA", best)
    model.cpu().eval()
    m = torch.randn(1, 5, 48, 48)
    f = torch.randn(1, 1, 64, 64)
    au = torch.randn(1, 40, 60)
    args = (m, f) if vo else (m, f, au)
    names = ["mouth", "face"] + ([] if vo else ["mel"])
    torch.onnx.export(model, args, f"/w/work/asd_{a.variant}.onnx", opset_version=17, dynamo=False, input_names=names,
                      output_names=["logit"], dynamic_axes={n: {0: "batch"} for n in names})
    print("saved onnx")


if __name__ == "__main__":
    main()
