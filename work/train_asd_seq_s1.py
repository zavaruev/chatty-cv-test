"""Train the track-level (GRU) causal ASD model and export ONNX.

  python work/train_asd_seq.py --variant v --epochs 40
"""
import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/w/work")
from asd_model import SeqASDNet  # noqa: E402
from train_asd import ap_score, auc_score, bal_acc, load_features  # noqa: E402


def build_tracks(mouth, face, mel, y, clip, faces):
    tracks = {}
    for i in range(len(y)):
        tracks.setdefault((clip[i], faces[i]), []).append(i)
    out = []
    for k, idx in tracks.items():
        # faces.csv is ordered by (clip, time), so each track is already in time order
        out.append({"mouth": mouth[idx], "face": face[idx], "mel": mel[idx], "y": y[idx]})
    return out


class TrackDS(Dataset):
    def __init__(self, tracks, train=False, video_only=False):
        self.tracks, self.train, self.video_only = tracks, train, video_only

    def __len__(self):
        return len(self.tracks)

    def __getitem__(self, i):
        t = self.tracks[i]
        m = t["mouth"].astype(np.float32) / 255.0
        f = t["face"].astype(np.float32)
        a = t["mel"].astype(np.float32)
        y = t["y"].astype(np.float32)
        if self.train:
            rng = np.random.default_rng(i * 7919 + random.randrange(1 << 20))
            if len(y) > 2 and rng.random() < 0.5:
                k = int(rng.integers(1, 3))
                m = np.roll(m, k, axis=0)
                a = np.roll(a, k, axis=0)
                y = np.roll(y, k)
            if rng.random() < 0.3:
                h0, w0 = rng.integers(0, 32, 2)
                m[:, :, h0:h0 + 16, w0:w0 + 16] = 0
            if rng.random() < 0.5:
                for _ in range(2):
                    w0 = int(rng.integers(0, 32))
                    a[:, w0:w0 + int(rng.integers(2, 8)), :] = a.mean(axis=(0, 1))
        return {"mouth": m, "face": f[:, None], "mel": a, "y": y}


def collate(batch):
    T = max(len(b["y"]) for b in batch)
    B = len(batch)
    mouth = np.zeros((B, T, 5, 48, 48), np.float32)
    face = np.zeros((B, T, 1, 64, 64), np.float32)
    mel = np.zeros((B, T, 40, 60), np.float32)
    y = np.zeros((B, T), np.float32)
    mask = np.zeros((B, T), np.float32)
    for i, b in enumerate(batch):
        n = len(b["y"])
        mouth[i, :n] = b["mouth"]
        face[i, :n] = b["face"]
        mel[i, :n] = b["mel"]
        y[i, :n] = b["y"]
        mask[i, :n] = 1
    return (torch.from_numpy(mouth), torch.from_numpy(face), torch.from_numpy(mel),
            torch.from_numpy(y), torch.from_numpy(mask))


def evaluate(model, dl, dev, video_only):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for m, f, a, y, mask in dl:
            out = torch.sigmoid(model(m.to(dev), f.to(dev), None if video_only else a.to(dev))).cpu().numpy()
            for i in range(len(y)):
                n = int(mask[i].sum())
                ys += y[i, :n].tolist()
                ps += out[i, :n].tolist()
    ys, ps = np.array(ys), np.array(ps)
    dec = (ps > 0.5).astype(int)
    return {"BA": bal_acc(ys.tolist(), dec.tolist()), "AP": ap_score(ps, ys), "AUC": auc_score(ps, ys)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["av", "v"], default="v")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", action="store_true")
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "8")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vo = a.variant == "v"

    mouth, face, mel, keys, faces, clip = load_features("dev")
    if a.extra:
        em, ef, ea, ek, efac, eclip = load_features("extra", feats_dir="/w/data/extra/split/features")
        mouth = np.concatenate([mouth, em])
        face = np.concatenate([face, ef])
        mel = np.concatenate([mel, ea])
        keys = np.concatenate([keys, ek])
        faces = np.concatenate([faces, efac])
        clip = np.concatenate([clip, eclip])
    y = keys[:, 1].astype(int)
    tracks = build_tracks(mouth, face, mel, y, clip, faces)
    rng = random.Random(123)
    rng.shuffle(tracks)
    nval = int(0.2 * len(tracks))
    va, tr = tracks[:nval], tracks[nval:]
    print("tracks", len(tracks), "val", len(va), "rows", len(y), "pos", y.mean(), flush=True)

    tr_dl = DataLoader(TrackDS(tr, True, vo), batch_size=a.batch, shuffle=True, num_workers=0, drop_last=True, collate_fn=collate)
    va_dl = DataLoader(TrackDS(va, False, vo), batch_size=a.batch, num_workers=0, collate_fn=collate)
    model = SeqASDNet(use_audio=not vo).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    pw = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-3)).to(dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw, reduction="none")
    ckpt = f"/w/work/asdseq_{a.variant}.pt"
    best = -1
    for ep in range(a.epochs):
        model.train()
        tot = n = 0
        for m, f, au, yy, mask in tr_dl:
            m, f, au, yy, mask = m.to(dev), f.to(dev), au.to(dev), yy.to(dev), mask.to(dev)
            opt.zero_grad()
            logits = model(m, f, None if vo else au)
            loss = (crit(logits, yy) * mask).sum() / mask.sum().clamp_min(1)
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
    T = 7
    args = (torch.randn(2, T, 5, 48, 48), torch.randn(2, T, 1, 64, 64)) + (() if vo else (torch.randn(2, T, 40, 60),))
    names = ["mouth", "face"] + ([] if vo else ["mel"])
    torch.onnx.export(model, args, f"/w/work/asd_{'v' if vo else 'av'}_s1_seq.onnx", opset_version=17, dynamo=False,
                      input_names=names, output_names=["logit"],
                      dynamic_axes={**{n: {0: "batch", 1: "time"} for n in names}, "logit": {0: "batch", 1: "time"}})
    print("saved onnx")


if __name__ == "__main__":
    main()
