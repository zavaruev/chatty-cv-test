"""Actor-grouped OOF training for mood: 3 folds, collect held-out logits.

Recipe mirrors the deployed mood training (EfficientNet-B0, 112px, 30 epochs,
camera augmentation). Tuning of BIAS/MARGIN is then done on these OOF logits,
which simulate unseen actors (dev itself is memorised by the deployed model).
"""
import argparse
import csv
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, "/w/work")
from train_mood import CLASSES, MoodDS, evaluate, make_model, macro_f1  # noqa: E402

DATA = "/data_local/chatty-cv-test"


def load_items():
    d = os.path.join(DATA, "data", "mood", "dev")
    rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    items = []
    for r in rows:
        items.append({"path": os.path.join(d, "input", "img", r["id"] + ".jpg"),
                      "y": CLASSES.index(r["mood"]), "race": r["race"],
                      "age_group": r["age_group"], "actor": r["actor"], "id": r["id"]})
    return items


def run_fold(fold, folds, seed, epochs, workers):
    items = load_items()
    tr_items = [it for it in items if it["actor"] not in folds[fold]]
    va_items = [it for it in items if it["actor"] in folds[fold]]
    print(f"fold {fold}: train {len(tr_items)} val {len(va_items)}", flush=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dev = "cuda"
    tr = MoodDS([(it["path"], it["y"], it["race"], it["age_group"]) for it in tr_items], 112, True)
    va = MoodDS([(it["path"], it["y"], it["race"], it["age_group"]) for it in va_items], 112, False)
    counts = np.bincount([it["y"] for it in tr_items], minlength=4)
    w = (counts.sum() / (4 * counts)) ** 0.6
    sampler = WeightedRandomSampler([w[it["y"]] for it in tr_items],
                                    num_samples=len(tr_items), replacement=True)
    tr_dl = DataLoader(tr, batch_size=64, sampler=sampler, num_workers=workers, drop_last=True)
    va_dl = DataLoader(va, batch_size=128, shuffle=False, num_workers=workers)
    model = make_model("efficientnet_b0", 4).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    best = -1
    ckpt = f"/w/work/mood_oof_fold{fold}.pt"
    for ep in range(epochs):
        model.train()
        tot = n = 0
        for x, y in tr_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        mf, f1s = evaluate(model, va_dl, dev)
        print(f"fold{fold} ep{ep+1} loss {tot/n:.3f} valF1 {mf:.4f}", flush=True)
        if mf > best:
            best = mf
            torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt))
    model.eval()
    logits = []
    with torch.no_grad():
        for x, y in va_dl:
            logits.append(model(x.to(dev)).cpu().numpy())
    z = np.concatenate(logits)
    out = f"/w/work/mood_oof_fold{fold}.npz"
    np.savez_compressed(out, logits=z,
                        ids=np.array([it["id"] for it in va_items]),
                        y=np.array([CLASSES[it["y"]] for it in va_items]),
                        race=np.array([it["race"] for it in va_items]),
                        age_group=np.array([it["age_group"] for it in va_items]),
                        actor=np.array([it["actor"] for it in va_items]))
    print("wrote", out, "best", best, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    items = load_items()
    actors = sorted(set(it["actor"] for it in items))
    rng = random.Random(7)
    rng.shuffle(actors)
    folds = [set(actors[i::3]) for i in range(3)]
    run_fold(a.fold, folds, seed=a.fold + 1, epochs=a.epochs, workers=a.workers)


if __name__ == "__main__":
    main()
