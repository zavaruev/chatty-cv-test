"""ORB matching experiment for the teach module on dev."""
import csv
import os

import cv2
import numpy as np

DATA = "/data_local/chatty-cv-test"


def load(split):
    d = os.path.join(DATA, "data", "teach", split, "input")
    train = {lab: [os.path.join(d, "train", lab, f) for f in sorted(os.listdir(os.path.join(d, "train", lab)))]
             for lab in sorted(os.listdir(os.path.join(d, "train")))}
    labels = list(csv.DictReader(open(os.path.join(DATA, "data", "teach", split, "labels.csv"), encoding="utf-8")))
    img = [(r["id"], os.path.join(d, "img", r["id"] + ".jpg"), r["label"]) for r in labels]
    return train, img


orb = cv2.ORB_create(nfeatures=500)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)


def descr(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    im = cv2.resize(im, None, fx=1.0, fy=1.0)
    kp, de = orb.detectAndCompute(im, None)
    return de


def match_score(d1, d2):
    if d1 is None or d2 is None or len(d1) < 2 or len(d2) < 2:
        return 0
    m = bf.knnMatch(d1, d2, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.75 * b.distance]
    return len(good)


def main():
    train, img = load("dev")
    tdesc = {lab: [descr(p) for p in ps] for lab, ps in train.items()}
    scores = []
    for iid, p, y in img:
        q = descr(p)
        best = {lab: max(match_score(q, d) for d in ds) for lab, ds in tdesc.items()}
        lab = max(best, key=best.get)
        scores.append((lab, best[lab], y))
    for thr in [8, 12, 16, 20, 24, 30]:
        pred = [(l if s >= thr else "unknown") for l, s, _ in scores]
        truth = [y for _, _, y in scores]
        known = [(p, t) for p, t in zip(pred, truth) if t != "unknown"]
        unk = [(p, t) for p, t in zip(pred, truth) if t == "unknown"]
        ka = np.mean([p == t for p, t in known])
        ua = np.mean([p != "unknown" for p, t in unk])
        print(f"thr {thr}: known acc {ka:.3f} unknown accepted {ua:.3f}")


if __name__ == "__main__":
    main()
