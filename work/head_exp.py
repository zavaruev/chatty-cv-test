"""Logistic-regression heads on HSE features for age/mood; reports the task metrics on test.

  python work/head_exp.py age 128
  python work/head_exp.py mood 128
"""
import os
import pickle
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

DATA = "/data_local/chatty-cv-test"
CLASSES = {"age": ["child", "teen", "adult"], "mood": ["calm", "happy", "sad", "angry"]}


def bal_acc(y, p, classes):
    rec = []
    for c in classes:
        idx = [i for i, t in enumerate(y) if t == c]
        rec.append(sum(p[i] == c for i in idx) / len(idx) if idx else float("nan"))
    return float(np.nanmean(rec)), rec


def macro_f1(y, p, classes):
    f1s = []
    for c in classes:
        tp = sum(1 for t, q in zip(y, p) if t == c and q == c)
        fp = sum(1 for t, q in zip(y, p) if t != c and q == c)
        fn = sum(1 for t, q in zip(y, p) if t == c and q != c)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f1s)), f1s


def main(task, size):
    z = np.load(f"/w/work/hse_{task}_{size}.npz", allow_pickle=True)
    Xd, yd = z["Xd"], z["yd"]
    Xt, yt = z["Xt"], z["yt"]
    classes = CLASSES[task]
    best = None
    for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
        clf = LogisticRegression(C=C, max_iter=4000, class_weight="balanced").fit(Xd, yd)
        pd = clf.predict(Xd)
        pt = clf.predict(Xt)
        if task == "age":
            score = bal_acc(yd, pd, classes)[0]
        else:
            score = macro_f1(yd, pd, classes)[0]
        print(f"C {C}: dev score {score:.4f}")
        if best is None or score > best[0]:
            best = (score, C, clf)
    _, C, clf = best
    pt = clf.predict(Xt)
    if task == "age":
        ba, rec = bal_acc(yt, pt, classes)
        print(f"TEST C={C}: balanced accuracy {ba:.4f} recalls {dict(zip(classes, [round(r, 3) for r in rec]))}")
    else:
        mf, f1s = macro_f1(yt, pt, classes)
        print(f"TEST C={C}: macro F1 {mf:.4f} {dict(zip(classes, [round(r, 3) for r in f1s]))}")
        calm = [i for i, t in enumerate(yt) if t == "calm"]
        print("calm->sad/angry", sum(pt[i] in ("sad", "angry") for i in calm) / len(calm))
    pickle.dump(clf, open(f"/w/work/{task}_head_{size}.pkl", "wb"))
    print("saved head")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 128)
