"""How much can a calm-margin rule improve the mood dependent metrics?

Uses the stored HSEmotion 224px features + a logistic head (no neural runs).
For margins m: if max(p_sad, p_angry) - p_calm < m, answer calm.
Selection of m is done with actor-grouped CV on dev; test is only measured.
"""
import csv

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

DATA = "/data_local/chatty-cv-test"
CLASSES = ["calm", "happy", "sad", "angry"]
M2 = {"angry": [0, 2, 3, 5 + 1], "happy": [4], "sad": [6], "calm": [5, 7]}  # indices into EMO8, unused here
EMO8 = ["Anger", "Contempt", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"]

d = np.load("/w/work/hse_feats.npz")
Xd = d["Xd"].reshape(len(d["Xd"]), -1)
yd = d["yd"]
Xt = d["Xt"].reshape(len(d["Xt"]), -1)
yt = d["yt"]
rows = list(csv.DictReader(open(DATA + "/data/mood/dev/labels.csv")))
actors = np.array([r["actor"] for r in rows])
rows_t = list(csv.DictReader(open(DATA + "/data/mood/test/labels.csv")))
race_t = np.array([r["race"] for r in rows_t])
age_t = np.array([r["age_group"] for r in rows_t])


def apply_rule(probs, margin):
    p = probs.copy()
    out = []
    for row in p:
        k = int(row.argmax())
        lab = CLASSES[k]
        if lab in ("sad", "angry") and max(row[2], row[3]) - row[0] < margin:
            lab = "calm"
        out.append(lab)
    return np.array(out)


def metrics(pred, truth, groups_race=None, groups_age=None):
    f1 = {}
    for c in CLASSES:
        tp = sum(1 for t, p in zip(truth, pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(truth, pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(truth, pred) if t == c and p != c)
        f1[c] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0
    calm = [i for i, t in enumerate(truth) if t == "calm"]
    cerr = sum(pred[i] in ("sad", "angry") for i in calm) / len(calm)
    mf = float(np.mean(list(f1.values())))
    return mf, cerr, f1


def gaps(pred, truth, groups):
    def ba(idx):
        vals = []
        for c in CLASSES:
            ii = [i for i in idx if truth[i] == c]
            if ii:
                vals.append(sum(pred[i] == c for i in ii) / len(ii))
        return np.mean(vals) if vals else np.nan
    overall = ba(list(range(len(truth))))
    per = {}
    for g in sorted(set(groups)):
        idx = [i for i, x in enumerate(groups) if x == g]
        if len(idx) < 30 or g.lower() in ("", "unknown"):
            continue
        per[g] = ba(idx)
    if len(per) < 2:
        return float("nan")
    return max(0.0, overall - min(per.values()))


# actor-grouped CV on dev: pick the margin that keeps macro F1 while lowering calm errors
gkf = GroupKFold(n_splits=4)
margins = [0.0, 0.1, 0.2, 0.3, 0.5]
cv = {m: [] for m in margins}
for tr, te in gkf.split(Xd, yd, actors):
    clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(Xd[tr], yd[tr])
    probs = clf.predict_proba(Xd[te])
    for m in margins:
        f1, cerr, _ = metrics(apply_rule(probs, m), np.array([CLASSES[i] for i in yd[te]]))
        cv[m].append((f1, cerr))
print("dev CV (mean over folds):")
for m in margins:
    arr = np.array(cv[m])
    print(f"  margin {m}: macroF1 {arr[:, 0].mean():.4f}  calm->sad/angry {arr[:, 1].mean():.4f}")

clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(Xd, yd)
pt = clf.predict_proba(Xt)
yt_s = np.array([CLASSES[i] for i in yt])
print("test (measured, margin not fitted on it):")
for m in margins:
    pred = apply_rule(pt, m)
    f1, cerr, per = metrics(pred, yt_s)
    print(f"  margin {m}: macroF1 {f1:.4f}  calm->sad/angry {cerr:.4f}  "
          f"race gap {gaps(pred, yt_s, race_t):.4f}  age gap {gaps(pred, yt_s, age_t):.4f}")
