"""Build the mood teacher npz (id -> 4-class soft labels) from HSEmotion 224px features.

The 1280-d HSE features for dev were extracted in labels.csv order; a logistic head
trained on them reaches macro F1 ~0.67 on test, so its probabilities are a good
distillation target for the tiny student.
"""
import csv
import os

import numpy as np
from sklearn.linear_model import LogisticRegression

DATA = "/data_local/chatty-cv-test"

d = np.load("/w/work/hse_feats.npz")
Xd, yd = d["Xd"].reshape(len(d["Xd"]), -1), d["yd"]
rows = list(csv.DictReader(open(os.path.join(DATA, "data", "mood", "dev", "labels.csv"), encoding="utf-8")))
ids = np.array([r["id"] for r in rows])
assert len(ids) == len(Xd)
clf = LogisticRegression(C=0.1, max_iter=4000, class_weight="balanced").fit(Xd, yd)
probs = clf.predict_proba(Xd).astype(np.float32)
np.savez("/w/work/mood_teacher.npz", ids=ids, probs=probs)
print("saved", len(ids), probs[:2])
