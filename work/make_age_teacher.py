"""Build soft-label teacher targets for age distillation (HSE 224px features + LR).

The regularisation is chosen on dev only (C=0.1 has the best dev balanced accuracy).
"""
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression

d = np.load("/w/work/hse_age_224.npz")
Xd = d["Xd"].reshape(len(d["Xd"]), -1)
yd = d["yd"]
ids = d["id"]
clf = LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced").fit(Xd, yd)
probs = clf.predict_proba(Xd).astype(np.float32)
np.savez("/w/work/age_teacher.npz", ids=ids, probs=probs)
pickle.dump(clf, open("/w/work/age_teacher_lr.pkl", "wb"))
print("saved", len(ids), probs[:2])
