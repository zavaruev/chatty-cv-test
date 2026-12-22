"""Evaluate a linear head on the HSEmotion 224px features for the age task (analysis only)."""
import numpy as np
from sklearn.linear_model import LogisticRegression

d = np.load("/w/work/hse_age_224.npz")
Xd = d["Xd"].reshape(len(d["Xd"]), -1)
yd = d["yd"]
Xt = d["Xt"].reshape(len(d["Xt"]), -1)
yt = d["yt"]
classes = ["child", "teen", "adult"]
print("features", Xd.shape, Xt.shape, flush=True)
for C in [0.01, 0.1, 1.0]:
    clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced").fit(Xd, yd)
    for split, X, y in (("dev", Xd, yd), ("test", Xt, yt)):
        p = clf.predict(X)
        rec = [sum(p[y == c] == c) / max((y == c).sum(), 1) for c in classes]
        print(f"C {C} {split}: BA {np.mean(rec):.4f} recalls {[round(r, 3) for r in rec]}", flush=True)
