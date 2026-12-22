import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

d = np.load("/w/work/hse_feats.npz")
Xd = d["Xd"].reshape(len(d["Xd"]), -1)
yd = d["yd"]
Xt = d["Xt"].reshape(len(d["Xt"]), -1)
yt = d["yt"]
print("features", Xd.shape, Xt.shape)
for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3]:
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xd, yd)
    fd = f1_score(yd, clf.predict(Xd), average="macro")
    ft = f1_score(yt, clf.predict(Xt), average="macro")
    print("C", C, "dev %.4f test %.4f" % (fd, ft))
