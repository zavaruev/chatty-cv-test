"""Compare heads on the HSEmotion 224px mood features (teacher search, analysis only)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

d = np.load("/w/work/hse_feats.npz")
Xd = d["Xd"].reshape(len(d["Xd"]), -1)
yd = d["yd"]
Xt = d["Xt"].reshape(len(d["Xt"]), -1)
yt = d["yt"]
print("features", Xd.shape, Xt.shape, flush=True)


def report(name, clf):
    pd = clf.predict(Xd)
    pt = clf.predict(Xt)
    print(f"{name}: dev {f1_score(yd, pd, average='macro'):.4f} test {f1_score(yt, pt, average='macro'):.4f}",
          flush=True)


for C in [0.01, 0.1]:
    report(f"LR C={C}", LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xd, yd))
for alpha in [0.1, 1.0]:
    report(f"MLP256 a={alpha}", MLPClassifier(hidden_layer_sizes=(256,), alpha=alpha, max_iter=300,
                                             early_stopping=False, random_state=0).fit(Xd, yd))
report("SVC rbf", SVC(C=3.0, gamma="scale", class_weight="balanced").fit(Xd, yd))
