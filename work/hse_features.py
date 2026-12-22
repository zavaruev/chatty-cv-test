"""Use HSEmotion's penultimate features + a small head trained on dev for the mood task."""
import csv
import os

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = "/w/data/chatty-cv-test-v1/chatty-cv-test"
SRC = "/root/.hsemotion/enet_b0_8_best_vgaf.onnx"
CLASSES = ["calm", "happy", "sad", "angry"]
FEAT_OUT = "onnx::Flatten_951"


def make_feature_model():
    m = onnx.load(SRC)
    node = [n for n in m.graph.node if FEAT_OUT in n.output][0]
    # the featurizer output is the input of Flatten
    flat = [n for n in m.graph.node if n.op_type == "Flatten" and FEAT_OUT in n.input][0]
    new = onnx.ModelProto()
    new.CopyFrom(m)
    del new.graph.node[:]
    keep = []
    for n in m.graph.node:
        keep.append(n)
        if n is flat:
            break
    new.graph.node.extend(keep)
    out = helper.make_tensor_value_info(FEAT_OUT, onnx.TensorProto.FLOAT, ["batch", 1280])
    new.graph.output.pop()
    new.graph.output.append(out)
    onnx.save(new, "/w/work/hse_feat.onnx")
    return "/w/work/hse_feat.onnx"


def load(split):
    d = os.path.join(ROOT, "data", "mood", split)
    rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    return [(os.path.join(d, "input", "img", r["id"] + ".jpg"), CLASSES.index(r["mood"])) for r in rows]


def embed(sess, items):
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    out = []
    iname = sess.get_inputs()[0].name
    for i in range(0, len(items), 32):
        batch = []
        for p, _ in items[i:i + 32]:
            im = cv2.resize(cv2.imread(p), (224, 224)).astype(np.float32) / 255.0
            batch.append(((im - mean) / std).transpose(2, 0, 1))
        out.append(sess.run(None, {iname: np.stack(batch)})[0])
    return np.concatenate(out)


if __name__ == "__main__":
    sess = ort.InferenceSession(make_feature_model(), providers=["CPUExecutionProvider"])
    dev, test = load("dev"), load("test")
    Xd, yd = embed(sess, dev), np.array([y for _, y in dev])
    Xt, yt = embed(sess, test), np.array([y for _, y in test])
    np.savez("/w/work/hse_feats.npz", Xd=Xd, yd=yd, Xt=Xt, yt=yt)
    print("features", Xd.shape, Xt.shape)
    best = None
    for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3]:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xd, yd)
        pd = clf.predict(Xd)
        pt = clf.predict(Xt)
        print(f"C {C}: dev {f1_score(yd, pd, average='macro'):.4f} test {f1_score(yt, pt, average='macro'):.4f}")
