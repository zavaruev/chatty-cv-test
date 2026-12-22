"""Analyse teach similarities on dev and test: top-1 accuracy without threshold and score distributions."""
import csv
import os

import cv2
import numpy as np
import onnxruntime as ort

DATA = "/data_local/chatty-cv-test"
MODEL = "/w/solution/chattylib/models/teach_embed.onnx"
SIZE = 160
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255

sess = ort.InferenceSession(MODEL, providers=ort.get_available_providers())
iname = sess.get_inputs()[0].name


def embed(paths):
    out = []
    for i in range(0, len(paths), 32):
        x = []
        for p in paths[i:i + 32]:
            im = cv2.cvtColor(cv2.resize(cv2.imread(p), (SIZE, SIZE)), cv2.COLOR_BGR2RGB).astype(np.float32)
            x.append(((im - MEAN) / STD).transpose(2, 0, 1))
        out.append(sess.run(None, {iname: np.stack(x)})[0])
    z = np.concatenate(out)
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)


for split in ["dev", "test"]:
    d = os.path.join(DATA, "data", "teach", split, "input")
    train = {lab: [os.path.join(d, "train", lab, f) for f in sorted(os.listdir(os.path.join(d, "train", lab)))]
             for lab in sorted(os.listdir(os.path.join(d, "train")))}
    labels = list(csv.DictReader(open(os.path.join(DATA, "data", "teach", split, "labels.csv"), encoding="utf-8")))
    img = [(r["id"], os.path.join(d, "img", r["id"] + ".jpg"), r["label"]) for r in labels]
    P, plab = [], []
    for lab, paths in train.items():
        z = embed(paths).mean(0)
        P.append(z / np.linalg.norm(z))
        plab.append(lab)
    P = np.stack(P)
    Z = embed([p for _, p, _ in img])
    sim = Z @ P.T
    truth = [t for _, _, t in img]
    best = sim.max(1)
    pred = [plab[i] for i in sim.argmax(1)]
    known = [(p, t, b) for p, t, b in zip(pred, truth, best) if t != "unknown"]
    unk = [(p, t, b) for p, t, b in zip(pred, truth, best) if t == "unknown"]
    print(f"== {split}: top1 known (no thr) {np.mean([p == t for p, t, b in known]):.3f}")
    for q in [10, 25, 50, 75, 90]:
        print(f"   known best-sim p{q}: {np.percentile([b for _, _, b in known], q):.3f}   "
              f"unknown p{q}: {np.percentile([b for _, _, b in unk], q):.3f}")
