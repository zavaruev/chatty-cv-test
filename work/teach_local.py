"""Teach with local feature-map matching instead of global average pooling.

The same backbone forward pass, but each patch of the feature map is matched
bidirectionally against all patches of the 5 training shots of an object.
"""
import csv
import os

import cv2
import numpy as np
import onnxruntime as ort

DATA = "/data_local/chatty-cv-test"
MODEL = "/w/work/teach_map.onnx"
SIZE = 160
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255

sess = ort.InferenceSession(MODEL, providers=ort.get_available_providers())
iname = sess.get_inputs()[0].name
print("providers", sess.get_providers(), flush=True)


def embed(paths):
    out = []
    for i in range(0, len(paths), 16):
        x = []
        for p in paths[i:i + 16]:
            im = cv2.resize(cv2.imread(p), (SIZE, SIZE)).astype(np.float32)
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            x.append(((im - MEAN) / STD).transpose(2, 0, 1))
        z = sess.run(None, {iname: np.stack(x)})[0]          # B,C,h,w
        z = z.reshape(len(x), z.shape[1], -1).transpose(0, 2, 1)  # B,hw,C
        z = z / (np.linalg.norm(z, axis=2, keepdims=True) + 1e-9)
        out.append(z)
    return np.concatenate(out)


def match(q, p):
    """symmetric patch matching between query (hwq,C) and prototype (hwp,C)."""
    s = q @ p.T
    return 0.5 * (s.max(1).mean() + s.max(0).mean())


for split in ["dev", "test"]:
    d = os.path.join(DATA, "data", "teach", split, "input")
    train = {lab: [os.path.join(d, "train", lab, f) for f in sorted(os.listdir(os.path.join(d, "train", lab)))]
             for lab in sorted(os.listdir(os.path.join(d, "train")))}
    labels = list(csv.DictReader(open(os.path.join(DATA, "data", "teach", split, "labels.csv"), encoding="utf-8")))
    img = [(r["id"], os.path.join(d, "img", r["id"] + ".jpg"), r["label"]) for r in labels]
    protos, plab = {}, []
    for lab, paths in train.items():
        z = embed(paths)
        protos[lab] = z.reshape(-1, z.shape[2])
        plab.append(lab)
    Z = embed([p for _, p, _ in img])
    truth = [t for _, _, t in img]
    scores = np.zeros((len(Z), len(plab)), np.float32)
    for i in range(len(Z)):
        for j, lab in enumerate(plab):
            scores[i, j] = match(Z[i], protos[lab])
    best = scores.max(1)
    pred = [plab[i] for i in scores.argmax(1)]
    known = [(p, t, b) for p, t, b in zip(pred, truth, best) if t != "unknown"]
    unk = [(p, t, b) for p, t, b in zip(pred, truth, best) if t == "unknown"]
    print(f"== {split}: top1 known (no thr) {np.mean([p == t for p, t, b in known]):.3f}", flush=True)
    for q in [10, 50, 90]:
        print(f"   known sim p{q} {np.percentile([b for _, _, b in known], q):.3f}  "
              f"unknown sim p{q} {np.percentile([b for _, _, b in unk], q):.3f}", flush=True)
    for thr in [0.5, 0.6, 0.7, 0.8, 0.9]:
        ka = np.mean([(p if b >= thr else "unknown") == t for p, t, b in zip(pred, truth, best) if t != "unknown"])
        ua = np.mean([b >= thr for p, t, b in zip(pred, truth, best) if t == "unknown"])
        print(f"   thr {thr}: known acc {ka:.3f} unknown accepted {ua:.3f}", flush=True)
