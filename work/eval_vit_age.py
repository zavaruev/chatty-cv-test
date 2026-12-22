"""Evaluate the FairFace ViT age teacher on the age test split (GPU via onnxruntime-gpu)."""
import csv
import os

import cv2
import numpy as np
import onnxruntime as ort

DATA = "/data_local/chatty-cv-test"
MODEL = "/w/work/models/fairface_age.onnx"
CLS = ["child", "teen", "adult"]
BINMAP = np.array([0, 0, 1, 2, 2, 2, 2, 2, 2])

sess = ort.InferenceSession(MODEL, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
print("providers", sess.get_providers(), flush=True)
iname = sess.get_inputs()[0].name
for split in ["dev", "test"]:
    d = os.path.join(DATA, "data", "age", split)
    rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    truth, pred = [], []
    for i in range(0, len(rows), 64):
        batch = []
        for r in rows[i:i + 64]:
            im = cv2.resize(cv2.imread(os.path.join(d, "input", "img", r["id"] + ".jpg")), (224, 224))
            im = im.astype(np.float32) / 255.0
            im = (im - 0.5) / 0.5
            batch.append(im.transpose(2, 0, 1))
            truth.append(r["age_group"])
        z = sess.run(None, {iname: np.stack(batch).astype(np.float32)})[0]
        pred += [CLS[k] for k in BINMAP[z.argmax(1)]]
        if i % 3200 == 0:
            print(split, i, flush=True)
    rec = {}
    for c in CLS:
        idx = [k for k, t in enumerate(truth) if t == c]
        rec[c] = sum(pred[k] == c for k in idx) / len(idx)
    print(split, "recalls", {k: round(v, 3) for k, v in rec.items()}, "BA", round(sum(rec.values()) / 3, 4), flush=True)
