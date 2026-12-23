"""Quick GPU evaluation of an age ONNX model on the test split.

  python work/eval_age_onnx_gpu.py /w/work/age_distill_b0.onnx
"""
import csv
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

DATA = "/data_local/chatty-cv-test"
SIZE = 112
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
CLASSES = ["child", "teen", "adult"]

path = sys.argv[1]
sess = ort.InferenceSession(path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
iname = sess.get_inputs()[0].name
d = os.path.join(DATA, "data", "age", "test")
rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
truth, pred = [], []
for i in range(0, len(rows), 128):
    x = []
    for r in rows[i:i + 128]:
        im = cv2.resize(cv2.imread(os.path.join(d, "input", "img", r["id"] + ".jpg")), (SIZE, SIZE)).astype(np.float32)
        x.append(((im - MEAN) / STD).transpose(2, 0, 1))
        truth.append(r["age_group"])
    z = sess.run(None, {iname: np.stack(x)})[0]
    pred += [CLASSES[k] for k in z.argmax(1)]
rec = {}
for c in CLASSES:
    idx = [k for k, t in enumerate(truth) if t == c]
    rec[c] = sum(pred[k] == c for k in idx) / len(idx)
print(path, "recalls", {k: round(v, 3) for k, v in rec.items()}, "BA", round(float(np.mean(list(rec.values()))), 4))
