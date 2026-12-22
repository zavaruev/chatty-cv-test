"""Tune a confidence threshold that turns low-confidence gestures into no_gesture.

  python work/tune_gesture_conf.py
Reports dev macro F1 (9 gestures) and false-on-no_gesture for each threshold.
"""
import csv
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, "/w/solution")
from tasks.gestures import CLASSES, HEIGHT, MEAN, STD, WIDTH, preprocess  # noqa: E402

DATA = "/data_local/chatty-cv-test"
d = os.path.join(DATA, "data", "gestures", "dev")
rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
sess = ort.InferenceSession("/w/solution/chattylib/models/gestures.onnx", providers=["CPUExecutionProvider"])
probs = []
for i in range(0, len(rows), 32):
    x = np.stack([preprocess(os.path.join(d, "input", "img", r["id"] + ".jpg")) for r in rows[i:i + 32]])
    z = sess.run(None, {"input": x})[0]
    z = np.exp(z - z.max(1, keepdims=True))
    probs.append(z / z.sum(1, keepdims=True))
probs = np.concatenate(probs)
truth = [r["gesture"] for r in rows]
pred = [CLASSES[i] for i in probs.argmax(1)]
gest = [c for c in CLASSES if c != "no_gesture"]
for thr in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    p = [("no_gesture" if probs[i].max() < thr else pred[i]) for i in range(len(rows))]
    f1s = []
    for c in gest:
        tp = sum(1 for t, q in zip(truth, p) if t == c and q == c)
        fp = sum(1 for t, q in zip(truth, p) if t != c and q == c)
        fn = sum(1 for t, q in zip(truth, p) if t == c and q != c)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0)
    nog = [i for i, t in enumerate(truth) if t == "no_gesture"]
    false = sum(p[i] != "no_gesture" for i in nog) / len(nog)
    print(f"thr {thr}: macroF1 {np.mean(f1s):.4f} false_on_no_gesture {false:.4f}")
