"""1-core timing (preprocess+infer) of age_dyn.onnx at several input sizes."""
import csv
import os
import time

import cv2
import numpy as np
import onnxruntime as ort

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
d = "/data_local/chatty-cv-test/data/age/test"
rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"))))[:256]


def batch(size, interp):
    x = []
    for r in rows:
        im = cv2.imread(os.path.join(d, "input", "img", r["id"] + ".jpg"), cv2.IMREAD_COLOR)
        im = cv2.resize(im, (size, size), interpolation=interp).astype(np.float32)
        x.append(((im - MEAN) / STD).transpose(2, 0, 1))
    return x


for size, interp, tag in [(112, cv2.INTER_AREA, "112 AREA"), (96, cv2.INTER_AREA, "96 AREA"),
                          (88, cv2.INTER_AREA, "88 AREA"), (80, cv2.INTER_AREA, "80 AREA"),
                          (72, cv2.INTER_AREA, "72 AREA"), (80, cv2.INTER_LINEAR, "80 LINEAR"),
                          (64, cv2.INTER_AREA, "64 AREA")]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession("/w/work/age_dyn.onnx", sess_options=so,
                                providers=["CPUExecutionProvider"])
    xs = batch(size, interp)
    t0 = time.time()
    for i in range(0, len(xs), 16):
        sess.run(None, {"input": np.stack(xs[i:i + 16])})
    dt = time.time() - t0
    print(f"{tag}: {dt/len(xs)*1000:.1f} ms/img -> est full {dt/len(xs)*10954:.0f}s", flush=True)
