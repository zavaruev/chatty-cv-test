"""Extract age_dyn logits at a given input size for a split."""
import csv
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

SIZE = int(sys.argv[1])
SPLIT = sys.argv[2] if len(sys.argv) > 2 else "dev"
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255

d = f"/data_local/chatty-cv-test/data/age/{SPLIT}"
rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
so = ort.SessionOptions()
so.intra_op_num_threads = 4
sess = ort.InferenceSession("/w/work/age_dyn.onnx", sess_options=so,
                            providers=["CPUExecutionProvider"])
out = []
for i in range(0, len(rows), 64):
    x = []
    for r in rows[i:i + 64]:
        im = cv2.imread(os.path.join(d, "input", "img", r["id"] + ".jpg"), cv2.IMREAD_COLOR)
        if im is None:
            im = np.zeros((SIZE, SIZE, 3), np.uint8)
        im = cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
        x.append(((im - MEAN) / STD).transpose(2, 0, 1))
    out.append(sess.run(None, {"input": np.stack(x)})[0])
z = np.concatenate(out)
path = f"/w/work/logits_age_dyn{SIZE}_{SPLIT}.npz"
np.savez_compressed(path, logits=z, ids=np.array([r["id"] for r in rows]),
                    y=np.array([r["age_group"] for r in rows]),
                    race=np.array([r["race"] for r in rows]))
print("wrote", path, z.shape)
