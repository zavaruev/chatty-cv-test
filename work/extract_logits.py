"""Extract deployed-ONNX logits for age/mood on a split (for dev-side calibration).

  python work/extract_logits.py age dev
  python work/extract_logits.py mood test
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
LABEL_COL = {"age": "age_group", "mood": "mood"}


def main():
    task, split = sys.argv[1], sys.argv[2]
    d = os.path.join(DATA, "data", task, split)
    rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    sess = ort.InferenceSession(
        f"/w/solution/chattylib/models/{task}.onnx",
        providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    logits = []
    for i in range(0, len(rows), 64):
        x = []
        for r in rows[i:i + 64]:
            p = os.path.join(d, "input", "img", r["id"] + ".jpg")
            im = cv2.imread(p, cv2.IMREAD_COLOR)
            if im is None:
                im = np.zeros((SIZE, SIZE, 3), np.uint8)
            im = cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
            x.append(((im - MEAN) / STD).transpose(2, 0, 1))
        logits.append(sess.run(None, {iname: np.stack(x)})[0])
        if i % 640 == 0:
            print(task, split, i, "/", len(rows), flush=True)
    z = np.concatenate(logits)
    out = f"/w/work/logits_{task}_{split}.npz"
    np.savez_compressed(
        out, logits=z,
        ids=np.array([r["id"] for r in rows]),
        y=np.array([r[LABEL_COL[task]] for r in rows]),
        race=np.array([r.get("race", "") for r in rows]),
        age_group=np.array([r.get("age_group", "") for r in rows]),
        actor=np.array([r.get("actor", "") for r in rows]))
    print("wrote", out, z.shape)


if __name__ == "__main__":
    main()
