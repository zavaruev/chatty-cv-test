"""Extract HSEmotion penultimate features for a classification task (dev+test) at a given size.

  python work/hse_extract.py age 128
  python work/hse_extract.py mood 128
Saves /w/work/hse_<task>_<size>.npz with Xd/yd/idd and Xt/yt/idt.
"""
import csv
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

DATA = "/data_local/chatty-cv-test"
FEAT = "/w/work/hse_feat_dyn.onnx"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def items(task, split):
    d = os.path.join(DATA, "data", task, split)
    rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    col = {"age": "age_group", "mood": "mood", "gestures": "gesture"}[task]
    return [(r["id"], os.path.join(d, "input", "img", r["id"] + ".jpg"), r[col]) for r in rows]


def main(task, size):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 12
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if os.environ.get("CHATTY_GPU") else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(FEAT, sess_options=so, providers=providers)
    iname = sess.get_inputs()[0].name
    out = {}
    for split in ["dev", "test"]:
        its = items(task, split)
        feats = []
        for i in range(0, len(its), 32):
            batch = []
            for _, p, _ in its[i:i + 32]:
                im = cv2.imread(p)
                if im is None:
                    im = np.zeros((size, size, 3), np.uint8)
                im = cv2.resize(im, (size, size)).astype(np.float32) / 255.0
                batch.append(((im - MEAN) / STD).transpose(2, 0, 1))
            feats.append(sess.run(None, {iname: np.stack(batch)})[0])
            if i % 3200 == 0:
                print(task, size, split, i, flush=True)
        out[f"X{split[0]}"] = np.concatenate(feats).reshape(len(its), -1)
        out[f"y{split[0]}"] = np.array([y for _, _, y in its])
        out[f"i{split[0]}"] = np.array([i for i, _, _ in its])
        print(task, size, split, "done", len(its), flush=True)
    np.savez(f"/w/work/hse_{task}_{size}.npz", **out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 128)
