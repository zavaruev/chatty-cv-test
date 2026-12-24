"""Flip-TTA teach embeddings: average normal + horizontally flipped embeddings."""
import csv
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

DATA = "/data_local/chatty-cv-test"
SIZE = 160
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def prep(path, flip):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        img = np.zeros((SIZE, SIZE, 3), np.uint8)
    if flip:
        img = img[:, ::-1]
    img = cv2.cvtColor(cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2RGB).astype(np.float32)
    return ((img - MEAN) / STD).transpose(2, 0, 1)


def embed_all(sess, iname, paths, flip):
    out = []
    for i in range(0, len(paths), 32):
        x = np.stack([prep(p, flip) for p in paths[i:i + 32]])
        out.append(sess.run(None, {iname: x})[0])
    z = np.concatenate(out).astype(np.float32)
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)


def main():
    split = sys.argv[1]
    d = os.path.join(DATA, "data", "teach", split)
    inp = os.path.join(d, "input")
    base = np.load(f"/w/work/teach_emb_{split}.npz", allow_pickle=True)
    sess = ort.InferenceSession("/w/solution/chattylib/models/teach_embed.onnx",
                                providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    sup_paths, sup_labels = [], []
    for lab in sorted(os.listdir(os.path.join(inp, "train"))):
        dd = os.path.join(inp, "train", lab)
        for f in sorted(os.listdir(dd)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                sup_paths.append(os.path.join(dd, f)); sup_labels.append(lab)
    assert sup_labels == list(base["sup_labels"])
    rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    q_paths = [os.path.join(inp, "img", r["id"] + ".jpg") for r in rows]
    sup = base["sup"] + embed_all(sess, iname, sup_paths, True)
    qry = base["qry"] + embed_all(sess, iname, q_paths, True)
    sup /= (np.linalg.norm(sup, axis=1, keepdims=True) + 1e-9)
    qry /= (np.linalg.norm(qry, axis=1, keepdims=True) + 1e-9)
    np.savez_compressed(f"/w/work/teach_emb_tta_{split}.npz", sup=sup,
                        sup_labels=base["sup_labels"], qry=qry,
                        ids=base["ids"], y=base["y"])
    print("wrote tta", split)


if __name__ == "__main__":
    main()
