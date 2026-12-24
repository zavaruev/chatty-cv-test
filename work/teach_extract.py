"""Extract teach_embed embeddings for support shots and queries of a split."""
import csv
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, "/w/solution")
sys.path.insert(0, "/w/solution/tasks")
import teach as teach_task  # noqa: E402

DATA = "/data_local/chatty-cv-test"


def embed_all(sess, iname, paths):
    out = []
    for i in range(0, len(paths), 32):
        x = np.stack([teach_task.preprocess(p) for p in paths[i:i + 32]])
        out.append(sess.run(None, {iname: x})[0])
    z = np.concatenate(out).astype(np.float32)
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)


def main():
    split = sys.argv[1]
    d = os.path.join(DATA, "data", "teach", split)
    inp = os.path.join(d, "input")
    sess = ort.InferenceSession("/w/solution/chattylib/models/teach_embed.onnx",
                                providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    sup_paths, sup_labels = [], []
    for lab in sorted(os.listdir(os.path.join(inp, "train"))):
        dd = os.path.join(inp, "train", lab)
        for f in sorted(os.listdir(dd)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                sup_paths.append(os.path.join(dd, f))
                sup_labels.append(lab)
    rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    q_paths = [os.path.join(inp, "img", r["id"] + ".jpg") for r in rows]
    np.savez_compressed(
        f"/w/work/teach_emb_{split}.npz",
        sup=embed_all(sess, iname, sup_paths), sup_labels=np.array(sup_labels),
        qry=embed_all(sess, iname, q_paths), ids=np.array([r["id"] for r in rows]),
        y=np.array([r["label"] for r in rows]))
    print("wrote", split, len(sup_paths), len(q_paths))


if __name__ == "__main__":
    main()
