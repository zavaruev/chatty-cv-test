"""Tune per-class logit biases on dev and report the official task metrics on test.

  python work/tune_bias.py mood
  python work/tune_bias.py age
"""
import csv
import itertools
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, "/w/solution")
from chattylib import common  # noqa: E402

DATA = "/data_local/chatty-cv-test"
CFG = {
    "age": {"classes": ["child", "teen", "adult"], "col": "age_group", "size": 112, "model": "age.onnx"},
    "mood": {"classes": ["calm", "happy", "sad", "angry"], "col": "mood", "size": 112, "model": "mood.onnx"},
}
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def run_logits(sess, task, split):
    c = CFG[task]
    d = os.path.join(DATA, "data", task, split)
    rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    out = []
    for i in range(0, len(rows), 64):
        x = []
        for r in rows[i:i + 64]:
            im = cv2.resize(cv2.imread(os.path.join(d, "input", "img", r["id"] + ".jpg")), (c["size"], c["size"]))
            im = ((im.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)
            x.append(im)
        x = np.stack(x)
        iname = sess.get_inputs()[0].name
        z = sess.run(None, {iname: x})[0] + sess.run(None, {iname: np.ascontiguousarray(x[:, :, :, ::-1])})[0]
        out.append(z / 2)
    return np.concatenate(out), rows


def summarize(task, logits, rows, bias):
    c = CFG[task]
    classes = c["classes"]
    pred = [classes[i] for i in (logits + bias).argmax(1)]
    truth = [r[c["col"]] for r in rows]
    rec = {}
    for cl in classes:
        idx = [i for i, t in enumerate(truth) if t == cl]
        rec[cl] = sum(pred[i] == cl for i in idx) / len(idx)
    if task == "age":
        ba = np.mean(list(rec.values()))
        return ba, {"balanced accuracy": ba, "recalls": rec}
    f1 = {}
    for cl in classes:
        tp = sum(1 for t, p in zip(truth, pred) if t == cl and p == cl)
        fp = sum(1 for t, p in zip(truth, pred) if t != cl and p == cl)
        fn = sum(1 for t, p in zip(truth, pred) if t == cl and p != cl)
        f1[cl] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0
    calm = [i for i, t in enumerate(truth) if t == "calm"]
    cerr = sum(pred[i] in ("sad", "angry") for i in calm) / len(calm)
    return float(np.mean(list(f1.values()))), {"macro F1": float(np.mean(list(f1.values()))),
                                               "calm->sad/angry": cerr, "f1": f1}


def group_gap(task, logits, rows, bias):
    c = CFG[task]
    classes = c["classes"]
    pred = [classes[i] for i in (logits + bias).argmax(1)]
    truth = [r[c["col"]] for r in rows]
    groups = rows  # list of dicts

    def ba(idx):
        recs = []
        for cl in classes:
            ii = [i for i in idx if truth[i] == cl]
            if ii:
                recs.append(sum(pred[i] == cl for i in ii) / len(ii))
        return np.mean(recs) if recs else float("nan")

    overall = ba(list(range(len(rows))))
    res = {}
    for gcol in (["race", "age_group"] if task == "mood" else ["race"]):
        per = {}
        for g in sorted(set(r[gcol] for r in groups)):
            idx = [i for i, r in enumerate(groups) if r[gcol] == g]
            if len(idx) < 30 or g.strip().lower() in ("", "unknown"):
                continue
            per[g] = ba(idx)
        if len(per) >= 2:
            res[gcol] = max(0.0, overall - min(per.values()))
    return res


def main(task):
    c = CFG[task]
    sess = ort.InferenceSession(os.path.join("/w/solution/chattylib/models", c["model"]),
                                providers=["CPUExecutionProvider"])
    zd, rd = run_logits(sess, task, "dev")
    best = None
    grid = [np.arange(-0.6, 0.61, 0.2) for _ in c["classes"]]
    for b in itertools.product(*grid):
        bias = np.array(b, np.float32)
        score, info = summarize(task, zd, rd, bias)
        if task == "mood":
            score -= 0.8 * max(0.0, info["calm->sad/angry"] - 0.04)
            gaps = group_gap(task, zd, rd, bias)
            score -= 0.5 * sum(max(0.0, g - 0.03) for g in gaps.values())
        if best is None or score > best[0]:
            best = (score, bias, info, group_gap(task, zd, rd, bias))
    _, bias, info, gaps = best
    print(task, "best dev bias", bias.tolist(), info, "gaps", gaps)
    with open(f"/w/work/{task}_bias.txt", "w") as f:
        f.write(" ".join(f"{v:.4f}" for v in bias))
    zt, rt = run_logits(sess, task, "test")
    score, info = summarize(task, zt, rt, bias)
    print(task, "TEST", info, "gaps", group_gap(task, zt, rt, bias))


if __name__ == "__main__":
    main(sys.argv[1])
