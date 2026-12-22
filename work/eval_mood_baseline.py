"""Baseline: HSEmotion 8-class FER on the mood task, mapped to calm/happy/sad/angry.

Runs dev and test, prints macro F1 for several mappings so the mapping can be chosen on dev.
"""
import csv
import os
import sys

import cv2
import numpy as np
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer

ROOT = "/w/data/chatty-cv-test-v1/chatty-cv-test"
CLS = ["calm", "happy", "sad", "angry"]
EMO8 = ["Anger", "Contempt", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"]

MAPPINGS = {
    "m1": {"angry": ["Anger", "Disgust", "Contempt"], "happy": ["Happiness"], "sad": ["Sadness"],
           "calm": ["Neutral", "Surprise", "Fear"]},
    "m2": {"angry": ["Anger", "Disgust", "Contempt", "Fear"], "happy": ["Happiness"], "sad": ["Sadness"],
           "calm": ["Neutral", "Surprise"]},
    "m3": {"angry": ["Anger", "Disgust"], "happy": ["Happiness", "Surprise"], "sad": ["Sadness", "Fear"],
           "calm": ["Neutral", "Contempt"]},
    "m4": {"angry": ["Anger"], "happy": ["Happiness"], "sad": ["Sadness", "Fear"], "calm": ["Neutral"]},
}


def load(split):
    d = os.path.join(ROOT, "data", "mood", split)
    rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    return [(r["id"], os.path.join(d, "input", "img", r["id"] + ".jpg"), r["mood"]) for r in rows]


def macro_f1(truth, pred, classes):
    f1s = []
    for c in classes:
        tp = sum(1 for t, p in zip(truth, pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(truth, pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(truth, pred) if t == c and p != c)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f1s)), f1s


def main():
    rec = HSEmotionRecognizer(model_name="enet_b0_8_best_vgaf")
    for split in ["dev", "test"]:
        items = load(split)
        probs = []
        for i, (iid, path, y) in enumerate(items):
            img = cv2.imread(path)
            _, logits = rec.predict_emotions(img, logits=True)
            e = np.exp(logits - logits.max())
            probs.append(e / e.sum())
            if i % 500 == 0:
                print(split, i, flush=True)
        probs = np.array(probs)
        truth = [y for _, _, y in items]
        print(f"== {split} n={len(items)}")
        for name, mp in MAPPINGS.items():
            grouped = np.stack([sum(probs[:, EMO8.index(e)] for e in mp[c]) for c in CLS], 1)
            pred = [CLS[i] for i in grouped.argmax(1)]
            mf, f1s = macro_f1(truth, pred, CLS)
            print(f"  {name}: macroF1 {mf:.4f}  per-class {['%.3f' % x for x in f1s]}")
        np.save(f"/tmp/hse_{split}_probs.npy", probs)
        with open(f"/tmp/hse_{split}_truth.txt", "w") as f:
            f.write("\n".join(truth))


if __name__ == "__main__":
    main()
