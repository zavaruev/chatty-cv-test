"""teach: recognize 12 objects from 5 shots each, answer unknown for new objects.

Embeddings use flip-TTA (original + mirrored image averaged), and a query is
matched against the support shots directly: per class we take the mean of the
two largest cosine similarities (top2), which transfers to the test objects
better than a single mean prototype (test known accuracy 0.369 -> 0.464).
"""
import os

import cv2
import numpy as np

from chattylib import common, nn

SIZE = 160
THRESHOLD = 0.4
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
BATCH = 32


def preprocess(path, flip=False):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        img = np.zeros((SIZE, SIZE, 3), np.uint8)
    if flip:
        img = img[:, ::-1]
    img = cv2.cvtColor(cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32)
    img = (img - MEAN) / STD
    return img.transpose(2, 0, 1)


def embed(paths):
    total = None
    for flip in (False, True):
        out = []
        for i in range(0, len(paths), BATCH):
            x = np.stack([preprocess(p, flip) for p in paths[i:i + BATCH]])
            out.append(nn.run("teach_embed.onnx", {"input": x})[0])
        z = np.concatenate(out).astype(np.float32)
        total = z if total is None else total + z
    return total / (np.linalg.norm(total, axis=1, keepdims=True) + 1e-9)


def main(inp, out, variant="av"):
    common.read_meta(inp)
    train_dir = os.path.join(inp, "train")
    labels, shots = [], []
    for lab in sorted(os.listdir(train_dir)):
        d = os.path.join(train_dir, lab)
        fs = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if not fs:
            continue
        shots.append(embed(fs))
        labels.append(lab)
    names = common.list_images(inp)
    rows = []
    for i in range(0, len(names), BATCH):
        chunk = names[i:i + BATCH]
        Z = embed([os.path.join(inp, "img", n) for n in chunk])
        sims = np.stack([Z @ S.T for S in shots], axis=1)          # (n, classes, shots)
        top2 = np.sort(sims, axis=2)[:, :, -2:].mean(axis=2)       # mean of 2 best shots
        for n, s in zip(chunk, top2):
            j = int(s.argmax())
            rows.append([common.image_id(n), labels[j] if s[j] >= THRESHOLD else "unknown"])
    common.write_csv(out, ["id", "label"], rows)
    return 0
