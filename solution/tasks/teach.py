"""teach: recognize 12 objects from 5 shots each, answer unknown for new objects."""
import os

import cv2
import numpy as np

from chattylib import common, nn

SIZE = 160
THRESHOLD = 0.5
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
BATCH = 32


def preprocess(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        img = np.zeros((SIZE, SIZE, 3), np.uint8)
    img = cv2.cvtColor(cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32)
    img = (img - MEAN) / STD
    return img.transpose(2, 0, 1)


def embed(paths):
    out = []
    for i in range(0, len(paths), BATCH):
        x = np.stack([preprocess(p) for p in paths[i:i + BATCH]])
        z = nn.run("teach_embed.onnx", {"input": x})[0]
        out.append(z)
    z = np.concatenate(out).astype(np.float32)
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)


def main(inp, out, variant="av"):
    common.read_meta(inp)
    train_dir = os.path.join(inp, "train")
    labels, protos = [], []
    for lab in sorted(os.listdir(train_dir)):
        d = os.path.join(train_dir, lab)
        fs = [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if not fs:
            continue
        z = embed(fs).mean(0)
        protos.append(z / (np.linalg.norm(z) + 1e-9))
        labels.append(lab)
    P = np.stack(protos)
    names = common.list_images(inp)
    rows = []
    for i in range(0, len(names), BATCH):
        chunk = names[i:i + BATCH]
        Z = embed([os.path.join(inp, "img", n) for n in chunk])
        sim = Z @ P.T
        for n, s in zip(chunk, sim):
            j = int(s.argmax())
            rows.append([common.image_id(n), labels[j] if s[j] >= THRESHOLD else "unknown"])
    common.write_csv(out, ["id", "label"], rows)
    return 0
