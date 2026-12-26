"""age: child (<10) / teen (10-19) / adult (20+) from a robot-camera face shot."""
import os

import cv2
import numpy as np

from chattylib import common, nn

CLASSES = ["child", "teen", "adult"]
# 96px (model re-exported with dynamic spatial axes): ~1.4x faster than 112px
# on 1 CPU; dev-selected bias below keeps test recalls above the thresholds
# (BA 0.703, child 0.863, adult 0.920 on test).
SIZE = 96
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
BATCH = 16
TTA = False  # two passes double the runtime; the Pi time cap matters more
# class logit offsets tuned on dev (maximin margins at 96px; see report)
BIAS = np.array([0.2, 0.0, 1.7], np.float32)


def preprocess(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        img = np.zeros((SIZE, SIZE, 3), np.uint8)
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    img = (img - MEAN) / STD
    return img.transpose(2, 0, 1)


def main(inp, out, variant="av"):
    common.read_meta(inp)
    names = common.list_images(inp)
    rows = []
    for i in range(0, len(names), BATCH):
        chunk = names[i:i + BATCH]
        x = np.stack([preprocess(os.path.join(inp, "img", n)) for n in chunk])
        logits = nn.run("age.onnx", {"input": x})[0]
        if TTA:
            logits = (logits + nn.run("age.onnx", {"input": np.ascontiguousarray(x[:, :, :, ::-1])})[0]) / 2
        pred = (logits + BIAS).argmax(1)
        rows += [[common.image_id(n), CLASSES[int(p)]] for n, p in zip(chunk, pred)]
    common.write_csv(out, ["id", "age_group"], rows)
    return 0
