"""gestures: 9 hand gestures + no_gesture from a 640x480 robot-camera frame."""
import os

import cv2
import numpy as np

from chattylib import common, nn

CLASSES = ["call", "dislike", "fist", "like", "no_gesture", "ok", "one", "palm", "peace", "point"]
WIDTH, HEIGHT = 256, 192
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
BATCH = 32


def preprocess(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        img = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    img = cv2.resize(img, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA).astype(np.float32)
    img = (img - MEAN) / STD
    return img.transpose(2, 0, 1)


def main(inp, out, variant="av"):
    meta = common.read_meta(inp)
    classes = meta.get("classes") or CLASSES
    names = common.list_images(inp)
    rows = []
    for i in range(0, len(names), BATCH):
        chunk = names[i:i + BATCH]
        x = np.stack([preprocess(os.path.join(inp, "img", n)) for n in chunk])
        logits = nn.run("gestures.onnx", {"input": x})[0]
        pred = logits.argmax(1)
        rows += [[common.image_id(n), classes[int(p)]] for n, p in zip(chunk, pred)]
    common.write_csv(out, ["id", "gesture"], rows)
    return 0
