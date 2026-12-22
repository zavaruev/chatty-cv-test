"""gestures: 9 hand gestures + no_gesture from a 640x480 robot-camera frame."""
import os

import cv2
import numpy as np

from chattylib import common, nn

CLASSES = ["call", "dislike", "fist", "like", "no_gesture", "ok", "one", "palm", "peace", "point"]
WIDTH, HEIGHT = 320, 240
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
BATCH = 32
# below this max softmax probability we answer no_gesture (fewer false gestures on empty frames)
CONF_THRESHOLD = 0.8


def preprocess(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        img = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    img = cv2.resize(img, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA).astype(np.float32)
    img = (img - MEAN) / STD
    return img.transpose(2, 0, 1)


def main(inp, out, variant="av"):
    common.read_meta(inp)
    # fixed class order used at training time (meta.json lists them in a different order)
    classes = CLASSES
    names = common.list_images(inp)
    rows = []
    for i in range(0, len(names), BATCH):
        chunk = names[i:i + BATCH]
        x = np.stack([preprocess(os.path.join(inp, "img", n)) for n in chunk])
        logits = nn.run("gestures.onnx", {"input": x})[0]
        probs = nn.softmax(logits)
        pred = probs.argmax(1)
        conf = probs.max(1)
        rows += [[common.image_id(n), classes[int(p)] if c >= CONF_THRESHOLD else "no_gesture"]
                 for n, p, c in zip(chunk, pred, conf)]
    common.write_csv(out, ["id", "gesture"], rows)
    return 0
