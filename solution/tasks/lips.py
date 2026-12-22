"""lips: read a 6-word GRID command from a silent 3 s video (mouth crops -> slot classifiers)."""
import json
import os

import cv2
import numpy as np

from chattylib import common, nn

X1, Y1, X2, Y2 = 220, 280, 420, 420
SIZE = 64
T = 72
NSLOT = 6


def load_vocab():
    with open(os.path.join(nn.MODELS, "lips_vocab.json"), encoding="utf-8") as f:
        return json.load(f)


def main(inp, out, variant="av"):
    common.read_meta(inp)
    vocab = load_vocab()
    names = sorted(f for f in os.listdir(os.path.join(inp, "clips")) if f.endswith(".mp4"))
    rows = []
    for name in names:
        cap = cv2.VideoCapture(os.path.join(inp, "clips", name))
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(fr[Y1:Y2, X1:X2], cv2.COLOR_BGR2GRAY)
            frames.append(cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
        cap.release()
        if not frames:
            rows.append([name[:-4], " ".join(v[0] for v in vocab)])
            continue
        idx = np.linspace(0, len(frames) - 1, T).astype(int)
        x = np.stack([frames[i] for i in idx]).astype(np.float32)[None, :, None] / 255.0
        outs = nn.run("lips.onnx", {"frames": x}, threads=2)
        words = [vocab[k][int(o[0].argmax())] for k, o in enumerate(outs)]
        rows.append([name[:-4], " ".join(words)])
    common.write_csv(out, ["id", "text"], rows)
    return 0
