"""Compare pretrained embeddings for the teach module on the dev split.

For each backbone: embed train shots (5 per object) and recognition images,
nearest prototype by cosine, unknown if best similarity < threshold.
Prints known accuracy / unknown accepted for a few thresholds.
"""
import csv
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm
import timm

ROOT = os.environ.get("CHATTY_DATA", "/w/data/chatty-cv-test-v1/chatty-cv-test")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_items(split):
    d = os.path.join(ROOT, "data", "teach", split, "input")
    train = {}
    for lab in sorted(os.listdir(os.path.join(d, "train"))):
        train[lab] = [os.path.join(d, "train", lab, f) for f in sorted(os.listdir(os.path.join(d, "train", lab)))]
    labels = list(csv.DictReader(open(os.path.join(ROOT, "data", "teach", split, "labels.csv"), encoding="utf-8")))
    img = [(r["id"], os.path.join(d, "img", r["id"] + ".jpg"), r["label"]) for r in labels]
    return train, img


class Enc(nn.Module):
    def __init__(self, name, size=224):
        super().__init__()
        self.name, self.size = name, size
        if name.startswith("timm:"):
            self.m = timm.create_model(name[5:], pretrained=True, num_classes=0)
        else:
            m = getattr(tvm, name)(weights="DEFAULT")
            self.m = nn.Sequential(*list(m.children())[:-1]) if not name.startswith("mobilenet") else nn.Sequential(
                m.features, nn.AdaptiveAvgPool2d(1))
            if name.startswith("resnet"):
                self.m = nn.Sequential(*(list(m.children())[:-1]))
            elif name.startswith("efficientnet"):
                self.m = nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1))

    def forward(self, x):
        z = self.m(x)
        if isinstance(z, tuple):
            z = z[0]
        if z.dim() > 2:
            z = torch.nn.functional.adaptive_avg_pool2d(z, 1).flatten(1)
        return z


@torch.no_grad()
def embed(model, paths):
    out = []
    for i in range(0, len(paths), 32):
        batch = []
        for p in paths[i:i + 32]:
            im = cv2.imread(p)
            im = cv2.resize(im, (model.size, model.size))
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            batch.append(((im - MEAN) / STD).transpose(2, 0, 1))
        x = torch.from_numpy(np.stack(batch)).to(model.device if hasattr(model, "device") else next(model.parameters()).device)
        z = model(x)
        out.append(z.cpu().numpy())
    z = np.concatenate(out)
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)


def run(name, size=224):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Enc(name, size).to(dev).eval()
    train, img = load_items("dev")
    protos, plabels = [], []
    for lab, paths in train.items():
        z = embed(model, paths).mean(0)
        protos.append(z / np.linalg.norm(z))
        plabels.append(lab)
    P = np.stack(protos)
    paths = [p for _, p, _ in img]
    truth = [l for _, _, l in img]
    Z = embed(model, paths)
    sim = Z @ P.T
    best = sim.max(1)
    pred = [plabels[i] for i in sim.argmax(1)]
    known = [(p, t) for p, t in zip(pred, truth) if t != "unknown"]
    unk = [(p, t) for p, t in zip(pred, truth) if t == "unknown"]
    print(f"== {name}")
    for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
        acc = np.mean([(p if b >= thr else "unknown") == t for p, t, b in zip(pred, truth, best)])
        ka = np.mean([(p == t) for p, t, b in zip(pred, truth, best) if t != "unknown" and b >= thr])
        ua = np.mean([(b >= thr) for p, t, b in zip(pred, truth, best) if t == "unknown"])
        print(f"  thr {thr}: overall acc {acc:.3f} known acc {ka:.3f} unknown accepted {ua:.3f}")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"]:
        try:
            run(n)
        except Exception as e:
            print(n, "ERR", e)
