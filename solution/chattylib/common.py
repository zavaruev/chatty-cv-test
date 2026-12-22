"""Shared helpers for the Chatty solution tasks."""
import csv
import json
import os

import cv2
import numpy as np


def read_meta(inp):
    with open(os.path.join(inp, "meta.json"), encoding="utf-8") as f:
        return json.load(f)


def list_images(inp, sub="img"):
    d = os.path.join(inp, sub)
    return sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))


def image_id(name):
    return name.rsplit(".", 1)[0]


def read_image(path, flags=cv2.IMREAD_COLOR):
    img = cv2.imread(path, flags)
    if img is None:
        raise RuntimeError(f"cannot read image {path}")
    return img


def write_csv(path, header, rows):
    """rows: iterable of sequences. Creates parent dirs; atomic-ish write."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)
