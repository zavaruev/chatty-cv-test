"""pose: 17 COCO keypoints per person on a 640x480 robot-camera frame (YOLOv8n-pose).

Two passes (original + horizontally flipped image) are merged: matched
detections average their keypoints, which measurably improves AP
(dev AP 0.427 -> 0.446, AP50 0.715 -> 0.744 at the same CONF floor).
"""
import json
import os

import cv2
import numpy as np

from chattylib import common, nn

IN = 640
CONF = 0.05
IOU = 0.45
MAX_DET = 20
MATCH_IOU = 0.5
FINAL_IOU = 0.5
# COCO left/right keypoint pairs swapped by a horizontal flip
SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def letterbox(img, size=IN):
    h, w = img.shape[:2]
    s = min(size / w, size / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((size, size, 3), 114, np.uint8)
    x0, y0 = (size - nw) // 2, (size - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out, s, x0, y0


def nms(boxes, scores, iou_thr):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_o = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / np.maximum(area_i + area_o - inter, 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-9)


def detect(img):
    """Detections in image coordinates: [{score, box(x1,y1,x2,y2), kp(17,3)}]."""
    lb, s, x0, y0 = letterbox(img)
    x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    pred = nn.run("pose.onnx", {"images": np.ascontiguousarray(x)}, threads=2)[0][0]   # (56, 8400)
    keep = pred[4] > CONF
    if not keep.any():
        return []
    p = pred[:, keep].T                       # (n, 56)
    boxes = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2,
                      p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1).astype(float)
    kp = p[:, 5:].reshape(-1, 17, 3).astype(float)
    out = []
    for i in nms(boxes, p[:, 4], IOU)[:MAX_DET]:
        b = boxes[i].copy()
        b[[0, 2]] = (b[[0, 2]] - x0) / s
        b[[1, 3]] = (b[[1, 3]] - y0) / s
        k = kp[i].copy()
        k[:, 0] = (k[:, 0] - x0) / s
        k[:, 1] = (k[:, 1] - y0) / s
        out.append({"score": float(p[i, 4]), "box": b, "kp": k})
    return out


def merge(normal, flipped):
    """Average matched normal/flipped detections; keep unmatched from both passes."""
    used = set()
    out = []
    for n in sorted(normal, key=lambda d: -d["score"]):
        best, bj = -1.0, -1
        for j, f in enumerate(flipped):
            if j in used:
                continue
            v = box_iou(n["box"], f["box"])
            if v > best:
                best, bj = v, j
        if bj >= 0 and best >= MATCH_IOU:
            used.add(bj)
            f = flipped[bj]
            k = n["kp"].copy()
            k[:, :2] = (n["kp"][:, :2] + f["kp"][:, :2]) / 2
            k[:, 2] = np.maximum(n["kp"][:, 2], f["kp"][:, 2])
            out.append({"score": (n["score"] + f["score"]) / 2, "box": n["box"], "kp": k})
        else:
            out.append(n)
    out += [f for j, f in enumerate(flipped) if j not in used]
    out.sort(key=lambda d: -d["score"])
    kept = []
    for d in out:
        if all(box_iou(d["box"], k["box"]) <= FINAL_IOU for k in kept):
            kept.append(d)
    return kept[:MAX_DET]


def main(inp, out, variant="av"):
    common.read_meta(inp)
    meta = json.load(open(os.path.join(inp, "images.json"), encoding="utf-8"))
    images = meta["images"] if isinstance(meta, dict) else meta
    results = []
    for im in images:
        img = common.read_image(os.path.join(inp, "img", im["file_name"]))
        if img is None:
            continue
        h, w = img.shape[:2]
        normal = detect(img)
        flipped = detect(np.ascontiguousarray(img[:, ::-1]))
        for d in flipped:
            b = d["box"]
            b[0], b[2] = w - 1 - b[2], w - 1 - b[0]
            d["kp"][:, 0] = w - 1 - d["kp"][:, 0]
            d["kp"] = d["kp"][SWAP]
        for d in merge(normal, flipped):
            k = d["kp"].copy()
            k[:, 0] = np.clip(k[:, 0], 0, w - 1)
            k[:, 1] = np.clip(k[:, 1], 0, h - 1)
            results.append({"image_id": int(im["id"]), "category_id": 1,
                            "keypoints": [round(float(v), 2) for v in k.reshape(-1)],
                            "score": round(float(d["score"]), 4)})
    d = os.path.dirname(os.path.abspath(out))
    os.makedirs(d, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f)
    return 0
