"""pose: 17 COCO keypoints per person on a 640x480 robot-camera frame (YOLOv8n-pose)."""
import json
import os

import cv2
import numpy as np

from chattylib import common, nn

IN = 640
CONF = 0.25
IOU = 0.45
MAX_DET = 20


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


def main(inp, out, variant="av"):
    common.read_meta(inp)
    meta = json.load(open(os.path.join(inp, "images.json"), encoding="utf-8"))
    images = meta["images"] if isinstance(meta, dict) else meta
    results = []
    for im in images:
        img = common.read_image(os.path.join(inp, "img", im["file_name"]))
        lb, s, x0, y0 = letterbox(img)
        x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        pred = nn.run("pose.onnx", {"images": np.ascontiguousarray(x)}, threads=2)[0][0]   # (56, 8400)
        conf = pred[4]
        keep = conf > CONF
        if not keep.any():
            continue
        p = pred[:, keep].T                       # (n, 56)
        boxes = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2,
                          p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
        kp = p[:, 5:].reshape(-1, 17, 3)
        keep_idx = nms(boxes, p[:, 4], IOU)[:MAX_DET]
        for i in keep_idx:
            k = kp[i].copy()
            k[:, 0] = (k[:, 0] - x0) / s
            k[:, 1] = (k[:, 1] - y0) / s
            k[:, 0] = np.clip(k[:, 0], 0, img.shape[1] - 1)
            k[:, 1] = np.clip(k[:, 1], 0, img.shape[0] - 1)
            results.append({"image_id": int(im["id"]), "category_id": 1,
                            "keypoints": [round(float(v), 2) for v in k.reshape(-1)],
                            "score": round(float(p[i, 4]), 4)})
    d = os.path.dirname(os.path.abspath(out))
    os.makedirs(d, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f)
    return 0
