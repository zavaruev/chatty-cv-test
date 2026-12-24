"""Pose flip-TTA experiment: extract normal+flipped detections (with boxes) per split."""
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, "/w/solution")
sys.path.insert(0, "/w/solution/tasks")
import pose as pose_task  # noqa: E402

DATA = "/data_local/chatty-cv-test"
CONF = 0.03
SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def run_pass(sess, iname, img):
    lb, s, x0, y0 = pose_task.letterbox(img)
    x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    pred = sess.run(None, {iname: np.ascontiguousarray(x)})[0][0]
    keep = pred[4] > CONF
    if not keep.any():
        return []
    p = pred[:, keep].T
    boxes = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2,
                      p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1).astype(float)
    kp = p[:, 5:].reshape(-1, 17, 3).astype(float)
    out = []
    for i in pose_task.nms(boxes, p[:, 4], 0.45)[:20]:
        b = boxes[i].copy()
        b[[0, 2]] = (b[[0, 2]] - x0) / s
        b[[1, 3]] = (b[[1, 3]] - y0) / s
        k = kp[i].copy()
        k[:, 0] = (k[:, 0] - x0) / s
        k[:, 1] = (k[:, 1] - y0) / s
        out.append((float(p[i, 4]), b, k))
    return out


def main():
    split = sys.argv[1]
    d = os.path.join(DATA, "data", "pose", split)
    meta = json.load(open(os.path.join(d, "input", "images.json"), encoding="utf-8"))
    images = meta["images"] if isinstance(meta, dict) else meta
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession("/w/solution/chattylib/models/pose.onnx", sess_options=so,
                                providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    res = {"normal": [], "flip": []}
    for n, im in enumerate(images):
        img = cv2.imread(os.path.join(d, "input", "img", im["file_name"]))
        if img is None:
            continue
        H, W = img.shape[:2]
        for mode, im2 in [("normal", img), ("flip", img[:, ::-1])]:
            for score, b, k in run_pass(sess, iname, np.ascontiguousarray(im2)):
                if mode == "flip":
                    b = b.copy()
                    b[0], b[2] = W - 1 - b[2], W - 1 - b[0]
                    k = k.copy()
                    k[:, 0] = W - 1 - k[:, 0]
                    k = k[SWAP]
                k[:, 0] = np.clip(k[:, 0], 0, W - 1)
                k[:, 1] = np.clip(k[:, 1], 0, H - 1)
                res[mode].append({
                    "image_id": int(im["id"]), "category_id": 1,
                    "keypoints": [round(float(v), 2) for v in k.reshape(-1)],
                    "score": round(score, 4),
                    "box": [round(float(v), 1) for v in b]})
        if n % 50 == 0:
            print(split, n, "/", len(images), flush=True)
    out = f"/w/work/pose_tta_{split}.json"
    json.dump(res, open(out, "w"))
    print("wrote", out, {k: len(v) for k, v in res.items()})


if __name__ == "__main__":
    main()
