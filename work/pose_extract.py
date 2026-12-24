"""Run deployed pose.onnx with a low CONF floor; save raw detections for offline sweeps.

  python work/pose_extract.py dev
  python work/pose_extract.py test
"""
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, "/w/solution")
sys.path.insert(0, "/w/solution/tasks")
import pose as pose_task  # noqa: E402  (letterbox, nms)

DATA = "/data_local/chatty-cv-test"
CONF = 0.03


def main():
    split = sys.argv[1]
    d = os.path.join(DATA, "data", "pose", split)
    meta = json.load(open(os.path.join(d, "input", "images.json"), encoding="utf-8"))
    images = meta["images"] if isinstance(meta, dict) else meta
    sess = ort.InferenceSession("/w/solution/chattylib/models/pose.onnx",
                                providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    results = []
    for n, im in enumerate(images):
        img = cv2.imread(os.path.join(d, "input", "img", im["file_name"]))
        if img is None:
            continue
        lb, s, x0, y0 = pose_task.letterbox(img)
        x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        pred = sess.run(None, {iname: np.ascontiguousarray(x)})[0][0]
        conf = pred[4]
        keep = conf > CONF
        if not keep.any():
            continue
        p = pred[:, keep].T
        boxes = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2,
                          p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
        kp = p[:, 5:].reshape(-1, 17, 3)
        for i in pose_task.nms(boxes, p[:, 4], 0.45)[:20]:
            k = kp[i].copy()
            k[:, 0] = np.clip((k[:, 0] - x0) / s, 0, img.shape[1] - 1)
            k[:, 1] = np.clip((k[:, 1] - y0) / s, 0, img.shape[0] - 1)
            results.append({"image_id": int(im["id"]), "category_id": 1,
                            "keypoints": [round(float(v), 2) for v in k.reshape(-1)],
                            "score": round(float(p[i, 4]), 4)})
        if n % 50 == 0:
            print(split, n, "/", len(images), flush=True)
    out = f"/w/work/pose_raw_{split}.json"
    json.dump(results, open(out, "w"))
    print("wrote", out, len(results))


if __name__ == "__main__":
    main()
