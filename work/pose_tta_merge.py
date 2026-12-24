"""Merge normal+flip pose detections; evaluate variants on a split viaofficial metrics."""
import json
import subprocess
import sys
from collections import defaultdict

import numpy as np


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-9)


def merge(norm, flip, conf, match_iou, score_mode="mean", nms_iou=0.5):
    by = defaultdict(list)
    for d in flip:
        if d["score"] >= conf:
            by[d["image_id"]].append(d)
    used = {k: set() for k in by}
    out = []
    for n in sorted([d for d in norm if d["score"] >= conf], key=lambda d: -d["score"]):
        best, bj = -1.0, -1
        for j, f in enumerate(by.get(n["image_id"], [])):
            if j in used[n["image_id"]]:
                continue
            v = iou(n["box"], f["box"])
            if v > best:
                best, bj = v, j
        if bj >= 0 and best >= match_iou:
            used[n["image_id"]].add(bj)
            f = by[n["image_id"]][bj]
            kn = np.array(n["keypoints"]).reshape(-1, 3)
            kf = np.array(f["keypoints"]).reshape(-1, 3)
            k = kn.copy()
            k[:, :2] = (kn[:, :2] + kf[:, :2]) / 2
            k[:, 2] = np.maximum(kn[:, 2], kf[:, 2])
            sc = max(n["score"], f["score"]) if score_mode == "max" else (n["score"] + f["score"]) / 2
            out.append({"image_id": n["image_id"], "category_id": 1,
                        "keypoints": [round(float(v), 2) for v in k.reshape(-1)],
                        "score": round(float(sc), 4), "box": n["box"]})
        else:
            out.append({kk: n[kk] for kk in ("image_id", "category_id", "keypoints", "score", "box")})
    for img, lst in by.items():
        for j, f in enumerate(lst):
            if j not in used.get(img, set()):
                out.append({kk: f[kk] for kk in ("image_id", "category_id", "keypoints", "score", "box")})
    g = defaultdict(list)
    for d in out:
        g[d["image_id"]].append(d)
    res = []
    for lst in g.values():
        lst.sort(key=lambda d: -d["score"])
        kept = []
        for d in lst:
            if all(iou(d["box"], k["box"]) <= nms_iou for k in kept):
                kept.append(d)
        res += kept[:20]
    for d in res:
        d.pop("box", None)
    return res


def evaluate(split, dets, tag):
    gt = f"/data_local/chatty-cv-test/data/pose/{split}/keypoints.json"
    p = f"/w/work/pose_{split}_{tag}.json"
    json.dump(dets, open(p, "w"))
    r = subprocess.run([sys.executable, "/w/data/chatty-cv-test-v1/chatty-cv-test/tools/metrics.py",
                        "pose", gt, p], capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if "pose AP" in l or "task points" in l]
    print(split, tag, "n=", len(dets), " | ".join(lines), flush=True)
    return p


if __name__ == "__main__":
    split = sys.argv[1]
    data = json.load(open(f"/w/work/pose_tta_{split}.json"))
    variants = [
        ("tta_c03_m05", dict(conf=0.03, match_iou=0.5)),
        ("tta_c05_m04", dict(conf=0.05, match_iou=0.4)),
        ("tta_c03_m04", dict(conf=0.03, match_iou=0.4)),
        ("tta_c05_m05_max", dict(conf=0.05, match_iou=0.5, score_mode="max")),
    ]
    only = sys.argv[2] if len(sys.argv) > 2 else None
    for tag, kw in variants:
        if only and only != tag:
            continue
        evaluate(split, merge(data["normal"], data["flip"], **kw), tag)
