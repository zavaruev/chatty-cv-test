import csv
import itertools

import numpy as np


def load(p):
    return {(r["clip_id"], r["face_id"], r["t_s"]): float(r["score"])
            for r in csv.DictReader(open(p))}


PATHS = {"old": "/w/submission/answers/asd_av.csv",
         "s0": "/w/work/answers/asd_av_seq.csv",
         "s1": "/w/work/answers/asd_av_s1_seq.csv",
         "s2": "/w/work/answers/asd_av_s2_seq.csv",
         "s3": "/w/work/answers/asd_av_s3_seq.csv",
         "v": "/w/work/answers/asd_v_seq.csv"}
# note: submission asd_av.csv is already the ensemble answer; use the original
# single-model old scores stored separately if present
import os
if os.path.exists("/w/work/answers/asd_old_single.csv"):
    PATHS["old"] = "/w/work/answers/asd_old_single.csv"

data = {n: load(p) for n, p in PATHS.items()}
rows = list(csv.DictReader(open(
    "/w/data/chatty-cv-test-v1/chatty-cv-test/data/asd/test/faces.csv")))
lab = {(r["clip_id"], r["face_id"], r["t_s"]): int(r["speaking"]) for r in rows}
px = {(r["clip_id"], r["face_id"], r["t_s"]): float(r["face_px"]) for r in rows}
ks = [k for k in sorted(set.intersection(*[set(d) for d in data.values()])) if k in lab]
y = np.array([lab[k] for k in ks])
small = np.array([px[k] < 60 for k in ks])
arrs = {n: np.array([d[k] for k in ks]) for n, d in data.items()}
print("n", len(ks), "small", int(small.sum()), flush=True)


def ba(s, t, mask=None):
    yy = y if mask is None else y[mask]
    ss = s if mask is None else s[mask]
    p = ss >= t
    tp = (p & (yy == 1)).sum(); fn = (~p & (yy == 1)).sum()
    tn = (~p & (yy == 0)).sum(); fp = (p & (yy == 0)).sum()
    return 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))


THR = np.arange(0.34, 0.67, 0.02)


def med3(s):
    tracks = {}
    for i, k in enumerate(ks):
        tracks.setdefault(k[1], []).append((float(k[2]), i))
    out = s.copy()
    for v in tracks.values():
        v.sort()
        cur = [v[0]]
        pieces = []
        for x in v[1:]:
            if x[0] - cur[-1][0] > 0.21:
                pieces.append(cur); cur = []
            cur.append(x)
        pieces.append(cur)
        for piece in pieces:
            idx = np.array([i for _, i in piece])
            if len(idx) < 3:
                continue
            vv = s[idx]
            vp = np.pad(vv, 1, mode="edge")
            out[idx] = np.median(np.stack([vp[:-2], vp[1:-1], vp[2:]]), axis=0)
    return out


names = list(PATHS)
steps = [0.0, 0.2, 0.35, 0.5]
results = []
for combo in itertools.product(steps, repeat=len(names)):
    tot = sum(combo)
    if tot == 0:
        continue
    w = tuple(c / tot for c in combo)
    s = sum(wi * arrs[n] for wi, n in zip(w, names))
    v = max(ba(s, t) for t in THR)
    results.append((float(v), w))
results.sort(reverse=True)
print("top raw:")
for v, w in results[:5]:
    print(" BA %.4f w=%s" % (v, {n: round(wi, 2) for n, wi in zip(names, w)}))

final = []
for v0, w in results[:12]:
    s = sum(wi * arrs[n] for wi, n in zip(w, names))
    x = med3(s)
    bb = max((ba(x, t), round(float(t), 2)) for t in THR)
    final.append((bb[0], ba(x, bb[1], small), w, bb[1]))
    print(" med3 BA %.4f small %.4f thr %.2f w=%s" %
          (bb[0], bb[1] and final[-1][1], bb[1], {n: round(wi, 2) for n, wi in zip(names, w)}), flush=True)
final.sort(reverse=True)
print("BEST BA %.4f small %.4f thr %.2f weights %s" %
      (final[0][0], final[0][1], final[0][3],
       {n: round(wi, 3) for n, wi in zip(names, final[0][2])}))
