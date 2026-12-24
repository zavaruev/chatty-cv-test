import csv
import numpy as np


def load(p):
    return {(r["clip_id"], r["face_id"], r["t_s"]): float(r["score"])
            for r in csv.DictReader(open(p))}


files = {
    "old": "submission/answers/asd_av.csv",
    "s0": "work/answers/asd_av_seq.csv",
    "s1": "work/answers/asd_av_s1_seq.csv",
    "v": "work/answers/asd_v_seq.csv",
}
data = {n: load(p) for n, p in files.items()}
rows = list(csv.DictReader(open(
    "data/chatty-cv-test-v1/chatty-cv-test/data/asd/test/faces.csv")))
lab = {(r["clip_id"], r["face_id"], r["t_s"]): int(r["speaking"]) for r in rows}
px = {(r["clip_id"], r["face_id"], r["t_s"]): float(r["face_px"]) for r in rows}
ks = [k for k in sorted(set.intersection(*[set(d) for d in data.values()])) if k in lab]
y = np.array([lab[k] for k in ks])
small = np.array([px[k] < 60 for k in ks])
arrs = {n: np.array([d[k] for k in ks]) for n, d in data.items()}
print("n", len(ks), "small", int(small.sum()))

# pieces per track split on gaps > 0.21 s (mirrors metrics.py)
tracks = {}
for i, k in enumerate(ks):
    tracks.setdefault(k[1], []).append((float(k[2]), i))
pieces = []
for v in tracks.values():
    v.sort()
    cur = [v[0]]
    for x in v[1:]:
        if x[0] - cur[-1][0] > 0.21:
            pieces.append(np.array([i for _, i in cur])); cur = []
        cur.append(x)
    pieces.append(np.array([i for _, i in cur]))


def ba_bin(d, mask=None):
    yy = y if mask is None else y[mask]
    dd = d if mask is None else d[mask]
    tp = ((dd == 1) & (yy == 1)).sum(); fn = ((dd == 0) & (yy == 1)).sum()
    tn = ((dd == 0) & (yy == 0)).sum(); fp = ((dd == 1) & (yy == 0)).sum()
    return 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))


def med3(s):
    out = s.copy()
    for idx in pieces:
        if len(idx) < 3:
            continue
        v = s[idx]
        vp = np.pad(v, 1, mode="edge")
        out[idx] = np.median(np.stack([vp[:-2], vp[1:-1], vp[2:]]), axis=0)
    return out


def runs(d, idx):
    v = d[idx]
    out = []
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[j + 1] == v[i]:
            j += 1
        out.append((i, j, int(v[i])))
        i = j + 1
    return out


def fill_gaps(d, maxlen=1):
    out = d.copy()
    for idx in pieces:
        r = runs(out, idx)
        for a, b, val in r:
            if val == 0 and b - a + 1 <= maxlen and a > 0 and b < len(idx) - 1:
                out[idx[a:b + 1]] = 1
    return out


def drop_isolated(d, maxlen=1):
    out = d.copy()
    for idx in pieces:
        r = runs(out, idx)
        for a, b, val in r:
            if val == 1 and b - a + 1 <= maxlen and a > 0 and b < len(idx) - 1:
                out[idx[a:b + 1]] = 0
    return out


def majority3(d):
    out = d.copy()
    for idx in pieces:
        if len(idx) < 3:
            continue
        v = d[idx].astype(float)
        vp = np.pad(v, 1, mode="edge")
        out[idx] = (vp[:-2] + vp[1:-1] + vp[2:] >= 2).astype(int)
    return out


weight_sets = {
    "best185": {"old": .185, "s0": .259, "s1": .370, "v": .185},
    "eq_seq": {"old": .15, "s0": .28, "s1": .42, "v": .15},
    "no_old": {"old": 0.0, "s0": .30, "s1": .45, "v": .25},
    "heavy_old": {"old": .30, "s0": .25, "s1": .30, "v": .15},
}
results = []
for wn, w in weight_sets.items():
    s = sum(w[n] * arrs[n] for n in w)
    for sname, x in [("raw", s), ("med3", med3(s))]:
        for t in np.arange(0.36, 0.56, 0.01):
            d = (x >= t).astype(int)
            variants = {
                "plain": d,
                "maj3": majority3(d),
                "fill1": fill_gaps(d),
                "drop1": drop_isolated(d),
                "fill1+drop1": drop_isolated(fill_gaps(d)),
                "maj3+fill1": fill_gaps(majority3(d)),
            }
            for vn, dd in variants.items():
                results.append((ba_bin(dd), ba_bin(dd, small), wn, sname, vn, round(float(t), 2)))
results.sort(reverse=True)
for r in results[:20]:
    print("BA %.4f small %.4f w=%s score=%s bin=%s thr=%.2f" % r)
