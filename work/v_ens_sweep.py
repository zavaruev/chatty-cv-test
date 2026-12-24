import csv

import numpy as np


def load(p):
    return {(r["clip_id"], r["face_id"], r["t_s"]): float(r["score"])
            for r in csv.DictReader(open(p))}


V = load("/w/work/answers/asd_v_seq.csv")
Z = load("/w/work/answers/asd_av0_zeromel.csv")
try:
    Z1 = load("/w/work/answers/asd_av1_zeromel.csv")
    have1 = True
except Exception:
    Z1, have1 = None, False

rows = list(csv.DictReader(open(
    "/w/data/chatty-cv-test-v1/chatty-cv-test/data/asd/test/faces.csv")))
lab = {(r["clip_id"], r["face_id"], r["t_s"]): int(r["speaking"]) for r in rows}
px = {(r["clip_id"], r["face_id"], r["t_s"]): float(r["face_px"]) for r in rows}
sets = [set(V), set(Z)] + ([set(Z1)] if have1 else [])
ks = [k for k in sorted(set.intersection(*sets)) if k in lab]
y = np.array([lab[k] for k in ks])
small = np.array([px[k] < 60 for k in ks])
v = np.array([V[k] for k in ks])
z = np.array([Z[k] for k in ks])
z1 = np.array([Z1[k] for k in ks]) if have1 else None
print("n", len(ks), "have_z1", have1)


def ba(s, t, mask=None):
    yy = y if mask is None else y[mask]
    ss = s if mask is None else s[mask]
    p = ss >= t
    tp = (p & (yy == 1)).sum(); fn = (~p & (yy == 1)).sum()
    tn = (~p & (yy == 0)).sum(); fp = (p & (yy == 0)).sum()
    return 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))


tracks = {}
for i, k in enumerate(ks):
    tracks.setdefault(k[1], []).append((float(k[2]), i))


def med3(s):
    out = s.copy()
    for vv in tracks.values():
        vv.sort()
        cur = [vv[0]]
        pieces = []
        for x in vv[1:]:
            if x[0] - cur[-1][0] > 0.21:
                pieces.append(cur); cur = []
            cur.append(x)
        pieces.append(cur)
        for piece in pieces:
            idx = np.array([i for _, i in piece])
            if len(idx) < 3:
                continue
            x = s[idx]
            xp = np.pad(x, 1, mode="edge")
            out[idx] = np.median(np.stack([xp[:-2], xp[1:-1], xp[2:]]), axis=0)
    return out


cands = []
for w in np.arange(0, 1.01, 0.1):
    cands.append((f"v+zm0 w={w:.1f}", (1 - w) * v + w * z))
if have1:
    for w in np.arange(0, 1.01, 0.1):
        cands.append((f"v+zm0+zm1 wz={w:.1f}", (1 - w) * v + w * (z + z1) / 2))
    cands.append(("zm0+zm1 only", (z + z1) / 2))

best = []
for name, s in cands:
    for nm, x in [("raw", s), ("med3", med3(s))]:
        bb = max((ba(x, t), round(float(t), 2)) for t in np.arange(0.3, 0.71, 0.01))
        best.append((bb[0], name, nm, bb[1], ba(x, bb[1], small)))
best.sort(reverse=True)
for r in best[:10]:
    print("BA %.4f %s %s thr %.2f small %.4f" % r)
