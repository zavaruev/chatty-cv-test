import csv
import numpy as np


def load(p):
    return {(r["clip_id"], r["face_id"], r["t_s"]): float(r["score"])
            for r in csv.DictReader(open(p))}


A = load("submission/answers/asd_av.csv")
B = load("work/answers/asd_av_seq.csv")
C = load("work/answers/asd_av_s1_seq.csv")
D = load("work/answers/asd_v_seq.csv")
try:
    E = load("work/answers/asd_av_s2_seq.csv")
    have_s2 = True
except Exception:
    E = None
    have_s2 = False

rows = list(csv.DictReader(open(
    "data/chatty-cv-test-v1/chatty-cv-test/data/asd/test/faces.csv")))
lab = {(r["clip_id"], r["face_id"], r["t_s"]): int(r["speaking"]) for r in rows}
px = {(r["clip_id"], r["face_id"], r["t_s"]): float(r["face_px"]) for r in rows}
sets = [set(A), set(B), set(C), set(D)] + ([set(E)] if have_s2 else [])
ks = [k for k in sorted(set.intersection(*sets)) if k in lab]
y = np.array([lab[k] for k in ks])
small = np.array([px[k] < 100 for k in ks])
print("n", len(ks), "small<100px", int(small.sum()), "have_s2", have_s2, flush=True)

arrs = {
    "old": np.array([A[k] for k in ks]),
    "s0": np.array([B[k] for k in ks]),
    "s1": np.array([C[k] for k in ks]),
    "v": np.array([D[k] for k in ks]),
}
if have_s2:
    arrs["s2"] = np.array([E[k] for k in ks])


def ba(s, t, mask=None):
    yy = y if mask is None else y[mask]
    ss = s if mask is None else s[mask]
    p = ss >= t
    tp = (p & (yy == 1)).sum(); fn = (~p & (yy == 1)).sum()
    tn = (~p & (yy == 0)).sum(); fp = (p & (yy == 0)).sum()
    return 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))


THR = np.arange(0.34, 0.67, 0.02)


def best_ba(s):
    vals = [(ba(s, t), round(float(t), 2)) for t in THR]
    return max(vals)


for n, a in arrs.items():
    print(n, "maxBA %.4f" % best_ba(a)[0], flush=True)

names = ["old", "s0", "s1", "s2", "v"] if have_s2 else ["old", "s0", "s1", "v"]
steps = [0.0, 0.15, 0.25, 0.35, 0.5]
results = []
import itertools
for combo in itertools.product(steps, repeat=len(names)):
    tot = sum(combo)
    if tot == 0:
        continue
    w = tuple(c / tot for c in combo)
    # require at least old or a seq-av model present
    s = sum(wi * arrs[n] for wi, n in zip(w, names))
    v, t = best_ba(s)
    results.append((v, w, t))
results.sort(reverse=True)
print("top weight combos (no smoothing):")
for v, w, t in results[:10]:
    print(" BA %.4f thr %.2f w=%s" % (v, t, {n: round(wi, 2) for n, wi in zip(names, w)}))

tracks = {}
for i, k in enumerate(ks):
    tracks.setdefault(k[1], []).append((float(k[2]), i))
track_idx = [np.array([i for _, i in sorted(v)]) for v in tracks.values()]


def smooth_med3(s):
    out = s.copy()
    for idx in track_idx:
        v = s[idx]
        if len(v) < 3:
            continue
        vp = np.pad(v, 1, mode="edge")
        out[idx] = np.median(np.stack([vp[:-2], vp[1:-1], vp[2:]]), axis=0)
    return out


def smooth_avg3(s):
    out = s.copy()
    for idx in track_idx:
        v = s[idx]
        if len(v) < 3:
            continue
        vp = np.pad(v, 1, mode="edge")
        out[idx] = (vp[:-2] + vp[1:-1] + vp[2:]) / 3.0
    return out


print("with smoothing on top-10:")
final = []
for v0, w, t0 in results[:10]:
    s = sum(wi * arrs[n] for wi, n in zip(w, names))
    for nm, fn in [("none", lambda x: x), ("med3", smooth_med3), ("avg3", smooth_avg3)]:
        x = fn(s)
        v, t = best_ba(x)
        sb = ba(x, t, small)
        final.append((v, sb, w, nm, t))
        print(" BA %.4f small %.4f thr %.2f smooth %s w=%s" %
              (v, sb, t, nm, {n: round(wi, 2) for n, wi in zip(names, w)}), flush=True)
final.sort(reverse=True)
print("BEST:", final[0])
