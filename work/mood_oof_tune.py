"""Tune mood BIAS+MARGIN on actor-held-out OOF logits (dev only)."""
import numpy as np

MCL = ["calm", "happy", "sad", "angry"]


def points(v, op, thr, target):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return 0.0
    if (v < thr) if op == ">=" else (v > thr):
        return 0.0
    span = (target - thr) if op == ">=" else (thr - target)
    done = (v - thr) if op == ">=" else (thr - v)
    return min(12.0, 6.0 + 4.0 * done / span)


z = np.concatenate([np.load(f"/w/work/mood_oof_fold{f}.npz", allow_pickle=True)["logits"] for f in range(3)])
y = np.concatenate([np.load(f"/w/work/mood_oof_fold{f}.npz", allow_pickle=True)["y"] for f in range(3)])
race = np.concatenate([np.load(f"/w/work/mood_oof_fold{f}.npz", allow_pickle=True)["race"] for f in range(3)])
ageg = np.concatenate([np.load(f"/w/work/mood_oof_fold{f}.npz", allow_pickle=True)["age_group"] for f in range(3)])
yi = np.array([MCL.index(v) for v in y])
print("OOF n", len(yi), "class counts", np.bincount(yi))


def ba_idx(p, idx):
    vals = []
    for c in range(4):
        m = idx & (yi == c)
        if m.sum():
            vals.append(float((p[m] == c).mean()))
    return float(np.mean(vals)) if vals else float("nan")


def gap(p, groups):
    overall = ba_idx(p, np.ones(len(yi), bool))
    per = []
    for g in sorted(set(groups)):
        idx = np.array([x == g for x in groups])
        if idx.sum() < 30 or str(g).strip().lower() in ("", "unknown"):
            continue
        per.append(ba_idx(p, idx))
    return max(0.0, overall - min(per)) if len(per) >= 2 else float("nan")


def pred(bias, margin):
    x = z + bias
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    probs = e / e.sum(1, keepdims=True)
    p = probs.argmax(1).copy()
    m = np.isin(p, [2, 3]) & (np.maximum(probs[:, 2], probs[:, 3]) - probs[:, 0] < margin)
    p[m] = 0
    return p


def ev(bias, margin):
    p = pred(bias, margin)
    f1s = []
    for c in range(4):
        tp = ((p == c) & (yi == c)).sum(); fp = ((p == c) & (yi != c)).sum(); fn = ((p != c) & (yi == c)).sum()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    mf1 = float(np.mean(f1s))
    cerr = float(np.isin(p[yi == 0], [2, 3]).mean())
    gr = gap(p, race); ga = gap(p, ageg)
    dep = mf1 >= 0.65
    pts = [points(mf1, ">=", .65, .80),
           points(cerr, "<=", .10, .03) if dep else 0,
           points(gr, "<=", .08, .03) if dep else 0,
           points(ga, "<=", .08, .03) if dep else 0]
    return float(np.mean(pts)), mf1, cerr, gr, ga


for tag, bias, margin in [("zero/M.2", np.zeros(4), 0.2),
                          ("current bc2.6/M.1", np.array([2.6, 0, 0, 0.]), 0.1)]:
    print(tag, ["%.4f" % v for v in ev(bias, margin)])

res = []
for bc in np.arange(0.0, 2.61, 0.2):
    for bg in (0.0, -0.25, -0.5, -0.75, -1.0):
        for bh in (-0.5, -0.25, 0.0, 0.25):
            for margin in (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8):
                bias = np.array([bc, bh, bg, bg])
                tp, mf1, cerr, gr, ga = ev(bias, margin)
                res.append((tp, round(float(bc), 1), round(float(bh), 2),
                            round(float(bg), 2), margin, mf1, cerr, gr, ga))
res.sort(key=lambda r: (r[5], -r[6], -r[7]), reverse=True)
print("OOF top by F1:")
for r in res[:12]:
    print(" pts %.3f bc %.1f bh %.2f bg %.2f M %.1f F1 %.4f calm %.4f raceGap %.4f ageGap %.4f" % r)
print("OOF best calm+race among F1>=0.625:")
cand2 = [r for r in res if r[5] >= 0.625]
cand2.sort(key=lambda r: (r[6] + r[7]))
for r in cand2[:10]:
    print(" pts %.3f bc %.1f bh %.2f bg %.2f M %.1f F1 %.4f calm %.4f raceGap %.4f ageGap %.4f" % r)
print("OOF best calm among F1>=0.60:")
cand = [r for r in res if r[5] >= 0.60]
cand.sort(key=lambda r: (r[6] + r[7]))
for r in cand[:12]:
    print(" pts %.3f bc %.1f bh %.2f bg %.2f M %.1f F1 %.4f calm %.4f raceGap %.4f ageGap %.4f" % r)
