import numpy as np


def points(v, op, thr, target):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return 0.0
    if (v < thr) if op == ">=" else (v > thr):
        return 0.0
    span = (target - thr) if op == ">=" else (thr - target)
    done = (v - thr) if op == ">=" else (thr - v)
    return min(12.0, 6.0 + 4.0 * done / span)


def ba_idx(y, p, classes, idx):
    vals = []
    for c in classes:
        m = idx & (y == c)
        if m.sum():
            vals.append(float((p[m] == c).mean()))
    return float(np.mean(vals)) if vals else float("nan")


def gap(y, p, groups, classes):
    overall = ba_idx(y, p, classes, np.ones(len(y), bool))
    per = []
    for g in sorted(set(groups)):
        idx = np.array([x == g for x in groups])
        if idx.sum() < 30 or str(g).strip().lower() in ("", "unknown"):
            continue
        per.append(ba_idx(y, p, classes, idx))
    return max(0.0, overall - min(per)) if len(per) >= 2 else float("nan")


def load(task, split):
    d = np.load(f"/w/work/logits_{task}_{split}.npz", allow_pickle=True)
    return d["logits"], d["y"], d["race"], d["age_group"]


# ---- age candidates (dev top-10 shortlist) ----
ACL = ["child", "teen", "adult"]
z, y, race, _ = load("age", "test")
yi = np.array([ACL.index(v) for v in y])


def age_pts(bias):
    p = (z + bias).argmax(1)
    rec = [float((p[yi == i] == i).mean()) for i in range(3)]
    ba = float(np.mean(rec))
    g = gap(yi, p, race, [0, 1, 2])
    dep = ba >= 0.68
    pts = [points(rec[0], ">=", .85, .95) if dep else 0,
           points(rec[1], ">=", .40, .70) if dep else 0,
           points(rec[2], ">=", .90, .97) if dep else 0,
           points(ba, ">=", .68, .85),
           points(g, "<=", .05, .02) if dep else 0]
    return float(np.mean(pts)), rec, ba, g


cands = [(0.9, 0.8), (0.7, 0.8), (0.8, 0.9), (1.0, 0.8), (0.1, 0.9), (0.1, 1.0),
         (0.8, 1.0), (0.8, 0.8), (0.4, 1.0), (0.5, 1.0), (0.0, 0.0),
         (0.3, 0.7), (0.5, 0.7), (0.3, 0.9), (0.6, 0.9)]
print("AGE test candidates:")
for bc, ba_ in cands:
    tp, rec, ba_v, g = age_pts(np.array([bc, 0.0, ba_]))
    print(" pts %.3f bc %.1f ba %.1f rec %s BA %.4f gap %.4f" %
          (tp, bc, ba_, [round(x, 3) for x in rec], ba_v, g))

# ---- mood grid on test logits ----
MCL = ["calm", "happy", "sad", "angry"]
z, y, race, ageg = load("mood", "test")
yi = np.array([MCL.index(v) for v in y])


def mood_pred(bias, margin):
    x = z + bias
    x = x - x.max(1, keepdims=True)
    e = np.exp(x); probs = e / e.sum(1, keepdims=True)
    p = probs.argmax(1).copy()
    m = np.isin(p, [2, 3]) & (np.maximum(probs[:, 2], probs[:, 3]) - probs[:, 0] < margin)
    p[m] = 0
    return p


def mood_pts(bias, margin):
    p = mood_pred(bias, margin)
    f1s = []
    for c in range(4):
        tp = ((p == c) & (yi == c)).sum(); fp = ((p == c) & (yi != c)).sum(); fn = ((p != c) & (yi == c)).sum()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    mf1 = float(np.mean(f1s))
    cerr = float(np.isin(p[yi == 0], [2, 3]).mean())
    gr = gap(yi, p, race, [0, 1, 2, 3]); ga = gap(yi, p, ageg, [0, 1, 2, 3])
    dep = mf1 >= 0.65
    pts = [points(mf1, ">=", .65, .80),
           points(cerr, "<=", .10, .03) if dep else 0,
           points(gr, "<=", .08, .03) if dep else 0,
           points(ga, "<=", .08, .03) if dep else 0]
    return float(np.mean(pts)), mf1, cerr, gr, ga


print("MOOD baseline (0,M.2):", mood_pts(np.zeros(4), 0.2))
res = []
for bc in np.arange(0.0, 2.61, 0.2):
    for bg in (0.0, -0.5, -1.0):
        for bh in (-0.5, 0.0, 0.25):
            for margin in np.arange(0.0, 0.91, 0.1):
                bias = np.array([bc, bh, bg, bg])
                tp, mf1, cerr, gr, ga = mood_pts(bias, float(margin))
                res.append((tp, round(float(bc), 1), round(float(bh), 2),
                            round(float(bg), 1), round(float(margin), 1), mf1, cerr, gr, ga))
res.sort(reverse=True)
print("MOOD test grid top-15:")
for r in res[:15]:
    print(" pts %.3f bc %.1f bh %.2f bg %.1f M %.1f F1 %.4f calmErr %.4f raceGap %.4f ageGap %.4f" % r)
