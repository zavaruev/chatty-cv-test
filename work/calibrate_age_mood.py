"""Dev-side calibration of age BIAS and mood BIAS+MARGIN (exact points formula).

Selection is on dev only; the chosen config is applied to test logits and
written as answer CSVs for one official measurement.
"""
import csv
import os

import numpy as np

DATA = "/data_local/chatty-cv-test"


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
    if len(per) < 2:
        return float("nan")
    return max(0.0, overall - min(per))


def load(task, split):
    d = np.load(f"/w/work/logits_{task}_{split}.npz", allow_pickle=True)
    return d["logits"], d["y"], d["ids"], d["race"], d["age_group"]


# ---------------- age ----------------
ACL = ["child", "teen", "adult"]
z, y, ids, race, _ = load("age", "dev")
base = z.argmax(1)
yi = np.array([ACL.index(v) for v in y])


def age_eval(bias, z_=None, y_=None, race_=None):
    zz = (z if z_ is None else z_) + bias
    y_ = yi if y_ is None else np.array([ACL.index(v) for v in y_])
    race_ = race if race_ is None else race_
    p = zz.argmax(1)
    rec = [float((p[y_ == i] == i).mean()) if (y_ == i).any() else 0.0 for i in range(3)]
    ba = float(np.mean(rec))
    g = gap(y_, p, race_, [0, 1, 2])
    dep = ba >= 0.68
    pts = [points(rec[0], ">=", .85, .95) if dep else 0,
           points(rec[1], ">=", .40, .70) if dep else 0,
           points(rec[2], ">=", .90, .97) if dep else 0,
           points(ba, ">=", .68, .85),
           points(g, "<=", .05, .02) if dep and not np.isnan(g) else 0]
    return float(np.mean(pts)), rec, ba, g


print("AGE dev baseline:", age_eval(np.zeros(3)))
best = []
for bc in np.arange(-1.0, 1.01, 0.1):
    for ba_ in np.arange(-1.0, 1.01, 0.1):
        bias = np.array([bc, 0.0, ba_])
        tp, rec, ba_v, g = age_eval(bias)
        best.append((tp, round(float(bc), 2), round(float(ba_), 2), rec, ba_v, g))
best.sort(reverse=True)
for r in best[:10]:
    print(" age dev pts %.3f b_child %.1f b_adult %.1f rec %s BA %.4f gap %.4f" %
          (r[0], r[1], r[2], [round(x, 3) for x in r[3]], r[4], r[5]))

# ---------------- mood ----------------
MCL = ["calm", "happy", "sad", "angry"]
z, y, ids, race, ageg = load("mood", "dev")


def mood_pred(logits, bias, margin):
    x = logits + bias
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    probs = e / e.sum(1, keepdims=True)
    p = probs.argmax(1).copy()
    sadang = np.isin(p, [2, 3])
    m = sadang & (np.maximum(probs[:, 2], probs[:, 3]) - probs[:, 0] < margin)
    p[m] = 0
    return p


def mood_eval(bias, margin, z_=None, y_=None, race_=None, ageg_=None):
    z_ = z if z_ is None else z_
    y_ = y if y_ is None else y_
    race_ = race if race_ is None else race_
    ageg_ = ageg if ageg_ is None else ageg_
    p = mood_pred(z_, bias, margin)
    yi = np.array([MCL.index(v) for v in y_])
    f1s = []
    for c in range(4):
        tp = ((p == c) & (yi == c)).sum()
        fp = ((p == c) & (yi != c)).sum()
        fn = ((p != c) & (yi == c)).sum()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    mf1 = float(np.mean(f1s))
    calm = yi == 0
    cerr = float(np.isin(p[calm], [2, 3]).mean())
    gr = gap(yi, p, race_, [0, 1, 2, 3])
    ga = gap(yi, p, ageg_, [0, 1, 2, 3])
    dep = mf1 >= 0.65
    pts = [points(mf1, ">=", .65, .80),
           points(cerr, "<=", .10, .03) if dep else 0,
           points(gr, "<=", .08, .03) if dep and not np.isnan(gr) else 0,
           points(ga, "<=", .08, .03) if dep and not np.isnan(ga) else 0]
    return float(np.mean(pts)), mf1, cerr, gr, ga


print("MOOD dev baseline (margin .2):", mood_eval(np.zeros(4), 0.2))
mbest = []
for bc in np.arange(0.0, 1.21, 0.2):
    for bg in (0.0, -0.25, -0.5, -0.75):
        for bh in (-0.25, 0.0, 0.25):
            for margin in (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8):
                bias = np.array([bc, bh, bg, bg])
                tp, mf1, cerr, gr, ga = mood_eval(bias, margin)
                mbest.append((tp, round(float(bc), 2), round(float(bh), 2),
                              round(float(bg), 2), margin, mf1, cerr, gr, ga))
mbest.sort(reverse=True)
for r in mbest[:10]:
    print(" mood dev pts %.3f b_calm %.1f b_happy %.2f b_neg %.2f margin %.1f "
          "F1 %.4f calmErr %.4f raceGap %.4f ageGap %.4f" % r)

# apply chosen (dev-top) configs to test logits
_, bc, ba_, *_ = best[0]
zt, yt, idt, _, _ = load("age", "test")
p = (zt + np.array([bc, 0.0, ba_])).argmax(1)
with open("/w/work/answers/age_cal.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "age_group"])
    for i, pp in zip(idt, p):
        w.writerow([i, ACL[int(pp)]])
print("wrote age_cal.csv bias", bc, ba_)

_, bc2, bh2, bg2, margin2, *_ = mbest[0]
zt, yt, idt, _, _ = load("mood", "test")
p = mood_pred(zt, np.array([bc2, bh2, bg2, bg2]), margin2)
with open("/w/work/answers/mood_cal.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "mood"])
    for i, pp in zip(idt, p):
        w.writerow([i, MCL[int(pp)]])
print("wrote mood_cal.csv bias", bc2, bh2, bg2, "margin", margin2)
