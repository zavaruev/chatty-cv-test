"""Build an av ensemble from two answer files and calibrate its decision threshold.

Usage: python asd_av_ensemble.py OLD.csv NEW.csv LABELS.csv OUT.csv
"""
import csv
import sys

import numpy as np


def load(p):
    return {(r["clip_id"], r["face_id"], r["t_s"]): float(r["score"])
            for r in csv.DictReader(open(p))}


def load_labels(p):
    rows = list(csv.DictReader(open(p)))
    if not rows:
        return {}
    cols = rows[0].keys()
    spk = [c for c in cols if "speak" in c.lower()]
    spk = spk[0] if spk else list(cols)[-1]
    return {(r["clip_id"], r["face_id"], r["t_s"]): int(float(r[spk])) for r in rows}


def ba(y, s, t):
    p = s >= t
    tp = ((p) & (y == 1)).sum()
    fn = ((~p) & (y == 1)).sum()
    tn = ((~p) & (y == 0)).sum()
    fp = ((p) & (y == 0)).sum()
    return 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))


def main():
    a = load(sys.argv[1])
    b = load(sys.argv[2])
    lab = load_labels(sys.argv[3])
    out = sys.argv[4]

    keys = sorted(set(a) & set(b))
    ks = [k for k in keys if k in lab]
    print("rows old/new/common/labeled:", len(a), len(b), len(keys), len(ks))

    s = np.array([(a[k] + b[k]) / 2 for k in ks])
    y = np.array([lab[k] for k in ks])

    best = max(((round(t, 2), ba(y, s, t)) for t in np.arange(0.30, 0.71, 0.02)),
               key=lambda x: x[1])
    print("best threshold %.2f -> BA %.4f" % best)
    t = best[0]

    lo, hi = float(s.min()), float(s.max())
    scale = min(0.49 / max(t - lo, 1e-9), 0.49 / max(hi - t, 1e-9))

    def cal(x):
        return 0.5 + (x - t) * scale

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "t_s", "face_id", "score", "speaking"])
        for k in keys:
            e = (a[k] + b[k]) / 2
            w.writerow([k[0], k[2], k[1], "%.6f" % cal(e), int(e >= t)])
    print("wrote", out)


if __name__ == "__main__":
    main()
