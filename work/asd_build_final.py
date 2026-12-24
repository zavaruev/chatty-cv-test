"""Build the final av ensemble answer exactly as solution/tasks/asd.py does."""
import csv
import sys

import numpy as np

WEIGHTS = {"old": 0.185, "s0": 0.259, "s1": 0.370, "s2": 0.0, "v": 0.186}
THR = 0.44
LO, HI = 0.004, 0.996
PATHS = {"old": "/w/submission/answers/asd_av.csv",
         "s0": "/w/work/answers/asd_av_seq.csv",
         "s1": "/w/work/answers/asd_av_s1_seq.csv",
         "s2": "/w/work/answers/asd_av_s2_seq.csv",
         "v": "/w/work/answers/asd_v_seq.csv"}


def load(p):
    return {(r["clip_id"], r["face_id"], r["t_s"]): float(r["score"])
            for r in csv.DictReader(open(p))}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "/w/work/answers/asd_av_final.csv"
    if len(sys.argv) > 2:  # optional weights override: old,s0,s1,s2,v
        vals = [float(x) for x in sys.argv[2].split(",")]
        WEIGHTS.update(dict(zip(["old", "s0", "s1", "s2", "v"], vals)))
    data = {n: load(p) for n, p in PATHS.items() if WEIGHTS[n] > 0}
    ks = sorted(set.intersection(*[set(d) for d in data.values()]))
    s = sum(WEIGHTS[n] * np.array([data[n][k] for k in ks]) for n in data)

    tracks = {}
    for i, k in enumerate(ks):
        tracks.setdefault(k[1], []).append((float(k[2]), i))
    sm = s.copy()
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
            x = s[idx]
            xp = np.pad(x, 1, mode="edge")
            sm[idx] = np.median(np.stack([xp[:-2], xp[1:-1], xp[2:]]), axis=0)

    lo_slope = 0.49 / (THR - LO)
    hi_slope = 0.49 / (HI - THR)
    cal = np.where(sm < THR, 0.5 + (sm - THR) * lo_slope, 0.5 + (sm - THR) * hi_slope)
    cal = np.clip(cal, 0.01, 0.99)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "t_s", "face_id", "score", "speaking"])
        for k, c, x in zip(ks, cal, sm):
            w.writerow([k[0], k[2], k[1], "%.4f" % c, int(x >= THR)])
    print("wrote", out, "weights", WEIGHTS, "smoothed lo/hi %.4f %.4f" % (sm.min(), sm.max()))


if __name__ == "__main__":
    main()
