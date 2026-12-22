"""Causal EMA smoothing of the ASD scores on the dev split (light run on stored features).

  python work/asd_smooth_analysis.py av
Reports the official metrics for several smoothing strengths.
"""
import glob
import os
import subprocess
import sys

import numpy as np
import onnxruntime as ort

ROOT = "/w/data/chatty-cv-test-v1/chatty-cv-test"
variant = sys.argv[1] if len(sys.argv) > 1 else "av"

d = os.path.join(ROOT, "data", "asd", "dev", "features")
rows = []
for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
    z = np.load(p)
    clip = os.path.basename(p)[:-4]
    keys = z["keys"]
    faces = z["faces"]
    mouth = z["mouth"]
    face = z["face"]
    mel = z["mel"]
    rows.append((clip, keys, faces, mouth, face, mel))

all_keys = np.concatenate([r[1] for r in rows])
all_faces = np.concatenate([r[2] for r in rows])
all_clip = np.concatenate([np.array([r[0]] * len(r[1])) for r in rows])
mouth = np.concatenate([r[3] for r in rows])
face = np.concatenate([r[4] for r in rows])
mel = np.concatenate([r[5] for r in rows])

sess = ort.InferenceSession(f"/w/work/asd_{variant}.onnx", providers=["CPUExecutionProvider"])
names = [i.name for i in sess.get_inputs()]
scores = np.zeros(len(all_keys), np.float32)
for i in range(0, len(all_keys), 512):
    feeds = {"mouth": mouth[i:i + 512].astype(np.float32) / 255.0,
             "face": face[i:i + 512].astype(np.float32)[:, None] / 255.0}
    if "mel" in names:
        feeds["mel"] = mel[i:i + 512].astype(np.float32)
    z = sess.run(None, feeds)[0].reshape(-1)
    scores[i:i + 512] = 1 / (1 + np.exp(-z))

track = np.array([f"{c}|{f}" for c, f in zip(all_clip, all_faces)])
# rows are ordered by (clip, time), so each track is processed in time order


def smooth(alpha):
    s = np.zeros_like(scores)
    state = {}
    for i in range(len(scores)):
        t = track[i]
        if alpha <= 0:
            s[i] = scores[i]
        else:
            state[t] = alpha * state.get(t, 0.0) + (1 - alpha) * scores[i]
            s[i] = state[t]
    return s


def run_metrics(dec, path):
    with open(path, "w") as f:
        f.write("clip_id,t_s,face_id,score,speaking\n")
        for c, fce, k, sc, dd in zip(all_clip, all_faces, all_keys, scores, dec):
            f.write(f"{c},{k[0]:.2f},{fce},{sc:.4f},{int(dd)}\n")
    cmd = [sys.executable, os.path.join(ROOT, "tools", "metrics.py"), "asd",
           os.path.join(ROOT, "data", "asd", "dev", "faces.csv"), path]
    if variant == "v":
        cmd.append("--video-only")
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    import re
    res = {}
    for line in out.splitlines():
        m = re.match(r"^(ASD .*?)\s{2,}(\S+)", line)
        if m and m.group(1).strip() not in res:
            res[m.group(1).strip()] = m.group(2)
    return res


print(f"{'alpha':>6} {'BA':>6} {'mAP':>6} {'AUC':>6} {'start':>6} {'stop':>6} {'missed':>7}")
for alpha in [0.0, 0.2, 0.4, 0.6, 0.8]:
    sm = smooth(alpha)
    dec = sm >= 0.5
    r = run_metrics(dec, f"/tmp/asd_smooth_{alpha}.csv")
    print(f"{alpha:>6} {r.get('ASD balanced accuracy', '-'):>6} {r.get('ASD mAP', '-'):>6} "
          f"{r.get('ASD AUC', '-'):>6} {r.get('ASD start delay p90 s', '-'):>6} "
          f"{r.get('ASD stop delay p90 s', '-'):>6} {r.get('ASD missed speech segments', '-'):>7}")
