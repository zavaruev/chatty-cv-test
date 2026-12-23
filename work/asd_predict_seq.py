"""Run the track-level (GRU) ASD ONNX on extracted features and write the answer CSV.

  python work/asd_predict_seq.py --variant v --split test --onnx /w/work/asd_v_seq.onnx --score
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, "/w/work")
from asd_predict import load_features  # noqa: E402

ROOT = "/w/data/chatty-cv-test-v1/chatty-cv-test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["av", "v"], default="v")
    ap.add_argument("--split", default="test")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    out = a.out or f"/w/work/answers/asd_{a.variant}_seq.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    mouth, face, mel, keys, faces, clip = load_features(a.split)
    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    tracks = {}
    for i, k in enumerate(zip(clip, faces)):
        tracks.setdefault(k, []).append(i)
    scores = np.zeros(len(keys), np.float32)
    for k, idx in tracks.items():
        feeds = {"mouth": mouth[idx].astype(np.float32)[None] / 255.0,
                 "face": face[idx].astype(np.float32)[None, :, None]}
        if "mel" in names:
            feeds["mel"] = mel[idx].astype(np.float32)[None]
        z = sess.run(None, feeds)[0].reshape(-1)
        scores[idx] = 1 / (1 + np.exp(-z))
    with open(out, "w") as f:
        f.write("clip_id,t_s,face_id,score,speaking\n")
        for c, fce, k, s in zip(clip, faces, keys, scores):
            f.write(f"{c},{k[0]:.2f},{fce},{s:.4f},{int(s >= a.thr)}\n")
    print("wrote", out, "pos rate", float((scores >= a.thr).mean()), flush=True)
    if a.score:
        lab = os.path.join(ROOT, "data", "asd", a.split, "faces.csv")
        cmd = [sys.executable, os.path.join(ROOT, "tools", "metrics.py"), "asd", lab, out]
        if a.variant == "v":
            cmd.append("--video-only")
        subprocess.run(cmd)


if __name__ == "__main__":
    main()
