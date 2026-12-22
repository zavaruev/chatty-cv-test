"""Run a trained ASD ONNX model on extracted features and write the answer CSV.

  python work/asd_predict.py --variant av --split test --thr 0.5
Writes work/answers/asd_<variant>.csv and prints metrics.py output.
"""
import argparse
import glob
import os
import subprocess
import sys

import numpy as np
import onnxruntime as ort

ROOT = os.environ.get("CHATTY_DATA", "/w/data/chatty-cv-test-v1/chatty-cv-test")


def load_features(split):
    d = os.path.join(ROOT, "data", "asd", split, "features")
    mouth, face, mel, keys, faces, clip = [], [], [], [], [], []
    for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(p)
        n = len(z["keys"])
        mouth.append(z["mouth"])
        face.append(z["face"])
        mel.append(z["mel"])
        keys.append(z["keys"])
        faces += [f.decode() if isinstance(f, bytes) else str(f) for f in z["faces"]]
        clip += [os.path.basename(p)[:-4]] * n
    return (np.concatenate(mouth), np.concatenate(face), np.concatenate(mel), np.concatenate(keys),
            np.array(faces), np.array(clip))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["av", "v"], default="av")
    ap.add_argument("--split", default="test")
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    onnx_path = a.onnx or f"/w/work/asd_{a.variant}.onnx"
    out = a.out or f"/w/work/answers/asd_{a.variant}.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    mouth, face, mel, keys, faces, clip = load_features(a.split)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    scores = np.zeros(len(keys), np.float32)
    bs = 512
    for i in range(0, len(keys), bs):
        feeds = {"mouth": mouth[i:i + bs].astype(np.float32) / 255.0,
                 "face": face[i:i + bs].astype(np.float32)[:, None] / 255.0}
        if "mel" in names:
            feeds["mel"] = mel[i:i + bs].astype(np.float32)
        z = sess.run(None, feeds)[0].reshape(-1)
        scores[i:i + bs] = 1 / (1 + np.exp(-z))
    with open(out, "w") as f:
        f.write("clip_id,t_s,face_id,score,speaking\n")
        for c, fce, k, s in zip(clip, faces, keys, scores):
            f.write(f"{c},{k[0]:.2f},{fce},{s:.4f},{int(s >= a.thr)}\n")
    print("wrote", out, "pos rate", float((scores >= a.thr).mean()))
    if a.score:
        lab = os.path.join(ROOT, "data", "asd", a.split, "faces.csv")
        cmd = [sys.executable, os.path.join(ROOT, "tools", "metrics.py"), "asd", lab, out]
        if a.variant == "v":
            cmd.append("--video-only")
        subprocess.run(cmd)


if __name__ == "__main__":
    main()
