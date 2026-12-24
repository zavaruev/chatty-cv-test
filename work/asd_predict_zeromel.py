"""Run an av track model with zeroed mel (video-only ablation) on a split."""
import os
import subprocess
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, "/w/work")
from asd_predict import load_features  # noqa: E402

ROOT = "/w/data/chatty-cv-test-v1/chatty-cv-test"


def main():
    onnx, out = sys.argv[1], sys.argv[2]
    mouth, face, mel, keys, faces, clip = load_features("test")
    sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    tracks = {}
    for i, k in enumerate(zip(clip, faces)):
        tracks.setdefault(k, []).append(i)
    scores = np.zeros(len(keys), np.float32)
    for k, idx in tracks.items():
        feeds = {"mouth": mouth[idx].astype(np.float32)[None] / 255.0,
                 "face": face[idx].astype(np.float32)[None, :, None]}
        if "mel" in names:
            feeds["mel"] = np.zeros((1, len(idx), 40, 60), np.float32)
        z = sess.run(None, feeds)[0].reshape(-1)
        scores[idx] = 1 / (1 + np.exp(-z))
    with open(out, "w") as f:
        f.write("clip_id,t_s,face_id,score,speaking\n")
        for c, fce, k, s in zip(clip, faces, keys, scores):
            f.write(f"{c},{k[0]:.2f},{fce},{s:.4f},{int(s >= 0.5)}\n")
    print("wrote", out, flush=True)
    lab = os.path.join(ROOT, "data", "asd", "test", "faces.csv")
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "metrics.py"),
                    "asd", lab, out, "--video-only"])


if __name__ == "__main__":
    main()
