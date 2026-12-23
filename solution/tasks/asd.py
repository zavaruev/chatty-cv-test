"""asd: who is speaking, audio+video (default) or video only (--variant v).

Every row of faces.csv gets a score in 0..1 and a 0/1 decision. Features for a
row at time t use only frames/audio up to t, and the track model is a
unidirectional GRU over the track, so the answer is causal by construction.
"""
import csv
import os
from collections import defaultdict

import numpy as np

from chattylib import asd_proc, common, nn

THRESHOLD_AV = 0.5
THRESHOLD_V = 0.5


def main(inp, out, variant="av"):
    video_only = variant == "v"
    meta = common.read_meta(inp)
    rows_by_clip = defaultdict(list)
    with open(os.path.join(inp, "faces.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows_by_clip[r["clip_id"]].append({
                "t": float(r["t_s"]), "face": r["face_id"], "speaking": 0, "face_px": float(r["face_px"]),
                "x1": float(r["x1"]), "y1": float(r["y1"]), "x2": float(r["x2"]), "y2": float(r["y2"])})
    clips_dir = os.path.join(inp, "clips")
    model = "asd_v.onnx" if video_only else "asd_av.onnx"
    thr = THRESHOLD_V if video_only else THRESHOLD_AV
    out_rows = []
    for clip in sorted(rows_by_clip):
        rows = rows_by_clip[clip]
        info = meta.get("clips", {}).get(clip, {})
        mouth, face, mel, keys, faces = asd_proc.extract_clip(clip, info, rows, clips_dir)
        tracks = defaultdict(list)
        for i, f in enumerate(faces):
            tracks[f].append(i)
        scores = np.zeros(len(rows), np.float32)
        for f, idx in tracks.items():
            idx = sorted(idx, key=lambda i: keys[i][0])
            feeds = {"mouth": mouth[idx].astype(np.float32)[None] / 255.0,
                     # the track model was trained with face pixels in 0..255 (see work/train_asd_seq.py)
                     "face": face[idx].astype(np.float32)[None, :, None]}
            if not video_only:
                feeds["mel"] = mel[idx].astype(np.float32)[None]
            z = nn.run(model, feeds)[0].reshape(-1)
            scores[idx] = 1.0 / (1.0 + np.exp(-z))
        for f, k, s in zip(faces, keys, scores):
            out_rows.append([clip, f"{k[0]:.2f}", f, f"{s:.4f}", int(s >= thr)])
    common.write_csv(out, ["clip_id", "t_s", "face_id", "score", "speaking"], out_rows)
    return 0
