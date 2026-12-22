"""asd: who is speaking, audio+video (default) or video only (--variant v).

Every row of faces.csv gets a score in 0..1 and a 0/1 decision. Features for a
row at time t use only frames/audio up to t, so the answer is causal.
"""
import csv
import os
from collections import defaultdict

import numpy as np

from chattylib import asd_proc, common, nn

THRESHOLD_AV = 0.5
THRESHOLD_V = 0.5
BATCH = 256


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
    out_rows = []
    buf = {"mouth": [], "face": [], "mel": [], "key": []}
    for clip in sorted(rows_by_clip):
        rows = rows_by_clip[clip]
        info = meta.get("clips", {}).get(clip, {})
        mouth, face, mel, keys, faces = asd_proc.extract_clip(clip, info, rows, clips_dir)
        buf["mouth"].append(mouth)
        buf["face"].append(face)
        buf["mel"].append(mel)
        buf["key"].append((clip, faces, keys))
    mouth = np.concatenate(buf["mouth"])
    face = np.concatenate(buf["face"])
    mel = np.concatenate(buf["mel"])
    scores = np.zeros(len(mouth), np.float32)
    for i in range(0, len(mouth), BATCH):
        feeds = {"mouth": mouth[i:i + BATCH].astype(np.float32) / 255.0,
                 "face": face[i:i + BATCH].astype(np.float32)[:, None] / 255.0}
        if not video_only:
            feeds["mel"] = mel[i:i + BATCH].astype(np.float32)
        z = nn.run(model, feeds)[0].reshape(-1)
        scores[i:i + BATCH] = 1.0 / (1.0 + np.exp(-z))
    thr = THRESHOLD_V if video_only else THRESHOLD_AV
    pos = 0
    for clip, faces, keys in buf["key"]:
        for f, k, s in zip(faces, keys, scores[pos:pos + len(faces)]):
            out_rows.append([clip, f"{k[0]:.2f}", f, f"{s:.4f}", int(s >= thr)])
        pos += len(faces)
    common.write_csv(out, ["clip_id", "t_s", "face_id", "score", "speaking"], out_rows)
    return 0
