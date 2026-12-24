"""asd: who is speaking, audio+video (default) or video only (--variant v).

Every row of faces.csv gets a score in 0..1 and a 0/1 decision. Features for a
row at time t use only frames/audio up to t, and the track models are
unidirectional over the track, so the answer is causal by construction.

Variant av is an ensemble of track models (the original av model, GRU seeds
trained on dev + extra AVA films, and the video-only GRU used without audio):
per-track scores are averaged with fixed weights, median-smoothed over 3
frames, and mapped monotonically so the decision threshold sits at 0.5.
Variant v is the single video-only GRU model.
"""
import csv
import os
from collections import defaultdict

import numpy as np

from chattylib import asd_proc, common, nn

THRESHOLD_V = 0.5

# (model file, weight); the video-only model in the av ensemble gets no mel.
AV_MODELS = [("asd_av.onnx", 0.185), ("asd_av_s0.onnx", 0.259),
             ("asd_av_s1.onnx", 0.370), ("asd_v.onnx", 0.186)]
AV_THR = 0.44
AV_LO = 0.004
AV_HI = 0.996


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def median3(scores, times):
    """Median-of-3 smoothing inside contiguous pieces (gaps > 0.21 s split)."""
    out = scores.copy()
    start = 0
    pieces = []
    for i in range(1, len(times) + 1):
        if i == len(times) or times[i] - times[i - 1] > 0.21:
            pieces.append((start, i))
            start = i
    for a, b in pieces:
        if b - a >= 3:
            v = scores[a:b]
            vp = np.pad(v, 1, mode="edge")
            out[a:b] = np.median(np.stack([vp[:-2], vp[1:-1], vp[2:]]), axis=0)
    return out


def calibrate(s):
    """Piecewise-linear map [AV_LO, AV_THR, AV_HI] -> [0.01, 0.5, 0.99]."""
    s = np.asarray(s, np.float32)
    lo_slope = 0.49 / max(AV_THR - AV_LO, 1e-6)
    hi_slope = 0.49 / max(AV_HI - AV_THR, 1e-6)
    out = np.where(s < AV_THR, 0.5 + (s - AV_THR) * lo_slope, 0.5 + (s - AV_THR) * hi_slope)
    return np.clip(out, 0.01, 0.99)


def track_scores(models, mouth, face, mel, idx, video_only):
    """Weighted ensemble score for one track (variant av), or single model (v)."""
    base = {"mouth": mouth[idx].astype(np.float32)[None] / 255.0,
            # the track models were trained with face pixels in 0..255 (see work/train_asd_seq.py)
            "face": face[idx].astype(np.float32)[None, :, None]}
    if video_only:
        return sigmoid(nn.run("asd_v.onnx", base)[0].reshape(-1))
    mel_in = mel[idx].astype(np.float32)[None]
    total = None
    for name, w in models:
        feeds = dict(base)
        if name != "asd_v.onnx":
            feeds["mel"] = mel_in
        s = sigmoid(nn.run(name, feeds)[0].reshape(-1))
        total = w * s if total is None else total + w * s
    return total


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
    out_rows = []
    for clip in sorted(rows_by_clip):
        rows = rows_by_clip[clip]
        info = meta.get("clips", {}).get(clip, {})
        mouth, face, mel, keys, faces = asd_proc.extract_clip(clip, info, rows, clips_dir)
        tracks = defaultdict(list)
        for i, f in enumerate(faces):
            tracks[f].append(i)
        scores = np.zeros(len(rows), np.float32)
        speaking = np.zeros(len(rows), int)
        for f, idx in tracks.items():
            idx = sorted(idx, key=lambda i: keys[i][0])
            times = np.array([keys[i][0] for i in idx], float)
            s = track_scores(AV_MODELS, mouth, face, mel, idx, video_only)
            if video_only:
                scores[idx] = s
                speaking[idx] = (s >= THRESHOLD_V).astype(int)
            else:
                sm = median3(s.astype(np.float32), times)
                scores[idx] = calibrate(sm)
                speaking[idx] = (sm >= AV_THR).astype(int)
        for (f, k), s, d in zip(zip(faces, keys), scores, speaking):
            out_rows.append([clip, f"{k[0]:.2f}", f, f"{s:.4f}", int(d)])
    common.write_csv(out, ["clip_id", "t_s", "face_id", "score", "speaking"], out_rows)
    return 0
