"""Extract causal per-face ASD features from the prepared clips (driver around the shared processor).

  python work/asd_features.py dev
  python work/asd_features.py test
Saves one .npz per clip into data/asd/<split>/features/.
"""
import csv
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, "/w/solution")
from chattylib import asd_proc  # noqa: E402

ROOT = os.environ.get("CHATTY_DATA", "/w/data/chatty-cv-test-v1/chatty-cv-test")


def main(split, shard=0, nshards=1):
    base = os.path.join(ROOT, "data", "asd", split)
    inp = os.path.join(base, "input")
    outdir = os.path.join(base, "features")
    os.makedirs(outdir, exist_ok=True)
    meta = json.load(open(os.path.join(inp, "meta.json")))
    by_clip = defaultdict(list)
    faces_path = os.path.join(base, "faces.csv")
    if not os.path.exists(faces_path):
        faces_path = os.path.join(inp, "faces.csv")
    with open(faces_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_clip[r["clip_id"]].append({"t": float(r["t_s"]), "face": r["face_id"], "speaking": int(r.get("speaking") or 0),
                                         "face_px": float(r["face_px"]), "x1": float(r["x1"]), "y1": float(r["y1"]),
                                         "x2": float(r["x2"]), "y2": float(r["y2"])})
    clips = sorted(meta["clips"])[shard::nshards]
    for ci, clip in enumerate(clips):
        mp4 = os.path.join(inp, "clips", clip + ".mp4")
        if not os.path.exists(mp4):
            print("missing clip", clip)
            continue
        rows = by_clip.get(clip, [])
        if not rows:
            continue
        np_path = os.path.join(outdir, clip + ".npz")
        if os.path.exists(np_path):
            continue
        mouth, face, mel, keys, faces = asd_proc.extract_clip(clip, meta["clips"][clip], rows,
                                                             os.path.join(inp, "clips"))
        import numpy as np
        np.savez_compressed(np_path, mouth=mouth, face=face, mel=mel, keys=keys, faces=faces,
                            has_audio=np.array([int(os.path.exists(os.path.join(inp, "clips", clip + ".wav")))]))
        if ci % 10 == 0:
            print(split, ci, clip, len(rows), flush=True)
    print("done", split)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    main(a.split, a.shard, a.nshards)
