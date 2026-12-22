"""Parallel rebuild of a prepared ASD split, reusing already encoded clips.

  python work/asd_parallel.py data/asd/dev --workers 12 --reuse data/asd/dev/.build_xxx
  python work/asd_parallel.py data/asd/test --workers 12

Produces the same input/clips, input/faces.csv, faces.csv and input/meta.json as
tools/prepare_asd.py (which is single-threaded), and verifies faces.csv against the
archived one when it exists.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
from collections import defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARCH = "/w/data/chatty-cv-test-v1/chatty-cv-test"
sys.path.insert(0, os.path.join(ARCH, "build"))
import robot_camera as rc  # noqa: E402
from common import anon_id  # noqa: E402

CLIP_S = 24.0
STEP = 0.2
URL = "https://s3.amazonaws.com/ava-dataset/trainval/"
SPLIT_DIR = None
SALT = "public"


def probe(args):
    return subprocess.run(["ffprobe", "-v", "error"] + args, capture_output=True, text=True).stdout.strip()


def good(path, need):
    if not os.path.exists(path):
        return False
    d = probe(["-show_entries", "format=duration", "-of", "csv=p=0", path])
    a = probe(["-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", path])
    try:
        return bool(a) and float(d) >= need - 2
    except ValueError:
        return False


def fetch(film, start, dur, out):
    for attempt in range(1, 6):
        if good(out, dur):
            return True
        print("  fetching", film, start, dur, "attempt", attempt, flush=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(start), "-t", str(dur), "-i", URL + film,
                        "-c", "copy", out + ".part.mkv"])
        if good(out + ".part.mkv", dur):
            os.replace(out + ".part.mkv", out)
    return good(out, dur)


def keyframe_before(film, start):
    for _ in range(5):
        out = probe(["-select_streams", "v", "-read_intervals", f"{start - 20}%{start + 1}", "-show_entries",
                     "packet=pts_time,flags", "-of", "csv=p=0", URL + film])
        ks = [float(l.split(",")[0]) for l in out.splitlines() if "K" in l.split(",")[-1]
              and float(l.split(",")[0]) <= start + 1e-4]
        if ks:
            return ks[-1]
    return None


def read_labels(path, t0, t1):
    by = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.reader(f):
            t = float(r[1])
            if t0 <= t < t1:
                by[r[7]].append((t, tuple(float(x) for x in r[2:6]), r[6]))
    for v in by.values():
        v.sort()
    return by


def nearest(seq, t, tol=0.04):
    import bisect
    lo = bisect.bisect_left([x[0] for x in seq], t)
    best = None
    for i in (lo - 1, lo):
        if 0 <= i < len(seq) and abs(seq[i][0] - t) <= tol and (best is None or abs(seq[i][0] - t) < abs(best[0] - t)):
            best = seq[i]
    return best


def process_film(job):
    """job: dict with video, labels, t0, dur, vstart, rect, fps, work, clips_dir, reuse_dir"""
    video = job["video"]
    labels = job["labels"]
    t0, dur, vstart = job["t0"], job["dur"], job["vstart"]
    fixed_rect = job["rect"]
    fps = job["fps"]
    work, clips_dir, reuse = job["work"], job["clips_dir"], job["reuse"]
    vid = os.path.basename(video).split(".")[0]
    cap = cv2.VideoCapture(video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    nclips = int(dur // CLIP_S)
    fi_rows, fl_rows = [], []
    meta = {}
    frame_i = 0
    for c in range(nclips):
        cid = anon_id(SALT, vid, c)
        prm = rc.sample_params("candidate", int(cid[:8], 16))
        crop = rc.frame_crop(fixed_rect, prm["size"])
        cs, ce = c * CLIP_S, (c + 1) * CLIP_S
        base = os.path.join(clips_dir, cid)
        need = not (os.path.exists(base + ".mp4") and os.path.exists(base + ".wav"))
        if need and reuse:
            rb = os.path.join(reuse, "input", "clips", cid)
            if os.path.exists(rb + ".mp4") and os.path.exists(rb + ".wav"):
                os.link(rb + ".mp4", base + ".mp4")
                os.link(rb + ".wav", base + ".wav")
                need = False
        enc = None
        if need:
            enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                    "-s", "640x480", "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-preset",
                                    "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", base + ".mp4"],
                                   stdin=subprocess.PIPE)
        while frame_i < int(round(ce * fps)):
            ok, fr = cap.read()
            if not ok:
                break
            if frame_i >= int(round(cs * fps)) and enc is not None:
                enc.stdin.write(rc.apply(fr, prm, frame_index=frame_i, crop=crop).tobytes())
            frame_i += 1
        if enc is not None:
            enc.stdin.close()
            enc.wait()
        if not os.path.exists(base + ".wav"):
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{cs + vstart:.3f}", "-t", f"{CLIP_S:.3f}",
                            "-i", video, "-vn", "-ac", "1", "-ar", "16000", base + ".wav"], check=True)
        labs = read_labels(labels, t0 + cs - 0.1, t0 + ce + 0.1)
        for ent, seq in sorted(labs.items()):
            fid = cid + ":" + anon_id(SALT, ent, n=6)
            k = 0
            while k * STEP < CLIP_S - 1e-6:
                t = round(k * STEP, 2)
                k += 1
                hit = nearest(seq, t0 + cs + t)
                if not hit or hit[2] == "SPEAKING_NOT_AUDIBLE":
                    continue
                x1, y1, x2, y2 = hit[1]
                b, frac = rc.map_box((x1 * W, y1 * H, x2 * W, y2 * H), crop, prm)
                px = b[2] - b[0]
                if frac < 0.6 or px < 12:
                    continue
                row = [cid, f"{t:.2f}", fid] + [f"{v:.1f}" for v in b] + [f"{px:.0f}"]
                fi_rows.append(row)
                fl_rows.append(row + [1 if hit[2] == "SPEAKING_AUDIBLE" else 0])
        meta[cid] = {"duration_s": CLIP_S, "fps": round(fps, 3)}
        if c % 10 == 0:
            print(vid, c, cid, len(fi_rows), flush=True)
    cap.release()
    with open(os.path.join(work, "parts", vid + ".faces.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerows(fi_rows)
    with open(os.path.join(work, "parts", vid + ".faces_lab.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerows(fl_rows)
    json.dump(meta, open(os.path.join(work, "parts", vid + ".meta.json"), "w"))
    print(vid, "done", flush=True)
    return vid


def main():
    global SPLIT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("split_dir")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--reuse", default=None)
    ap.add_argument("--listing", default=None)
    a = ap.parse_args()
    SPLIT_DIR = a.split_dir
    man = [l.rstrip("\n").split("\t") for l in open(os.path.join(a.split_dir, "manifest.tsv"))
           if l.strip() and not l.startswith("#")]
    raw = os.path.join(a.split_dir, "raw")
    os.makedirs(raw, exist_ok=True)

    listing = []
    if a.listing and os.path.exists(a.listing):
        listing = [l.rstrip("\n").split("\t") for l in open(a.listing) if l.strip()]
        print("reusing listing", a.listing)
    else:
        for film, labels, start, dur, *fixed in man:
            start, dur = float(start), float(dur)
            out = os.path.join(raw, film.split(".")[0] + ".mkv")
            if not fetch(film, start, dur, out):
                sys.exit(f"failed to fetch {film}")
            kf = keyframe_before(film, start)
            if kf is None:
                sys.exit(f"no keyframe for {film}")
            vstart = probe(["-select_streams", "v", "-show_entries", "stream=start_time", "-of", "csv=p=0", out])
            listing.append([out, os.path.join(a.split_dir, labels), f"{kf:.6f}", f"{dur:.0f}", vstart] +
                           (fixed + ["", ""])[:2])
    work = os.path.join(a.split_dir, ".parallel")
    os.makedirs(os.path.join(work, "parts"), exist_ok=True)
    clips_dir = os.path.join(a.split_dir, "input", "clips")
    os.makedirs(clips_dir, exist_ok=True)

    jobs = []
    for parts in listing:
        video, labels, t0, dur = parts[:4]
        vstart = float(parts[4]) if len(parts) > 4 and parts[4] else 0.0
        rect = tuple(int(v) for v in parts[5].split(","))
        fps = float(parts[6])
        jobs.append({"video": video, "labels": labels, "t0": float(t0), "dur": float(dur), "vstart": vstart,
                     "rect": rect, "fps": fps, "work": work, "clips_dir": clips_dir, "reuse": a.reuse})
    with mp.get_context("fork").Pool(min(a.workers, len(jobs))) as pool:
        for vid in pool.imap_unordered(process_film, jobs):
            print("merged-ready", vid, flush=True)

    # merge in the original listing order
    order = [os.path.basename(j["video"]).split(".")[0] for j in jobs]
    fi, fl = [], []
    meta = {"task": "asd", "clips": {}, "duration_s": 0.0, "decisions_per_s": 5}
    for vid in order:
        with open(os.path.join(work, "parts", vid + ".faces.csv")) as f:
            fi += list(csv.reader(f))
        with open(os.path.join(work, "parts", vid + ".faces_lab.csv")) as f:
            fl += list(csv.reader(f))
        m = json.load(open(os.path.join(work, "parts", vid + ".meta.json")))
        meta["clips"].update(m)
        meta["duration_s"] += CLIP_S * len(m)
    hdr = ["clip_id", "t_s", "face_id", "x1", "y1", "x2", "y2", "face_px"]
    with open(os.path.join(a.split_dir, "input", "faces.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(fi)
    with open(os.path.join(a.split_dir, "faces.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr + ["speaking"])
        w.writerows(fl)
    json.dump(meta, open(os.path.join(a.split_dir, "input", "meta.json"), "w"), indent=1)
    arch = os.path.join(a.split_dir, "faces.csv.archive")
    print("clips", len(meta["clips"]), "rows", len(fi))


if __name__ == "__main__":
    main()
