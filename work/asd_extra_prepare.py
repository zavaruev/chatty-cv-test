"""Prepare extra AVA-ActiveSpeaker train films as an extra ASD split.

  python work/asd_extra_prepare.py [n_films]

Downloads 4-minute segments of the selected films, links their annotation CSVs and
writes /w/data/extra/split/manifest.tsv so that work/asd_parallel.py can build the clips.
Excludes every film that appears in the task's dev or test manifests.
"""
import os
import shutil
import sys

sys.path.insert(0, "/w/work")
import asd_parallel as ap  # noqa: E402

ARCH = "/w/data/chatty-cv-test-v1/chatty-cv-test"
EXTRA = "/w/data/extra"
LABELS_SRC = os.path.join(EXTRA, "ava_activespeaker_train_v1.0")


def task_films():
    out = set()
    for split in ("dev", "test"):
        for line in open(os.path.join(ARCH, "data", "asd", split, "manifest.tsv")):
            if line.strip() and not line.startswith("#"):
                out.add(line.split("\t")[0].split(".")[0])
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 48
    exclude = task_films()
    films = []
    for f in os.listdir(LABELS_SRC):
        if not f.endswith("-activespeaker.csv"):
            continue
        vid = f[:-len("-activespeaker.csv")]
        if vid in exclude:
            continue
        rows = sum(1 for _ in open(os.path.join(LABELS_SRC, f)))
        films.append((rows, vid, f))
    films.sort(reverse=True)
    sel = films[:n]
    print("selected", len(sel), "of", len(films), "films; top rows", sel[0][0], "min", sel[-1][0], flush=True)

    split = os.path.join(EXTRA, "split")
    raw = os.path.join(split, "raw")
    lab = os.path.join(split, "ava_labels")
    os.makedirs(raw, exist_ok=True)
    os.makedirs(lab, exist_ok=True)
    manifest = open(os.path.join(split, "manifest.tsv"), "w")
    manifest.write("# film\tlabels\tstart_s\tdur_s\trect_x0,y0,x1,y1\tfps\n")
    import cv2
    for rows, vid, fname in sel:
        dst_lab = os.path.join(lab, fname)
        if not os.path.exists(dst_lab):
            shutil.copyfile(os.path.join(LABELS_SRC, fname), dst_lab)
        start, dur = 900.0, 240.0
        got = None
        for ext in (".mp4", ".mkv"):
            film = vid + ext
            out = os.path.join(raw, vid + ".mkv")
            if ap.fetch(film, start, dur, out):
                got = film
                break
        if not got:
            print("failed", vid, flush=True)
            continue
        cap = cv2.VideoCapture(out)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()
        manifest.write(f"{os.path.join(raw, vid + chr(46) + chr(109) + chr(107) + chr(118))}\tava_labels/{fname}\t{start}\t{dur}\t0,0,{w},{h}\t{fps:.6f}\n")
        manifest.flush()
        print("ready", got, w, h, round(fps, 3), flush=True)
    manifest.close()
    print("manifest films", sum(1 for _ in open(os.path.join(split, "manifest.tsv"))) - 1)


if __name__ == "__main__":
    main()
