"""Extract mouth crops for the lips task (GRID clips, frontal speaker).

  python work/lips_extract.py dev
  python work/lips_extract.py test
Saves one npz per clip: frames (75,64,64) uint8 in /data_local/chatty-cv-test/data/lips/<split>/mouth/.
"""
import os
import sys

import cv2
import numpy as np

DATA = "/data_local/chatty-cv-test/data/lips"
X1, Y1, X2, Y2 = 220, 280, 420, 420
SIZE = 64


def main(split):
    src = os.path.join(DATA, split, "input", "clips")
    dst = os.path.join(DATA, split, "mouth")
    os.makedirs(dst, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if not f.endswith(".mp4"):
            continue
        cap = cv2.VideoCapture(os.path.join(src, f))
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(fr[Y1:Y2, X1:X2], cv2.COLOR_BGR2GRAY)
            frames.append(cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
        cap.release()
        np.savez_compressed(os.path.join(dst, f[:-4] + ".npz"), frames=np.stack(frames))
    print("done", split, len(os.listdir(dst)))


if __name__ == "__main__":
    main(sys.argv[1])
