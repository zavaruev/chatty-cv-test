"""Run the official ASD causality check (check_submission.asd_input/compare_causal) without Docker.

Executes /w/solution/run directly inside the dev container (which has ffmpeg).
  python work/check_causality.py dev 3 [seed]
"""
import csv
import json
import os
import random
import shutil
import subprocess
import sys

TOOLS = "/w/data/chatty-cv-test-v1/chatty-cv-test/tools"
sys.path.insert(0, TOOLS)
import check_submission as cs  # noqa: E402

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "dev"
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 1
OUT = "/tmp/causal_check"


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    inp = f"/w/work/minidata2/asd/{SPLIT}/input"
    donors = sys.argv[4] if len(sys.argv) > 4 else f"/w/work/minidata2/asd/{'test' if SPLIT == 'dev' else 'dev'}/input"
    asd_main = os.path.join(OUT, "main")
    asd_cut = os.path.join(OUT, "causal")
    cs.asd_input(inp, asd_main, SEED)
    cut = cs.asd_input(inp, asd_cut, SEED, donors=donors)
    print("cut clips", cut, flush=True)
    for variant in ["av", "v"]:
        main_in, cut_in = asd_main, asd_cut
        if variant == "v":
            main_in = cs.video_only_copy(asd_main, os.path.join(OUT, "main_v"))
            cut_in = cs.video_only_copy(asd_cut, os.path.join(OUT, "causal_v"))
        full_csv = os.path.join(OUT, f"full_{variant}.csv")
        cut_csv = os.path.join(OUT, f"cut_{variant}.csv")
        for src, dst in ((main_in, full_csv), (cut_in, cut_csv)):
            r = subprocess.run([sys.executable, "/w/solution/run", "asd", src, dst, "--variant", variant],
                               capture_output=True, text=True)
            print(variant, "run rc", r.returncode, r.stderr[-300:], flush=True)
        share, n = cs.compare_causal(full_csv, cut_csv, cut)
        print(f"{variant}: causal match {share:.4f} over {n} rows -> {'OK' if share >= 0.99 else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main()
