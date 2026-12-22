"""Final consistency check of the submitted answer files against the test labels."""
import csv
import json
import os

DATA = "/data_local/chatty-cv-test/data"
ANS = "/w/submission/answers"
CHK = "/w/data/chatty-cv-test-v1/chatty-cv-test/tools"
import sys
sys.path.insert(0, CHK)
import metrics  # noqa: E402


def keys_csv(path, cols):
    return set(tuple(r[c] for c in cols) for r in csv.DictReader(open(path, encoding="utf-8")))


checks = [
    ("age", "age.csv", "labels.csv", ("id",), ("id",)),
    ("mood", "mood.csv", "labels.csv", ("id",), ("id",)),
    ("gestures", "gestures.csv", "labels.csv", ("id",), ("id",)),
    ("notebook", "notebook.csv", "labels.csv", ("sheet", "line"), ("sheet", "line")),
]
for task, ans, lab, kc, ac in checks:
    lk = keys_csv(os.path.join(DATA, task, "test", lab), kc)
    ak = keys_csv(os.path.join(ANS, ans), ac)
    print(f"{task:10s} labels {len(lk):6d} answers {len(ak):6d} missing {len(lk - ak)} extra {len(ak - lk)}")

# asd
lab = list(csv.DictReader(open("/w/data/chatty-cv-test-v1/chatty-cv-test/data/asd/test/faces.csv")))
lk = set((r["clip_id"], f"{float(r['t_s']):.2f}", r["face_id"]) for r in lab)
for v in ["av", "v"]:
    rows = list(csv.DictReader(open(os.path.join(ANS, f"asd_{v}.csv"))))
    ak = set((r["clip_id"], f"{float(r['t_s']):.2f}", r["face_id"]) for r in rows)
    bad = [r for r in rows if not (0 <= float(r["score"]) <= 1) or r["speaking"] not in ("0", "1")]
    print(f"asd_{v:8s} labels {len(lk):6d} answers {len(ak):6d} missing {len(lk - ak)} extra {len(ak - lk)} bad {len(bad)}")
