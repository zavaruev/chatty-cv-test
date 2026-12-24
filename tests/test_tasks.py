import csv
import json
import os

import cv2
import numpy as np
import pytest

from chattylib import nn
from tasks import age, asd, gestures, lips, mood, pose, teach


def fake_logits(logits):
    def _run(name, feeds, threads=1):
        n = len(next(iter(feeds.values())))
        return [np.tile(np.asarray(logits, np.float32), (n, 1))]
    return _run


def read_csv(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


# ------------------------------------------------------------------ age / mood / gestures
def test_age_task(make_input, tmp_path, monkeypatch):
    inp, ids = make_input({"task": "age", "count": 3, "classes": ["child", "teen", "adult"]})
    monkeypatch.setattr(nn, "run", fake_logits([2.0, 0.1, 0.0]))
    out = str(tmp_path / "age.csv")
    assert age.main(inp, out) == 0
    rows = read_csv(out)
    assert [r["id"] for r in rows] == ids
    assert {r["age_group"] for r in rows} == {"child"}


def test_age_task_second_class(make_input, tmp_path, monkeypatch):
    inp, _ = make_input({"task": "age", "count": 3, "classes": ["child", "teen", "adult"]})
    monkeypatch.setattr(nn, "run", fake_logits([0.0, 3.0, 1.0]))
    out = str(tmp_path / "age.csv")
    age.main(inp, out)
    assert {r["age_group"] for r in read_csv(out)} == {"teen"}


def test_mood_task(make_input, tmp_path, monkeypatch):
    inp, ids = make_input({"task": "mood", "count": 3, "classes": ["calm", "happy", "sad", "angry"]})
    monkeypatch.setattr(nn, "run", fake_logits([0.0, 0.0, 0.0, 5.0]))
    out = str(tmp_path / "mood.csv")
    assert mood.main(inp, out) == 0
    assert {r["mood"] for r in read_csv(out)} == {"angry"}


def test_gestures_ignores_meta_class_order(make_input, tmp_path, monkeypatch):
    """Regression: meta.json lists classes in a different order than the model was trained with."""
    meta_order = ["palm", "like", "dislike", "ok", "peace", "fist", "one", "point", "call", "no_gesture"]
    inp, ids = make_input({"task": "gestures", "count": 3, "classes": meta_order})
    monkeypatch.setattr(nn, "run", fake_logits([9.0] + [0.0] * 9))
    out = str(tmp_path / "g.csv")
    assert gestures.main(inp, out) == 0
    # model class 0 is "call" (sorted order), NOT meta's first entry "palm"
    assert {r["gesture"] for r in read_csv(out)} == {"call"}


def test_gestures_confidence_filter(make_input, tmp_path, monkeypatch):
    inp, _ = make_input({"task": "gestures", "count": 2, "classes": ["palm", "like"]})
    monkeypatch.setattr(nn, "run", fake_logits([0.2] * 10))
    out = str(tmp_path / "g.csv")
    gestures.main(inp, out)
    assert {r["gesture"] for r in read_csv(out)} == {"no_gesture"}


# ------------------------------------------------------------------ teach
def _teach_input(tmp_path):
    inp = tmp_path / "in"
    for lab in ["item01", "item02"]:
        d = inp / "train" / lab
        d.mkdir(parents=True)
        for k in range(5):
            cv2.imwrite(str(d / f"{k}.jpg"), np.zeros((32, 32, 3), np.uint8))
    (inp / "img").mkdir()
    cv2.imwrite(str(inp / "img" / "qknown.jpg"), np.full((32, 32, 3), 10, np.uint8))
    cv2.imwrite(str(inp / "img" / "qunknown.jpg"), np.full((32, 32, 3), 250, np.uint8))
    json.dump({"task": "teach", "count": 2, "objects": 2, "labels": ["item01", "item02"]},
              open(inp / "meta.json", "w"))
    return str(inp)


def test_teach_known_and_unknown(tmp_path, monkeypatch):
    inp = _teach_input(tmp_path)

    def _run(name, feeds, threads=1):
        x = feeds["input"]
        out = []
        for im in x:
            out.append([1.0, 0.0, 0.0] if im.mean() < 0 else [0.0, 1.0, 0.0])
        return [np.array(out, np.float32)]
    monkeypatch.setattr(nn, "run", _run)
    out = str(tmp_path / "t.csv")
    assert teach.main(inp, out) == 0
    rows = {r["id"]: r["label"] for r in read_csv(out)}
    assert rows["qknown"] in ("item01", "item02")
    assert rows["qunknown"] == "unknown"


# ------------------------------------------------------------------ pose
def test_pose_nms_keeps_distinct_people(make_input, tmp_path, monkeypatch):
    images = [{"id": 7, "file_name": "id00.jpg", "width": 40, "height": 40}]
    inp, _ = make_input({"task": "pose", "count": 1}, n_imgs=1,
                        extra={"images.json": json.dumps(images)})
    def make_pred(centers):
        p = np.zeros((1, 56, 8400), np.float32)
        for j, cx in enumerate(centers):     # two overlapping detections + one far away
            p[0, 0:4, j] = [cx, 320, 50, 100]
            p[0, 4, j] = 0.9 - 0.05 * j
            p[0, 5:, j] = np.tile([cx, 300.0, 0.9], 17)
        return p

    # second call is the flipped pass: mirrored centers in the 640 letterbox
    # (40px image, scale 16: cx_px -> (39 - cx_px) * 16 in flipped px * 16)
    preds = [make_pred([100, 105, 500]), make_pred([524, 519, 124])]
    state = {"i": 0}

    def fake_run(name, feeds, threads=1):
        p = preds[min(state["i"], 1)]
        state["i"] += 1
        return [p]

    monkeypatch.setattr(nn, "run", fake_run)
    out = str(tmp_path / "pose.json")
    pose.main(inp, out)
    assert len(json.load(open(out))) == 2


def test_pose_task(make_input, tmp_path, monkeypatch):
    images = [{"id": 7, "file_name": "id00.jpg", "width": 40, "height": 40}]
    inp, _ = make_input({"task": "pose", "count": 1}, n_imgs=1,
                        extra={"images.json": json.dumps(images)})
    def make_pred(kx):
        p = np.zeros((1, 56, 8400), np.float32)
        p[0, 0:4, 0] = [320, 320, 100, 200]     # cx cy w h in letterboxed 640 input
        p[0, 4, 0] = 0.9
        p[0, 5:, 0] = np.tile([kx, 100.0, 0.9], 17)
        return p

    # flipped pass: keypoint at letterbox x=524 mirrors to the same person
    # (40px image: (39 - 100/16) * 16 = 524)
    preds = [make_pred(100.0), make_pred(524.0)]
    state = {"i": 0}

    def fake_run(name, feeds, threads=1):
        p = preds[min(state["i"], 1)]
        state["i"] += 1
        return [p]

    monkeypatch.setattr(nn, "run", fake_run)
    out = str(tmp_path / "pose.json")
    assert pose.main(inp, out) == 0
    res = json.load(open(out))
    assert len(res) == 1
    r = res[0]
    assert r["image_id"] == 7 and r["category_id"] == 1 and r["score"] == pytest.approx(0.9)
    assert len(r["keypoints"]) == 51
    # 40x40 image letterboxed to 640: scale 16, keypoint (100,100) -> (6.25, 6.25)
    assert r["keypoints"][0] == pytest.approx(6.25, abs=0.01)
    assert r["keypoints"][1] == pytest.approx(6.25, abs=0.01)


# ------------------------------------------------------------------ lips
def test_lips_task(tmp_path, monkeypatch):
    inp = tmp_path / "in"
    (inp / "clips").mkdir(parents=True)
    (inp / "clips" / "c1.mp4").write_bytes(b"")
    json.dump({"task": "lips", "count": 1}, open(inp / "meta.json", "w"))
    models = tmp_path / "models"
    models.mkdir()
    vocab = [["bin", "set"], ["red"], ["in"], ["a"], ["one"], ["again"]]
    json.dump(vocab, open(models / "lips_vocab.json", "w"))
    monkeypatch.setattr(nn, "MODELS", str(models))

    class Cap:
        def __init__(self, p):
            self.i = 0

        def read(self):
            if self.i >= 30:
                return False, None
            self.i += 1
            return True, np.zeros((480, 640, 3), np.uint8)

        def release(self):
            pass
    monkeypatch.setattr(lips.cv2, "VideoCapture", Cap)

    def _run(name, feeds, threads=1):
        out = []
        for k, n in enumerate([2, 1, 1, 1, 1, 1]):
            z = np.zeros((1, n), np.float32)
            z[0, 0] = 5.0
            out.append(z)
        return out
    monkeypatch.setattr(nn, "run", _run)
    out = str(tmp_path / "lips.csv")
    assert lips.main(inp, out) == 0
    rows = read_csv(out)
    assert rows[0]["id"] == "c1"
    assert rows[0]["text"] == "bin red in a one again"


# ------------------------------------------------------------------ asd
def test_asd_task(make_input, tmp_path, monkeypatch):
    faces = "clip_id,t_s,face_id,x1,y1,x2,y2,face_px\nc,0.00,c:aa,100,100,200,200,100\nc,0.20,c:aa,100,100,200,200,100\n"
    inp, _ = make_input({"task": "asd", "clips": {"c": {"duration_s": 24.0, "fps": 25.0}},
                         "duration_s": 24.0, "decisions_per_s": 5},
                        n_imgs=0, extra={"faces.csv": faces})

    def _extract(clip, info, rows, clips_dir):
        n = len(rows)
        return (np.zeros((n, 5, 48, 48), np.uint8), np.zeros((n, 64, 64), np.uint8),
                np.zeros((n, 40, 60), np.float16), np.array([[r["t"], 0, 50.0] for r in rows], np.float64),
                np.array([r["face"] for r in rows]))
    monkeypatch.setattr(asd.asd_proc, "extract_clip", _extract)
    monkeypatch.setattr(nn, "run", lambda name, feeds, threads=1: [np.array([[3.0], [-3.0]], np.float32)])
    out = str(tmp_path / "asd.csv")
    assert asd.main(inp, out, "av") == 0
    rows = read_csv(out)
    assert len(rows) == 2
    assert rows[0]["clip_id"] == "c" and rows[0]["face_id"] == "c:aa" and rows[0]["t_s"] == "0.00"
    assert [r["speaking"] for r in rows] == ["1", "0"]
    assert 0 <= float(rows[0]["score"]) <= 1


def test_asd_video_only_variant(make_input, tmp_path, monkeypatch):
    """Variant v must not feed audio to the model."""
    faces = "clip_id,t_s,face_id,x1,y1,x2,y2,face_px\nc,0.00,c:aa,100,100,200,200,100\n"
    inp, _ = make_input({"task": "asd", "clips": {"c": {"duration_s": 24.0, "fps": 25.0}},
                         "duration_s": 24.0, "decisions_per_s": 5}, n_imgs=0, extra={"faces.csv": faces})

    def _extract(clip, info, rows, clips_dir):
        n = len(rows)
        return (np.zeros((n, 5, 48, 48), np.uint8), np.zeros((n, 64, 64), np.uint8),
                np.zeros((n, 40, 60), np.float16), np.array([[r["t"], 0, 50.0] for r in rows], np.float64),
                np.array([r["face"] for r in rows]))
    monkeypatch.setattr(asd.asd_proc, "extract_clip", _extract)
    seen = []

    def _run(name, feeds, threads=1):
        seen.append((name, sorted(feeds)))
        return [np.array([[3.0]], np.float32)]
    monkeypatch.setattr(nn, "run", _run)
    out = str(tmp_path / "v.csv")
    assert asd.main(inp, out, "v") == 0
    assert seen[0][0] == "asd_v.onnx"
    assert seen[0][1] == ["face", "mouth"]
