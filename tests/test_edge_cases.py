"""Edge-case tests for the remaining branches of the solution code."""
import csv
import json
import os
import wave

import cv2
import numpy as np
import pytest

from chattylib import asd_proc, nn, notebook_proc
from tasks import age, gestures, lips, mood, notebook, pose, teach

ROW = {"t": 0.0, "face": "f1", "speaking": 0, "face_px": 50.0, "x1": 100, "y1": 100, "x2": 200, "y2": 200}


def write_wav(path, data, sr=16000, nch=1, sw=2):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(nch)
        w.setsampwidth(sw)
        w.setframerate(sr)
        w.writeframes(data)


class FramesCap:
    def __init__(self, n):
        self.i, self.n = 0, n

    def read(self):
        if self.i >= self.n:
            return False, None
        self.i += 1
        return True, np.full((480, 640, 3), 90, np.uint8)

    def release(self):
        pass


# ---------------------------------------------------------------- asd_proc
def test_read_wav_8bit(tmp_path):
    p = tmp_path / "a.wav"
    write_wav(p, np.array([0, 128, 255], np.uint8).tobytes(), sw=1)
    y, sr = asd_proc.read_wav(str(p))
    assert sr == 16000 and len(y) == 3
    assert y.min() >= -1 and y.max() <= 1


def test_read_wav_32bit(tmp_path):
    p = tmp_path / "a.wav"
    write_wav(p, np.array([0, 2 ** 30, -(2 ** 30)], np.int32).tobytes(), sw=4)
    y, _ = asd_proc.read_wav(str(p))
    assert np.allclose(y[:2], [0.0, 0.5], atol=1e-3)


def test_read_wav_unsupported_width(tmp_path):
    p = tmp_path / "a.wav"
    write_wav(p, b"\x00\x00\x00", sw=3)
    with pytest.raises(RuntimeError):
        asd_proc.read_wav(str(p))


def test_extract_clip_empty_video(tmp_path, monkeypatch):
    monkeypatch.setattr(asd_proc.cv2, "VideoCapture", lambda p: FramesCap(0))
    mouth, face, mel, keys, faces = asd_proc.extract_clip("c", {"fps": 25}, [dict(ROW)], str(tmp_path))
    assert mouth.shape[0] == 1
    assert mouth.max() == 0 and face.max() == 0


def test_extract_clip_long_history(tmp_path, monkeypatch):
    monkeypatch.setattr(asd_proc.cv2, "VideoCapture", lambda p: FramesCap(100))
    r = dict(ROW)
    r["t"] = 3.0
    mouth, face, _, _, _ = asd_proc.extract_clip("c", {"fps": 25}, [r], str(tmp_path))
    assert mouth.shape == (1, asd_proc.N_MOUTH, 48, 48)
    assert mouth.max() > 0


def test_extract_clip_wrong_sample_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(asd_proc.cv2, "VideoCapture", lambda p: FramesCap(5))
    write_wav(tmp_path / "c.wav", np.zeros(800, np.int16).tobytes(), sr=8000)
    with pytest.raises(RuntimeError):
        asd_proc.extract_clip("c", {"fps": 25}, [dict(ROW)], str(tmp_path))


# ---------------------------------------------------------------- nn
def test_session_offers_cuda_when_requested(monkeypatch):
    seen = {}

    class FakeSess:
        def __init__(self, path, sess_options=None, providers=None):
            seen["providers"] = providers

    monkeypatch.setattr(nn.ort, "InferenceSession", FakeSess)
    monkeypatch.setenv("CHATTY_GPU", "1")
    nn.session("edge_case_unique_model.onnx", threads=1)
    assert seen["providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]


# ---------------------------------------------------------------- notebook_proc
def test_ink_mask_drops_tiny_specks():
    img = np.full((100, 100, 3), 250, np.uint8)
    img[50, 50] = (10, 10, 10)           # single dark pixel
    m = notebook_proc.ink_mask(img)
    assert m.sum() == 0


def test_segment_lines_skips_tiny_components():
    m = np.zeros((100, 100), np.uint8)
    m[50, 50] = 255                       # one pixel: filtered as a component
    assert notebook_proc.segment_lines(m) == []


def test_segment_lines_skips_single_char_clusters():
    m = np.zeros((300, 100), np.uint8)
    cv2.putText(m, "1", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 255, 3)
    cv2.putText(m, "2", (10, 260), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 255, 3)
    assert notebook_proc.segment_lines(m) == []


def test_parse_eval_exception():
    assert notebook_proc.parse_and_check("1+=2")[1] == 0


# ---------------------------------------------------------------- tasks: broken images + TTA
def _corrupt_first(inp, ids):
    open(os.path.join(inp, "img", ids[0] + ".jpg"), "wb").write(b"not an image")


@pytest.mark.parametrize("task,classes", [(age, ["child", "teen", "adult"]),
                                          (mood, ["calm", "happy", "sad", "angry"]),
                                          (gestures, ["palm"])])
def test_broken_image_is_handled(make_input, tmp_path, monkeypatch, task, classes):
    inp, ids = make_input({"task": "x", "count": 2, "classes": classes}, n_imgs=2)
    _corrupt_first(inp, ids)
    n = len(task.CLASSES)
    monkeypatch.setattr(nn, "run", lambda name, feeds, threads=1: [np.zeros((len(feeds["input"]), n), np.float32)])
    rc = task.main(inp, str(tmp_path / "o.csv"))
    assert rc == 0
    assert len(list(csv.DictReader(open(tmp_path / "o.csv")))) == 2


def test_age_tta_calls_model_twice(make_input, tmp_path, monkeypatch):
    inp, _ = make_input({"task": "age", "count": 2, "classes": ["child", "teen", "adult"]})
    calls = []
    monkeypatch.setattr(nn, "run", lambda name, feeds, threads=1: (calls.append(1) or
                                                                  [np.zeros((len(feeds["input"]), 3), np.float32)]))
    monkeypatch.setattr(age, "TTA", True)
    age.main(inp, str(tmp_path / "a.csv"))
    assert len(calls) == 2


def test_mood_tta_calls_model_twice(make_input, tmp_path, monkeypatch):
    inp, _ = make_input({"task": "mood", "count": 2, "classes": ["calm", "happy", "sad", "angry"]})
    calls = []
    monkeypatch.setattr(nn, "run", lambda name, feeds, threads=1: (calls.append(1) or
                                                                  [np.zeros((len(feeds["input"]), 4), np.float32)]))
    monkeypatch.setattr(mood, "TTA", True)
    mood.main(inp, str(tmp_path / "m.csv"))
    assert len(calls) == 2


# ---------------------------------------------------------------- teach
def test_teach_handles_broken_image_and_empty_label_dir(tmp_path, monkeypatch):
    inp = tmp_path / "in"
    for lab in ["item01", "item02"]:
        d = inp / "train" / lab
        d.mkdir(parents=True)
        for k in range(5):
            cv2.imwrite(str(d / f"{k}.jpg"), np.zeros((32, 32, 3), np.uint8))
    (inp / "train" / "item03").mkdir()                     # no shots -> skipped
    (inp / "img").mkdir()
    open(inp / "img" / "broken.jpg", "wb").write(b"nope")
    json.dump({"task": "teach", "count": 1}, open(inp / "meta.json", "w"))
    monkeypatch.setattr(nn, "run", lambda name, feeds, threads=1: [np.ones((len(feeds["input"]), 4), np.float32)])
    assert teach.main(str(inp), str(tmp_path / "t.csv")) == 0
    rows = list(csv.DictReader(open(tmp_path / "t.csv")))
    assert rows[0]["id"] == "broken"


# ---------------------------------------------------------------- lips without frames
def test_lips_empty_video(tmp_path, monkeypatch):
    inp = tmp_path / "in"
    (inp / "clips").mkdir(parents=True)
    (inp / "clips" / "c1.mp4").write_bytes(b"")
    json.dump({"task": "lips", "count": 1}, open(inp / "meta.json", "w"))
    models = tmp_path / "models"
    models.mkdir()
    json.dump([["bin"], ["red"], ["in"], ["a"], ["one"], ["again"]], open(models / "lips_vocab.json", "w"))
    monkeypatch.setattr(nn, "MODELS", str(models))
    monkeypatch.setattr(lips.cv2, "VideoCapture", lambda p: FramesCap(0))
    assert lips.main(str(inp), str(tmp_path / "l.csv")) == 0
    rows = list(csv.DictReader(open(tmp_path / "l.csv")))
    assert rows[0]["text"] == "bin red in a one again"


# ---------------------------------------------------------------- notebook without lines / short text
def test_notebook_blank_sheet(make_input, tmp_path, monkeypatch):
    inp, _ = make_input({"task": "notebook", "count": 1, "lines": 0})
    monkeypatch.setattr(nn, "run", lambda name, feeds, threads=2: [np.zeros((1, 5, 16), np.float32)])
    monkeypatch.setattr(notebook.notebook_proc, "prepare_sheet",
                        lambda img: (img, np.zeros(img.shape[:2], np.uint8), []))
    assert notebook.main(inp, str(tmp_path / "n.csv")) == 0
    assert list(csv.DictReader(open(tmp_path / "n.csv"))) == []


def test_notebook_drops_one_char_fragments(tmp_path, monkeypatch):
    inp = tmp_path / "in"
    (inp / "img").mkdir(parents=True)
    img = np.full((480, 640, 3), 250, np.uint8)
    cv2.putText(img, "1+2=3", (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 60, 20), 2)
    cv2.imwrite(str(inp / "img" / "s1.jpg"), img)
    json.dump({"task": "notebook", "count": 1}, open(inp / "meta.json", "w"))
    z = np.zeros((1, 1, 16), np.float32)
    z[0, 0, 1] = 9.0                       # single character "0"
    monkeypatch.setattr(nn, "run", lambda name, feeds, threads=2: [z])
    assert notebook.main(str(inp), str(tmp_path / "n.csv")) == 0
    assert list(csv.DictReader(open(tmp_path / "n.csv"))) == []


# ---------------------------------------------------------------- pose with no detections
def test_pose_no_detections(make_input, tmp_path, monkeypatch):
    images = [{"id": 1, "file_name": "id00.jpg", "width": 40, "height": 40}]
    inp, _ = make_input({"task": "pose", "count": 1}, n_imgs=1, extra={"images.json": json.dumps(images)})
    monkeypatch.setattr(nn, "run", lambda name, feeds, threads=2: [np.zeros((1, 56, 8400), np.float32)])
    assert pose.main(inp, str(tmp_path / "p.json")) == 0
    assert json.load(open(tmp_path / "p.json")) == []


# ---------------------------------------------------------------- notebook: empty crop
def test_read_line_empty_crop():
    img = np.zeros((10, 10, 3), np.uint8)
    assert notebook.read_line(img, 100, 110, 100, 110) == ""
