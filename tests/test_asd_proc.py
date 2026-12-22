import wave

import cv2
import numpy as np

from chattylib import asd_proc


def test_mel_filterbank_shape_and_nonnegative():
    fb = asd_proc.mel_filterbank()
    assert fb.shape == (asd_proc.MEL_BINS, 512 // 2 + 1)
    assert (fb >= 0).all()
    assert fb.sum() > 0


def test_logmel_sine():
    sr = 16000
    t = np.arange(sr) / sr
    x = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    m = asd_proc.logmel(x)
    assert m.shape[1] == asd_proc.MEL_BINS
    assert m.shape[0] == 1 + (len(x) - asd_proc.WIN) // asd_proc.HOP
    assert np.isfinite(m).all()


def test_logmel_short_input_is_padded():
    m = asd_proc.logmel(np.zeros(10, np.float32))
    assert m.shape == (1, asd_proc.MEL_BINS)


def test_mel_window_shapes_and_padding():
    mel = np.ones((500, asd_proc.MEL_BINS), np.float32)
    w = asd_proc.mel_window(mel, 0.0)
    assert w.shape == (asd_proc.MEL_BINS, asd_proc.MEL_FRAMES)
    assert np.isfinite(w).all()
    w2 = asd_proc.mel_window(mel, 3.0)
    assert np.allclose(w2, 1.0)


def test_crop_pad_inside_and_outside():
    img = np.full((100, 100, 3), 200, np.uint8)
    c = asd_proc.crop_pad(img, 10, 10, 90, 90, 48)
    assert c.shape == (48, 48) and c.mean() > 190
    z = asd_proc.crop_pad(img, 200, 200, 300, 300, 48)
    assert z.shape == (48, 48) and z.max() == 0


def test_read_wav(tmp_path):
    p = tmp_path / "a.wav"
    x = (np.sin(np.arange(1600) / 10) * 10000).astype(np.int16)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(x.tobytes())
    y, sr = asd_proc.read_wav(str(p))
    assert sr == 16000 and len(y) == 1600
    assert -1 <= y.min() and y.max() <= 1


def test_read_wav_stereo(tmp_path):
    p = tmp_path / "s.wav"
    x = np.zeros((800, 2), np.int16)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(x.tobytes())
    y, sr = asd_proc.read_wav(str(p))
    assert sr == 16000 and len(y) == 800


class FakeCap:
    def __init__(self, n=10):
        self.i, self.n = 0, n

    def read(self):
        if self.i >= self.n:
            return False, None
        self.i += 1
        return True, np.full((480, 640, 3), 100, np.uint8)

    def release(self):
        pass


def test_extract_clip_shapes_and_causality(tmp_path, monkeypatch):
    monkeypatch.setattr(asd_proc.cv2, "VideoCapture", lambda p: FakeCap())
    p = tmp_path / "c.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(16000 * 2, np.int16).tobytes())
    rows = [{"t": 0.0, "face": "f1", "speaking": 0, "face_px": 50.0, "x1": 100, "y1": 100, "x2": 200, "y2": 200},
            {"t": 0.2, "face": "f1", "speaking": 1, "face_px": 50.0, "x1": 100, "y1": 100, "x2": 200, "y2": 200}]
    mouth, face, mel, keys, faces = asd_proc.extract_clip("c", {"fps": 25}, rows, str(tmp_path))
    assert mouth.shape == (2, asd_proc.N_MOUTH, asd_proc.MOUTH, asd_proc.MOUTH)
    assert face.shape == (2, asd_proc.FACE, asd_proc.FACE)
    assert mel.shape == (2, asd_proc.MEL_BINS, asd_proc.MEL_FRAMES)
    assert list(faces) == ["f1", "f1"]
    assert list(keys[:, 1]) == [0, 1]
