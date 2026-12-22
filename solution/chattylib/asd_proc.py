"""Causal ASD feature extraction shared by training and the container.

Everything for a row at time t is taken from frames <= t and audio <= t.
"""
import wave

import cv2
import numpy as np

MOUTH = 48
FACE = 64
N_MOUTH = 5
STEP_S = 0.08
MEL_BINS = 40
MEL_FRAMES = 60
HOP = 160          # 10 ms at 16 kHz
WIN = 400


def read_wav(path):
    """16-bit PCM mono/stereo wav -> float32 mono in [-1, 1]."""
    with wave.open(path, "rb") as w:
        sr, nch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128.0
    elif sw == 4:
        x = np.frombuffer(raw, np.int32).astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(f"unsupported sample width {sw}")
    if nch > 1:
        x = x.reshape(-1, nch).mean(1)
    return x, sr


def mel_filterbank(sr=16000, n_fft=512, n_mels=MEL_BINS):
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700.0)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595.0) - 1)

    mels = np.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), np.float32)
    for m in range(1, n_mels + 1):
        lo, ce, hi = bins[m - 1], bins[m], bins[m + 1]
        for k in range(lo, ce):
            fb[m - 1, k] = (k - lo) / max(1, ce - lo)
        for k in range(ce, hi):
            fb[m - 1, k] = (hi - k) / max(1, hi - ce)
    return fb


_FB = mel_filterbank()
_HANN = np.hanning(WIN).astype(np.float32)


def logmel(wav):
    """wav: float32 mono 16k -> (n_frames, MEL_BINS) log-mel at 10 ms hop."""
    if len(wav) < WIN:
        wav = np.pad(wav, (0, WIN - len(wav)))
    n = 1 + (len(wav) - WIN) // HOP
    out = np.empty((n, MEL_BINS), np.float32)
    for i in range(n):
        seg = wav[i * HOP:i * HOP + WIN] * _HANN
        sp = np.abs(np.fft.rfft(seg, 512)) ** 2
        out[i] = np.log(np.maximum(_FB @ sp, 1e-10))
    return out


def crop_pad(img, x1, y1, x2, y2, size):
    h, w = img.shape[:2]
    x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
    x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return np.zeros((size, size), np.uint8)
    c = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)


def mel_window(mel, t):
    """60 frames of log-mel ending at time t (seconds)."""
    end = int(round(t * 100))
    seg = mel[max(0, end - MEL_FRAMES):end]
    if len(seg) < MEL_FRAMES:
        if len(seg) == 0:
            seg = np.zeros((MEL_FRAMES, MEL_BINS), np.float32)
        else:
            seg = np.pad(seg, ((MEL_FRAMES - len(seg), 0), (0, 0)), mode="edge")
    return seg.T


def extract_clip(clip, info, rows, clips_dir):
    """rows: dicts with t, face, speaking, face_px, x1..y2 sorted by t.

    Returns mouth (N,5,48,48) uint8, face (N,64,64) uint8, mel (N,40,60) float16,
    keys (N,3) float [t, speaking, face_px], faces (N,) str.
    """
    fps = float(info.get("fps") or 25.0)
    wav_path = clips_dir + "/" + clip + ".wav"
    has_audio = wave is not None and __import__("os").path.exists(wav_path)
    mel = None
    if has_audio:
        wav, sr = read_wav(wav_path)
        if sr != 16000:
            raise RuntimeError(f"unexpected sr {sr}")
        mel = logmel(wav)
    cap = cv2.VideoCapture(clips_dir + "/" + clip + ".mp4")
    order = sorted(range(len(rows)), key=lambda i: rows[i]["t"])
    mouth = np.zeros((len(rows), N_MOUTH, MOUTH, MOUTH), np.uint8)
    face = np.zeros((len(rows), FACE, FACE), np.uint8)
    mel_out = np.zeros((len(rows), MEL_BINS, MEL_FRAMES), np.float16)
    frame_no = -1
    hist = []
    step_frames = max(1, int(round(STEP_S * fps)))
    for oi in order:
        r = rows[oi]
        fi = int(round(r["t"] * fps))
        while frame_no < fi:
            ok, fr = cap.read()
            if not ok:
                break
            frame_no += 1
            hist.append(fr)
            if len(hist) > 64:
                hist.pop(0)
        if not hist:
            continue
        cur = hist[-1]
        x1, y1, x2, y2 = r["x1"], r["y1"], r["x2"], r["y2"]
        w, h = x2 - x1, y2 - y1
        face[oi] = crop_pad(cur, x1 - 0.1 * w, y1 - 0.1 * h, x2 + 0.1 * w, y2 + 0.1 * h, FACE)
        first = frame_no - len(hist) + 1
        for k in range(N_MOUTH):
            want = max(fi - (N_MOUTH - 1 - k) * step_frames, first)
            fr = hist[want - first]
            mouth[oi, k] = crop_pad(fr, x1 + 0.15 * w, y1 + 0.5 * h, x2 - 0.15 * w, y2 + 0.08 * h, MOUTH)
        if mel is not None:
            mel_out[oi] = mel_window(mel, fi / fps).astype(np.float16)
    cap.release()
    keys = np.array([[r["t"], r["speaking"], r["face_px"]] for r in rows], np.float64)
    faces = np.array([r["face"] for r in rows])
    return mouth, face, mel_out, keys, faces
