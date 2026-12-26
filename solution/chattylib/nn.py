"""Tiny ONNX inference helper shared by the tasks."""
import os

import cv2
import numpy as np
import onnxruntime as ort

# The checker runs each task with a 1-CPU quota; OpenCV's own thread pool
# would spin inside that quota and slow the per-image resize/preprocess down.
cv2.setNumThreads(1)

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

_SESSIONS = {}


def model_path(name):
    return os.path.join(MODELS, name)


def session(name, threads=1):
    key = (name, threads)
    if key not in _SESSIONS:
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["CPUExecutionProvider"]
        if os.environ.get("CHATTY_GPU"):      # local evaluation only; the image never sets this
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        _SESSIONS[key] = ort.InferenceSession(model_path(name), sess_options=so, providers=providers)
    return _SESSIONS[key]


def run(name, feeds, threads=1):
    s = session(name, threads)
    return s.run(None, feeds)


def softmax(z):
    z = np.asarray(z, np.float32)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def letterbox(img, w, h):
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = int(round(iw * s)), int(round(ih * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((h, w) + img.shape[2:], img.dtype)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out, s, x0, y0
