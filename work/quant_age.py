"""Static INT8 quantization of age.onnx calibrated on dev images; timing on 1 core."""
import csv
import os
import time

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.calibrate import CalibrationDataReader

DATA = "/data_local/chatty-cv-test"
SIZE = 112
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def batch(paths):
    x = []
    for p in paths:
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if im is None:
            im = np.zeros((SIZE, SIZE, 3), np.uint8)
        im = cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
        x.append(((im - MEAN) / STD).transpose(2, 0, 1))
    return np.stack(x)


def paths(split, n):
    d = os.path.join(DATA, "data", "age", split)
    rows = list(csv.DictReader(open(os.path.join(d, "labels.csv"), encoding="utf-8")))
    return [os.path.join(d, "input", "img", r["id"] + ".jpg") for r in rows[:n]]


class Reader(CalibrationDataReader):
    def __init__(self, ps, bs=32):
        self.ps, self.bs, self.i = ps, bs, 0

    def get_next(self):
        if self.i >= len(self.ps):
            return None
        chunk = self.ps[self.i:self.i + self.bs]
        self.i += self.bs
        return {"input": batch(chunk)}


def timeit(model, ps, bs):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(model, sess_options=so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    t0 = time.time()
    for i in range(0, len(ps), bs):
        sess.run(None, {iname: batch(ps[i:i + bs])})
    dt = time.time() - t0
    # preprocess excluded approx by timing only run in second pass below is not done;
    # batch() time included for both models equally
    print(f"{os.path.basename(model)} bs={bs} n={len(ps)} {dt:.1f}s {dt/len(ps)*1000:.1f}ms/img")
    return dt


if __name__ == "__main__":
    test_ps = paths("test", 256)
    for bs in (64, 16, 8, 4):
        timeit("/w/solution/chattylib/models/age.onnx", test_ps, bs)
    quantize_static("/w/solution/chattylib/models/age.onnx", "/w/work/age_q8.onnx",
                    Reader(paths("dev", 1024)),
                    quant_format=QuantFormat.QOperator, activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QUInt8)
    print("quantized; size", os.path.getsize("/w/work/age_q8.onnx"))
    for bs in (16, 8, 4):
        timeit("/w/work/age_q8.onnx", test_ps, bs)
