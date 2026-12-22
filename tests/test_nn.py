import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from chattylib import nn


def test_softmax_sums_to_one():
    z = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], np.float32)
    p = nn.softmax(z)
    assert np.allclose(p.sum(1), 1.0)
    assert np.allclose(p[1], 1 / 3)


def test_softmax_large_values_stable():
    p = nn.softmax(np.array([[1000.0, 1001.0]], np.float32))
    assert np.isfinite(p).all() and np.isclose(p.sum(), 1.0)


def test_letterbox_square_input():
    img = np.zeros((480, 640, 3), np.uint8)
    out, s, x0, y0 = nn.letterbox(img, 320, 320)
    assert out.shape == (320, 320, 3)
    assert s == pytest.approx(0.5)
    assert (x0, y0) == (0, 40)


def test_letterbox_tall_input():
    img = np.zeros((640, 320, 3), np.uint8)
    out, s, x0, y0 = nn.letterbox(img, 320, 320)
    assert s == pytest.approx(0.5)
    assert (x0, y0) == (80, 0)


def _add_model(path):
    node = helper.make_node("Add", ["a", "b"], ["c"])
    graph = helper.make_graph(
        [node], "g",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [None]),
         helper.make_tensor_value_info("b", TensorProto.FLOAT, [None])],
        [helper.make_tensor_value_info("c", TensorProto.FLOAT, [None])])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(m, path)


def test_run_executes_onnx(tmp_path, monkeypatch):
    _add_model(str(tmp_path / "add.onnx"))
    monkeypatch.setattr(nn, "MODELS", str(tmp_path))
    out = nn.run("add.onnx", {"a": np.array([1, 2], np.float32), "b": np.array([3, 4], np.float32)})
    assert np.allclose(out[0], [4, 6])


def test_model_path(monkeypatch, tmp_path):
    monkeypatch.setattr(nn, "MODELS", str(tmp_path))
    assert nn.model_path("x.onnx") == str(tmp_path / "x.onnx")
