import csv
import json

import cv2
import numpy as np

from chattylib import nn
from tasks import notebook

CHARS = "0123456789+-*:="


def _char_logits(text, ncls=16):
    seq = []
    for ch in text:
        seq += [CHARS.index(ch) + 1, 0]
    z = np.zeros((1, len(seq), ncls), np.float32)
    for t, k in enumerate(seq):
        z[0, t, k] = 10.0
    return [z]


def _make_sheet(tmp_path, n_lines=3, ys=None):
    inp = tmp_path / "in"
    (inp / "img").mkdir(parents=True)
    img = np.full((480, 640, 3), 250, np.uint8)
    for y in (ys or [100, 200, 300])[:n_lines]:
        cv2.putText(img, "1+2=3", (60, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 60, 20), 2)
    cv2.imwrite(str(inp / "img" / "s1.jpg"), img)
    json.dump({"task": "notebook", "count": 1, "lines": n_lines}, open(inp / "meta.json", "w"))
    return str(inp)


def test_notebook_reads_lines(tmp_path, monkeypatch):
    inp = _make_sheet(tmp_path)
    monkeypatch.setattr(nn, "run", lambda name, feeds, threads=1: _char_logits("1+2=3"))
    out = str(tmp_path / "nb.csv")
    assert notebook.main(inp, out) == 0
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert [r["sheet"] for r in rows] == ["s1"] * 3
    assert [r["line"] for r in rows] == ["1", "2", "3"]
    assert all(r["text"] == "1+2=3" and r["correct"] == "1" for r in rows)


def test_notebook_flags_wrong_answer(tmp_path, monkeypatch):
    inp = _make_sheet(tmp_path, n_lines=1)
    monkeypatch.setattr(nn, "run", lambda name, feeds, threads=1: _char_logits("1+2=4"))
    out = str(tmp_path / "nb.csv")
    notebook.main(inp, out)
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["text"] == "1+2=4" and rows[0]["correct"] == "0"


def test_notebook_merges_fragments(tmp_path, monkeypatch):
    """A band without '=' is merged with the next one and re-read."""
    inp = _make_sheet(tmp_path, n_lines=2, ys=[100, 130])
    calls = []

    def _run(name, feeds, threads=1):
        calls.append(1)
        return _char_logits("12" if len(calls) % 3 != 0 else "12+3=15")

    monkeypatch.setattr(nn, "run", _run)
    out = str(tmp_path / "nb.csv")
    notebook.main(inp, out)
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["text"] == "12+3=15" and rows[0]["correct"] == "1"
