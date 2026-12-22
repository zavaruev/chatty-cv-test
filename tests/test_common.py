import csv
import json
import os

from chattylib import common


def test_image_id():
    assert common.image_id("abc.jpg") == "abc"
    assert common.image_id("a.b.png") == "a.b"
    assert common.image_id("noext") == "noext"


def test_list_images_filters_and_sorts(tmp_path):
    d = tmp_path / "img"
    d.mkdir()
    for n in ["b.jpg", "a.png", "c.txt", "d.JPEG", "e.json"]:
        (d / n).write_bytes(b"")
    assert common.list_images(str(tmp_path)) == ["a.png", "b.jpg", "d.JPEG"]


def test_read_meta(tmp_path):
    with open(tmp_path / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"task": "age", "count": 2}, f)
    assert common.read_meta(str(tmp_path))["task"] == "age"


def test_write_csv_creates_dirs_and_rows(tmp_path):
    p = tmp_path / "sub" / "out.csv"
    common.write_csv(str(p), ["a", "b"], [[1, 2], [3, 4]])
    rows = list(csv.reader(open(p, encoding="utf-8")))
    assert rows == [["a", "b"], ["1", "2"], ["3", "4"]]
    assert not os.path.exists(str(p) + ".tmp")


def test_write_csv_overwrites(tmp_path):
    p = tmp_path / "o.csv"
    common.write_csv(str(p), ["x"], [[1]])
    common.write_csv(str(p), ["x"], [[2]])
    assert list(csv.reader(open(p)))[1] == ["2"]


def test_read_image_missing_raises(tmp_path):
    try:
        common.read_image(str(tmp_path / "nope.jpg"))
    except RuntimeError as e:
        assert "cannot read" in str(e)
    else:
        raise AssertionError("expected RuntimeError")
