import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "solution"))


@pytest.fixture
def make_input(tmp_path):
    """Build a minimal /in directory with img files, a meta.json and optional files."""
    def _make(meta, n_imgs=3, size=(40, 40), value=0, extra=None):
        inp = tmp_path / "in"
        (inp / "img").mkdir(parents=True, exist_ok=True)
        ids = []
        for i in range(n_imgs):
            iid = f"id{i:02d}"
            cv2.imwrite(str(inp / "img" / f"{iid}.jpg"), np.full((size[1], size[0], 3), value, np.uint8))
            ids.append(iid)
        import json
        with open(inp / "meta.json", "w") as f:
            json.dump(meta, f)
        for name, content in (extra or {}).items():
            p = inp / name
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                p.write_bytes(content)
            else:
                p.write_text(content)
        return str(inp), ids
    return _make
