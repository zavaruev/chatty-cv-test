import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "solution", "run")


def run(*args):
    return subprocess.run([sys.executable, RUN, *args], capture_output=True, text=True)


def test_usage_without_args():
    p = run()
    assert p.returncode == 2
    assert "usage" in p.stderr


def test_unknown_task_exits_3():
    p = run("bogus", "/in", "/out")
    assert p.returncode == 3


@pytest.mark.parametrize("name", ["asd", "age", "mood", "gestures", "teach", "pose", "lips", "notebook"])
def test_task_modules_expose_main(name):
    mod = __import__(f"tasks.{name}", fromlist=["main"])
    assert callable(mod.main)
