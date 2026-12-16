"""Runs the browser-side interpolation tests (tests/web/interp.test.mjs) under Node, if present."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_interp_js():
    r = subprocess.run(
        ["node", str(ROOT / "tests/web/interp.test.mjs")], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout + r.stderr
