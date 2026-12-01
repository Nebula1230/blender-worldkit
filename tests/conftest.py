import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def registry():
    from worldkit import registry as R
    R.load_plugins(kits="all")
    return R


@pytest.fixture
def spec_file(tmp_path):
    """Write a spec (and optional extra files) into tmp_path; returns its path."""
    def write(text, name="video.yaml", **files):
        for fn, body in files.items():
            (tmp_path / fn.replace("__", ".")).write_text(body)
        p = tmp_path / name
        p.write_text(text)
        return str(p)
    return write
