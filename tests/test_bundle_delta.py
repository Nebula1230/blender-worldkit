"""make_bundle delta uploads: the GPU machine's index -> a tarball with only what it lacks or has stale."""
import json
import os
import subprocess
import sys
import tarfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MB = os.path.join(REPO, "scripts", "make_bundle.py")


def _run(*a, cwd=None):
    return subprocess.run([sys.executable, MB, *a], capture_output=True, text=True, cwd=cwd, check=True).stdout


def _names(tgz):
    with tarfile.open(tgz) as tf:
        return sorted(m.name for m in tf.getmembers() if m.isfile())


def test_delta_ships_only_new_and_changed(tmp_path):
    src = tmp_path / "src"
    (src / "proj" / "assets").mkdir(parents=True)
    (src / "proj" / "a.py").write_text("print(1)")
    (src / "proj" / "assets" / "big.bin").write_bytes(os.urandom(3 << 20))
    (src / "proj" / "assets" / "same.txt").write_text("same")
    man = src / "proj" / "job.json"
    man.write_text(json.dumps({"bundle": {"root": "..", "prefix": "proj", "out": "out/b.tar.gz",
                                          "files": ["proj/*.py", "proj/job.json"], "dirs": ["proj/assets"]}}))
    _run(str(man))
    full = src / "out" / "b.tar.gz"
    assert os.path.exists(str(full) + ".index.json")
    # the GPU machine unpacks the full bundle, then the project changes here
    gpu = tmp_path / "gpu"
    gpu.mkdir()
    with tarfile.open(full) as tf:
        tf.extractall(gpu)
    (src / "proj" / "a.py").write_text("print(2)")
    with open(src / "proj" / "assets" / "big.bin", "r+b") as fh:       # a change in the middle of a big file
        fh.seek(-10, os.SEEK_END)
        fh.write(b"0123456789")
    (src / "proj" / "assets" / "new.txt").write_text("new")
    have = tmp_path / "have.json"
    have.write_text(_run("--index", str(gpu)))
    out = _run(str(man), "--have", str(have))
    delta = src / "out" / "b_delta.tar.gz"
    assert "only what have.json lacks" in out
    assert _names(delta) == ["proj/a.py", "proj/assets/big.bin", "proj/assets/new.txt"]
    # --delta: against the last full bundle built here (same result, no round trip)
    _run(str(man), "--delta")
    assert _names(delta) == ["proj/a.py", "proj/assets/big.bin", "proj/assets/new.txt"]
    # nothing changed since the GPU machine's copy: nothing to upload
    with tarfile.open(delta) as tf:
        tf.extractall(gpu)
    have.write_text(_run("--index", str(gpu)))
    assert "nothing to upload" in _run(str(man), "--have", str(have))
