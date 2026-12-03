"""worldkit.cachelock: parallel builds read a cache together and build it once (2026-12-03: an exclusive lock for
reading queued the preview's builds 423 s behind each other)."""
import multiprocessing as mp
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from worldkit import cachelock  # noqa: E402


def _reader(path, hold, q):
    def load(p):
        t0 = time.time()
        time.sleep(hold)
        return (t0, time.time(), open(p).read())
    q.put(cachelock.load_or_build(path, load, lambda tmp: None))


def _builder(path, log, q):
    def load(p):
        return ("loaded", open(p).read())

    def build(tmp):
        with open(log, "a") as fh:
            fh.write("build\n")
        time.sleep(0.4)
        assert not os.path.exists(path)                  # nobody sees the file before it is complete
        with open(tmp, "w") as fh:
            fh.write("lib")
        return ("built", "lib")
    q.put(cachelock.load_or_build(path, load, build))


def test_readers_load_at_the_same_time(tmp_path):
    path = str(tmp_path / "lib.blend")
    with open(path, "w") as fh:
        fh.write("lib")
    q = mp.Queue()
    ps = [mp.Process(target=_reader, args=(path, 0.6, q)) for _ in range(3)]
    t0 = time.time()
    for p in ps:
        p.start()
    for p in ps:
        p.join(10)
    spans = [q.get(timeout=5) for _ in ps]
    assert all(s[2] == "lib" for s in spans)
    assert time.time() - t0 < 1.6                      # 3 x 0.6 s one after the other would be 1.8 s +
    starts, ends = [s[0] for s in spans], [s[1] for s in spans]
    assert max(starts) < min(ends)                     # all three loads overlapped


def test_a_missing_cache_is_built_once_and_the_others_load_it(tmp_path):
    path = str(tmp_path / "lib.blend")
    log = str(tmp_path / "builds.log")
    q = mp.Queue()
    ps = [mp.Process(target=_builder, args=(path, log, q)) for _ in range(4)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(15)
    res = [q.get(timeout=5) for _ in ps]
    assert open(log).read().count("build") == 1
    assert sorted(r[0] for r in res) == ["built", "loaded", "loaded", "loaded"]
    assert open(path).read() == "lib"
    assert not os.path.exists(cachelock.tmp_path(path))


def test_tmp_path_keeps_the_extension(tmp_path):
    assert cachelock.tmp_path("/a/agents_v10.blend") == "/a/agents_v10.tmp.blend"
