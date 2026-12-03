"""A file cache shared by parallel builds: readers load it at the same time, one writer builds it.

    from worldkit import cachelock
    value = cachelock.load_or_build(path, load=lambda p: ..., build=lambda tmp: ...)

load(path) runs under a SHARED lock (any number of builds read the cached file together); build(tmp) runs under an
EXCLUSIVE lock when the file is missing and must write `tmp` (a sibling of path with the same extension), which is
renamed over `path` only once complete, so a reader never sees half a file. After waiting for the exclusive lock the
file is checked again: when another build wrote it meanwhile, it is loaded instead of built twice.
(2026-12-03: the agent library was read under an exclusive lock and parallel builds queued 423 s behind each
other's 2-minute load.) Pure Python (fcntl): no Blender needed.
"""
import fcntl
import os


def tmp_path(path):
    """Where build() writes: same folder and extension (Blender picks the format from it), never `path` itself."""
    root, ext = os.path.splitext(path)
    return f"{root}.tmp{ext}"


def load_or_build(path, load, build):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".lock", "a+") as lk:
        try:
            fcntl.flock(lk, fcntl.LOCK_SH)
            if os.path.exists(path):
                return load(path)
            fcntl.flock(lk, fcntl.LOCK_UN)
            fcntl.flock(lk, fcntl.LOCK_EX)
            if os.path.exists(path):                      # another build wrote it while we waited
                return load(path)
            tmp = tmp_path(path)
            result = build(tmp)
            if os.path.exists(tmp):
                os.replace(tmp, path)
            return result
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
