"""results.py learn: a run's measurements go back into job.json (build_min, build_ram_gb, vram_gb, noise_rung), the
only route back to the GPU machine (job outputs never return to the Studio; git does, through codecheck)."""
import io
import json
import os
import sys
import tarfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import results  # noqa: E402


def _tar(path, shots):
    files, blobs = [], {}
    for sid, d in shots.items():
        for name, data in d.items():
            files.append({"kind": "run", "path": f"{sid}/{name}", "sha1": "x"})
            blobs[f"run/{sid}/{name}"] = data.encode()
    man = {"name": "fk", "mode": "preview", "engine_commit": "e1", "project_commit": "p1", "files": files}
    with tarfile.open(path, "w") as tf:
        for name, data in [("MANIFEST.json", json.dumps(man).encode())] + list(blobs.items()):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


def test_measured_and_learned(tmp_path):
    arc = str(tmp_path / "r.tar")
    frames = "\n".join(json.dumps({"frame": f, "noise_rung": r, "noise_ladder": 2}) for f, r in ((1, 0), (2, 2), (3, 2)))
    frames += "\n" + json.dumps({"frame": 4, "noise_rung": 3})   # ladder version 1 (rungs the other way round): ignored
    _tar(arc, {
        "A": {"scene.json": json.dumps({"build_steps": {"scene": 301.0}, "build_rss_mb": 4096}),
              "workers.json": json.dumps({"peak_mb": 12000, "failed": [], "missing": []}),
              "queue/frames.jsonl": frames},
        "B": {"scene.json": json.dumps({"build_s": 90.0}),
              "workers.json": json.dumps({"peak_mb": 9000, "failed": [5], "missing": []})},   # incomplete: skipped
    })
    got, _ = results.measured(arc)
    assert got == {"A": {"build_min": 6, "build_ram_gb": 5.0, "vram_gb": 12.5, "noise_rung": 2}}
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"name": "fk", "shots": [{"id": "A", "weight": "heavy"}, {"id": "B"}]}))
    ch = results.learn(arc, str(job))
    m = json.loads(job.read_text())
    assert m["shots"][0]["vram_gb"] == 12.5 and m["shots"][0]["noise_rung"] == 2 and "vram_gb" not in m["shots"][1]
    assert m["learned"]["commits"] == {"engine": "e1", "project": "p1"} and "A" in ch
    assert results.learn(arc, str(job)) == {}                      # idempotent


def test_library_units_made_during_the_run_travel_in_the_archive(tmp_path, monkeypatch):
    import time as _t
    lib = tmp_path / "lib"
    old = lib / "garment" / "kilt_old"
    new = lib / "garment" / "kilt_new"
    for d in (old, new):
        d.mkdir(parents=True)
        (d / "item.json").write_text(json.dumps({"kind": "garment", "name": d.name, "version": 1}))
        (d / "unit.blend").write_bytes(b"blend")
    past = _t.time() - 3600
    os.utime(old / "item.json", (past, past))
    monkeypatch.setenv("WORLDKIT_LIBRARY", str(lib))
    job_dir = tmp_path / "proj"
    run = job_dir / "out" / "preview" / "S1"
    run.mkdir(parents=True)
    (run / "REPORT.md").write_text("ok")
    (job_dir / "job.json").write_text(json.dumps({"name": "fk", "out": "out", "shots": [{"id": "S1"}]}))
    arc = results.pack(str(job_dir / "job.json"), "preview", out_root=str(job_dir), since=_t.time() - 60)
    _, man = results._members(arc)
    libs = sorted(f["path"] for f in man["files"] if f["kind"] == "library")
    assert libs == ["garment/kilt_new/item.json", "garment/kilt_new/unit.blend"]
    dest = tmp_path / "lib2"
    monkeypatch.setenv("WORLDKIT_LIBRARY", str(dest))
    results.import_(arc, str(job_dir / "job.json"), out_root=str(tmp_path / "elsewhere"))
    assert (dest / "garment" / "kilt_new" / "unit.blend").read_bytes() == b"blend"
    assert (dest / "index.json").exists()
