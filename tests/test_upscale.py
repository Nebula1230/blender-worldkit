"""post/upscale.py: SeedVR2 upscale of a job's shots in ComfyUI windows, crossfaded at the joins, resumable; the post
pipeline then grades <shot>/upscale/frames. 2026-12-04: the pyramid reel went 720 -> 1080 with a Lanczos resize,
which adds no detail ("is there any ai that can enhance the video, add more texture?")."""
import json
import os
import shutil
import struct
import sys
import types
import zlib

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "post"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import upscale as U  # noqa: E402
import budget  # noqa: E402


def _png(path, w=8, h=14, v=100):
    raw = b"".join(b"\x00" + bytes((v, v, v)) * w for _ in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _shot(root, sid, nums, realism=True):
    d = root / sid
    (d / "frames").mkdir(parents=True)
    for n in nums[::2]:
        _png(str(d / "frames" / f"f_{n:04d}.png"))
    if realism:
        (d / "realism" / "frames").mkdir(parents=True)
        for n in nums:
            _png(str(d / "realism" / "frames" / f"f_{n:04d}.png"), v=n % 250)
    return d


def test_windows_cover_every_frame_with_the_overlap():
    assert U.plan_windows(0) == [] and U.plan_windows(50) == [(0, 50)] and U.plan_windows(121) == [(0, 121)]
    for n in (122, 240, 329, 1000):
        w = U.plan_windows(n, 121, 8)
        assert w[0][0] == 0 and w[-1][0] + w[-1][1] == n
        assert all(L == 121 for _, L in w)                             # the tail shifted back: full context
        for (s0, l0), (s1, _) in zip(w, w[1:]):
            assert s1 <= s0 + l0 - 8                                   # at least the crossfade overlaps


def test_target_size_keeps_the_aspect():
    assert U.target_size(720, 1280, 1920) == (1080, 1920)
    assert U.target_size(1280, 720, 1080) == (1920, 1080)


def test_settings_check_the_values(tmp_path):
    spec = tmp_path / "reel.json"
    spec.write_text(json.dumps({"upscale": {"model": "3b", "shots": ["F"], "unknown": 1}}))
    s = U.settings(str(spec), height=1440)
    assert s["model"] == "3b" and s["height"] == 1440 and s["shots"] == ["F"] and s["window"] == 121
    for bad in ({"window": 120}, {"model": "9b"}, {"overlap": 121}, {"color": "pink"}):
        with pytest.raises(SystemExit):
            U.settings(None, **bad)


def test_workflow_links_point_at_nodes_and_run_one_step():
    wf = U.workflow("/src", 8, 121, "7b-sharp", 1080, 1920)
    for nid, node in wf.items():
        for v in node["inputs"].values():
            if isinstance(v, list):
                assert v[0] in wf, (nid, v)
    assert wf["9"]["inputs"]["steps"] == 1 and wf["5"]["inputs"]["unet_name"] == U.MODELS["7b-sharp"]
    assert wf["1"]["inputs"]["skip_first_images"] == 8 and wf["1"]["inputs"]["image_load_cap"] == 121
    assert wf["7"]["inputs"]["chunking_mode"] == "auto"


def test_check_nodes_names_what_is_missing():
    full = {n: {"input": {"required": {}}} for n in ("VHS_LoadImagesPath", "ImageScale", "SeedVR2Preprocess",
            "SeedVR2Conditioning", "SeedVR2TemporalChunk", "SeedVR2TemporalMerge", "SeedVR2PostProcessing",
            "VAEEncodeTiled", "VAEDecodeTiled", "KSampler", "SaveImage")}
    full["UNETLoader"] = {"input": {"required": {"unet_name": [[U.MODELS["3b"]]]}}}
    full["VAELoader"] = {"input": {"required": {"vae_name": ["COMBO", {"options": [U.VAE]}]}}}
    assert U.check_nodes(full, "3b") == []
    assert U.check_nodes(full, "7b") == [f"model diffusion_models/{U.MODELS['7b']}"]
    del full["SeedVR2Preprocess"]
    assert any("SeedVR2Preprocess" in m for m in U.check_nodes(full, "3b"))


class FakeComfy:
    """Submits nothing: each window's output = its source frames (copied), so the joins can be checked."""

    def __init__(self):
        self.sent = []

    def submit(self, wf):
        self.sent.append(wf)
        return f"p{len(self.sent)}"

    def wait(self, pid, label=""):
        wf = self.sent[int(pid[1:]) - 1]["1"]["inputs"]
        names = sorted(os.listdir(wf["directory"]))[wf["skip_first_images"]:][:wf["image_load_cap"]]
        return {"outputs": {"13": {"images": [{"filename": f"{i:05d}_{n}", "src": os.path.join(wf["directory"], n)}
                                              for i, n in enumerate(names)]}}}

    def fetch(self, img, dest):
        shutil.copyfile(img["src"], dest)
        return dest


def test_upscale_shot_writes_every_frame_crossfades_the_joins_and_resumes(tmp_path, monkeypatch):
    d = _shot(tmp_path, "F", list(range(1230, 1530)))                  # 300 realism frames
    fades = []
    monkeypatch.setattr(U, "crossfade", lambda a, b, dst, t, ff: fades.append(t) or shutil.copyfile(b, dst))
    s = U.settings(None, model="3b")
    c = FakeComfy()
    rec = U.upscale_shot("F", str(d), s, c, "NVIDIA GeForce RTX 4090", [], "ffmpeg")
    out = sorted(os.listdir(d / "upscale" / "frames"))
    assert out == sorted(os.listdir(d / "realism" / "frames"))         # the realism frames, every one, same names
    wins = U.plan_windows(300, 121, 8)
    assert len(c.sent) == len(wins) and rec["complete"] and rec["key"]["source"] == "realism/frames"
    assert len(fades) == sum(a[0] + a[1] - b[0] for a, b in zip(wins, wins[1:]))
    assert all(0 < t < 1 for t in fades) and not (d / "upscale" / "work").exists()
    U.upscale_shot("F", str(d), s, c, "NVIDIA GeForce RTX 4090", [], "ffmpeg")
    assert len(c.sent) == len(wins)                                    # up to date: nothing sent again
    U.upscale_shot("F", str(d), dict(s, model="7b"), c, "NVIDIA GeForce RTX 4090", [], "ffmpeg")
    assert len(c.sent) == 2 * len(wins)                                # another model: done again


def test_shots_without_realism_upscale_the_render(tmp_path):
    d = _shot(tmp_path, "A", list(range(0, 20)), realism=False)
    src, names = U.source_of(str(d))
    assert src.endswith(os.path.join("A", "frames")) and len(names) == 10


def test_budget_counts_the_upscale_plan():
    log = "\n".join(["[realism] model choice for 2 chunk(s) on X (24 GB), budget 6 h:",
                     "[realism]    wan21-vace-14b-fp8   : ~1.0 h   <- chosen",
                     "[realism] D chunk 1/2: frames 0-80 (81 at 16 fps) queued as a",
                     "[realism] D chunk 2/2: frames 73-153 (81 at 16 fps) queued as b",
                     "[upscale] model choice for 4 chunk(s) on X:",
                     "[upscale]    seedvr2-7b-sharp: ~0.8 h   <- chosen",
                     "[upscale] F chunk 1/4: frames 0-120 (121 at 1080x1920) queued as c"])
    assert abs(budget.realism_left(log, "realism") - 0.5) < 1e-9      # its last chunk still running
    assert abs(budget.realism_left(log, "upscale") - 0.8) < 1e-9      # chunk 1 of 4 running: 4 left
    text, _ = budget.check("/nonexistent", {"shots": []}, 1.0, 5.0, {}, log_text=log, render=False)
    assert "realism 0.5 h" in text and "upscale 0.8 h" in text


def test_pipeline_grades_the_upscale_when_it_covers_the_frames(tmp_path):
    import pipeline as P
    d = _shot(tmp_path, "F", list(range(1230, 1260)))
    p = P.Pipeline.__new__(P.Pipeline)
    p.frames, p.step, p.G, p._step_noted = str(tmp_path), None, {"step": 2}, set()
    p.S = types.SimpleNamespace(frames="{seg}/frames/f_*.png")
    (d / "upscale" / "frames").mkdir(parents=True)
    for n in range(1230, 1250):                                        # 20 of 30: not used
        _png(str(d / "upscale" / "frames" / f"f_{n:04d}.png"))
    assert "realism" in p.seg_frames("F")[0]
    for n in range(1250, 1260):
        _png(str(d / "upscale" / "frames" / f"f_{n:04d}.png"))
    assert "upscale" in p.seg_frames("F")[0] and len(p.seg_frames("F")) == 30 and p.seg_step("F") == 1
    os.environ["WORLDKIT_FRAMES_SOURCE"] = "realism"
    try:
        assert "realism" in p.seg_frames("F")[0]
    finally:
        del os.environ["WORLDKIT_FRAMES_SOURCE"]


def test_a_spec_without_an_upscale_section_skips(tmp_path, monkeypatch):
    spec = tmp_path / "reel.json"
    spec.write_text(json.dumps({"name": "x"}))
    monkeypatch.delenv("WORLDKIT_UPSCALE_BENCH", raising=False)
    monkeypatch.setattr(U.R, "ensure_comfy", lambda **k: (_ for _ in ()).throw(AssertionError("no server")))
    _shot(tmp_path, "F", list(range(0, 10)))
    assert U.main(["auto", str(tmp_path), "--spec", str(spec)]) == 0
