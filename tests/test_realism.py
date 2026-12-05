"""post/realism.py without a GPU: a fake ComfyUI server (HTTP stub returning frames) proves the client builds the
workflow JSON, chunks and overlaps, caches, detects drift and falls back, measures flicker and writes credits;
plus a --dry-run on the pyramid look frames when they are on this machine (read-only, mirrored by symlinks)."""
import importlib.util
import json
import os
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("realism", os.path.join(REPO, "post", "realism.py"))
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)

W, H = 32, 64                                    # beauty size (tiny: the pure-Python image path)
LOOK = os.path.expanduser("~/Documents/engineering-reels/pyramid/out/pyramid/look")


@pytest.fixture(autouse=True)
def no_tools(monkeypatch):
    monkeypatch.setenv("WORLDKIT_NO_FFMPEG", "1")
    monkeypatch.setattr(R, "RIFE", None)


# ------------------------------------------------------------------ fake ComfyUI
class Fake:
    def __init__(self, out):
        self.out, self.prompts, self.modes, self.history = out, [], {}, {}
        self.nodes = {"UNETLoader": {"input": {"required": {"unet_name": [["wan2.1_vace_14B_fp16.safetensors"]]}}},
                      "CLIPLoader": {"input": {"required": {"clip_name": [[R.CLIP]]}}},
                      "VAELoader": {"input": {"required": {"vae_name": [[R.VAE]]}}}}
        for c in ("ModelSamplingSD3", "DifferentialDiffusion", "CLIPTextEncode", "VHS_LoadImagesPath", "ImageToMask",
                  "VAEEncode", "LatentConcat", "SetLatentNoiseMask", "WanVaceToVideo", "KSampler", "TrimVideoLatent",
                  "VAEDecode", "SaveImage", "ImageCompositeMasked"):
            self.nodes[c] = {"input": {"required": {}}}

    def render(self, prompt):
        """The 'AI': copy the beauty input frames (identity), or shift / flatten / brighten them per chunk."""
        n = len(self.prompts)
        mode = self.modes.get(n, "copy")
        self.prompts.append(prompt)
        bdir = prompt["11"]["inputs"]["directory"]
        length = prompt["24"]["inputs"]["length"]
        pid = f"p{n}"
        imgs = []
        for j, f in enumerate(sorted(os.listdir(bdir))[:length]):
            img = R.load(os.path.join(bdir, f))
            rgb = bytearray(img.rgb)
            if mode == "shift":                                  # the hero drifts 5 px down
                rgb = bytearray(b"\x00" * (5 * img.w * 3)) + rgb[:len(rgb) - 5 * img.w * 3]
            elif mode == "flat":
                rgb = bytearray(b"\x80" * len(rgb))
            elif mode == "bright":
                rgb = bytearray(min(255, v + 70) for v in rgb)
            name = f"{pid}_{j:05d}_.png"
            R.write_png(os.path.join(self.out, name), img.w, img.h, rgb)
            imgs.append({"filename": name, "subfolder": "", "type": "output"})
        self.history[pid] = {"status": {"status_str": "success", "completed": True},
                             "outputs": {"40": {"images": list(reversed(imgs))}}}
        return pid


@pytest.fixture
def comfy(tmp_path):
    fake = Fake(str(tmp_path / "comfy_out"))
    os.makedirs(fake.out)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/system_stats":
                return self._json({"system": {}})
            if u.path == "/object_info":
                return self._json(fake.nodes)
            if u.path.startswith("/history/"):
                pid = u.path.split("/")[-1]
                return self._json({pid: fake.history[pid]} if pid in fake.history else {})
            if u.path == "/view":
                q = parse_qs(u.query)
                b = open(os.path.join(fake.out, q["filename"][0]), "rb").read()
                self.send_response(200)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
                return
            self._json({}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/prompt" and "client_id" in body
            self._json({"prompt_id": fake.render(body["prompt"]), "number": 0, "node_errors": {}})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    fake.client = R.Comfy(f"http://127.0.0.1:{srv.server_address[1]}", poll=0.01)
    yield fake
    srv.shutdown()


# ------------------------------------------------------------------ a tiny shot
def hero_xy(f):
    return 0.5, 0.35 + 0.004 * f


def frame(f, seed=0):
    rnd = random.Random(f * 7 + seed)
    rgb = bytearray()
    hx, hy = hero_xy(f)
    for y in range(H):
        for x in range(W):
            v = 90 + rnd.randint(-6, 6) + y
            if abs(x - hx * W) < 5 and abs(y - hy * H) < 5:                 # the hero: a high-contrast checker
                v = 240 if ((x // 2) + (y // 2)) % 2 else 15
            rgb += bytes((v, v, max(0, v - 20)))
    return rgb


def make_shot(root, n=40, people=True, depth=True):
    d = os.path.join(root, "A")
    for sub in ("frames", "passes/depth", "passes/people"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    tracks = {}
    for f in range(n):
        R.write_png(os.path.join(d, "frames", f"f_{f:04d}.png"), W, H, frame(f))
        if depth:
            R.write_png(os.path.join(d, "passes", "depth", f"f_{f:04d}.png"), W, H, bytes((200 - y * 2 for y in range(H) for _ in range(W))), ch=1)
        if people:
            R.write_png(os.path.join(d, "passes", "people", f"f_{f:04d}.png"), W, H,
                        bytes((255 if x < 8 else 0 for y in range(H) for x in range(W))), ch=1)
        x, y = hero_xy(f)
        tracks[str(f)] = [x, y, 4.0, 4.0, True]
    json.dump({"fps": 30, "res": [W, H], "tracks": {"hero": {"radius_m": 0.5, "frames": tracks}}},
              open(os.path.join(d, "tracks.json"), "w"))
    json.dump({"fps": 30, "frame_start": 0, "frame_end": n - 1}, open(os.path.join(d, "scene.json"), "w"))
    open(os.path.join(d, "CREDITS.md"), "w").write("# Credits\n\n- sky: CC0\n")
    return d


SEC = {"model": "wan21-vace-14b-fp8",
       "defaults": {"width": 32, "height": 64, "window": 9, "overlap": 2, "strength": 0.3, "people": 0.6, "seed": 5,
                    "style": "photograph"},
       "qa": {"track": "hero", "max_drift_px": 3, "sample_every": 1, "max_flicker": 2.5},
       "shots": {"A": {"prompt": "a crew hauls a crate"}}}


def run(d, comfy, sec=None, **kw):
    return R.run_shot("A", d, sec or SEC, comfy.client, **kw)


# ------------------------------------------------------------------ tests
def test_plan_chunks_and_timeline():
    c = R.plan_chunks(21, 9, 2)
    assert [(x["start"], x["valid"], x["length"], x["keep"]) for x in c] == [(0, 9, 9, 0), (7, 9, 9, 2), (14, 7, 9, 2)]
    c = R.plan_chunks(200, 81, 8)
    assert [x["start"] for x in c] == [0, 73, 146] and c[-1]["valid"] == 54 and c[-1]["length"] == 57
    assert all((x["length"] - 1) % 4 == 0 for x in c) and R.plan_chunks(50, 81, 8)[0]["length"] == 53
    first, src = R.timeline([0, 15, 30, 45], 30, 16)                      # sparse look frames: nearest
    assert first == 0 and len(src) == 25 and src[:4] == [0, 0, 0, 0] and src[-1] == 45 and src[8] == 15


def test_validate():
    assert R.validate(SEC) == []
    errs = R.validate({"modle": "x", "shots": {"A": {"strenght": 1, "window": 80, "width": 30, "people": 2,
                                                      "preset": "grade/x", "model": "nope"}}})
    text = "\n".join(errs)
    for frag in ("did you mean 'model'", "did you mean 'strength'", "4n+1", "multiple of 16", "people: 2",
                 "realism_preset/", "model: 'nope'"):
        assert frag in text, frag


def test_workflow_chunks_overlap_cache_and_credits(tmp_path, comfy):
    d = make_shot(str(tmp_path))
    s = run(d, comfy)
    # 40 frames at 30 fps -> every 2nd = 20 at 15 fps (a uniform grid) -> 3 chunks of 9 with 2 kept
    assert s["frames_16fps"] == 20 and s["fps_model"] == 15 and len(comfy.prompts) == 3
    for i, p in enumerate(comfy.prompts):
        text = json.dumps(p)
        assert "{{" not in text
        assert p["1"]["inputs"] == {"unet_name": "wan2.1_vace_14B_fp16.safetensors", "weight_dtype": "fp8_e4m3fn"}
        assert p["24"]["inputs"]["length"] == 9 and p["24"]["inputs"]["width"] == 32 and p["24"]["inputs"]["height"] == 64
        assert p["30"]["inputs"]["denoise"] == 0.6 and p["30"]["inputs"]["seed"] == 5 + i
        assert p["6"]["inputs"]["text"] == "a crew hauls a crate, photograph"
        assert p["24"]["inputs"]["control_video"] == ["10", 0] and p["30"]["inputs"]["latent_image"] == ["23", 0]
        assert p["22"]["class_type"] == "LatentConcat" and p["22"]["inputs"]["dim"] == "t"
    assert all(c["status"] == "done" and c["qa"]["ok"] and c["qa"]["frames"] > 0 for c in s["chunks"])
    assert s["chunks"][0]["qa"]["p90_drift_px"] == 0.0
    # outputs: every source frame number, at the beauty size; the A/B sheet; credits once
    out = R.frames_in(os.path.join(d, "realism", "frames"))
    assert sorted(out) == list(range(40)) and R.png_size(out[39]) == (W, H)
    assert os.path.exists(os.path.join(d, "realism", "contact.png"))
    assert "Flicker at the chunk joins" in open(os.path.join(d, "realism", "REALISM.md")).read()
    cr = open(os.path.join(d, "CREDITS.md")).read()
    assert cr.count("## AI-enhanced") == 1 and "Wan 2.1 VACE" in cr and "sky: CC0" in cr
    # cache: nothing changes -> nothing is submitted, credits still once
    s2 = run(d, comfy)
    assert len(comfy.prompts) == 3 and all(c["status"] == "cached" for c in s2["chunks"])
    assert open(os.path.join(d, "CREDITS.md")).read().count("## AI-enhanced") == 1
    # a change inside the last chunk only -> only the last chunk runs again
    last = s2["chunks"][-1]
    R.write_png(os.path.join(d, "frames", "f_0036.png"), W, H, frame(36, seed=9))      # used by the last chunk only
    s3 = run(d, comfy)
    assert len(comfy.prompts) == 4 and [c["status"] for c in s3["chunks"]] == ["cached", "cached", "done"]
    assert s3["chunks"][-1]["key"] != last["key"]
    # a new prompt -> everything again
    sec = json.loads(json.dumps(SEC))
    sec["shots"]["A"]["prompt"] = "another prompt"
    run(d, comfy, sec)
    assert len(comfy.prompts) == 7


def test_inputs_mask_and_continue_from_previous_chunk(tmp_path, comfy):
    d = make_shot(str(tmp_path))
    s = run(d, comfy, keep_work=True)
    w1 = os.path.join(d, "realism", "work", "c01")
    for k, n in (("beauty", 9), ("control", 9), ("vace_mask", 9), ("noise_mask", 10), ("ref", 1), ("people", 9)):
        assert len(os.listdir(os.path.join(w1, k))) == n, k
    c0 = os.path.join(d, "realism", "cache", s["chunks"][0]["key"])
    for j in range(2):                     # chunk 1 starts from chunk 0's last two output frames, kept by the masks
        assert open(os.path.join(w1, "beauty", f"f_{j:05d}.png"), "rb").read() == \
            open(os.path.join(c0, f"f_{7 + j:05d}.png"), "rb").read()
        assert set(R.load(os.path.join(w1, "vace_mask", f"f_{j:05d}.png")).rgb) == {0}
        assert set(R.load(os.path.join(w1, "noise_mask", f"f_{j + 1:05d}.png")).rgb) == {0}
    assert set(R.load(os.path.join(w1, "vace_mask", "f_00005.png")).rgb) == {255}
    nm = R.load(os.path.join(w1, "noise_mask", "f_00005.png"))
    assert nm.rgb[0] == 255 and nm.rgb[(10 * W + 20) * 3] == 128          # people 1.0, set 0.3/0.6 = 0.5
    assert set(R.load(os.path.join(w1, "noise_mask", "f_00000.png")).rgb) == {0}   # the reference slot


def test_drift_falls_back_to_3d(tmp_path, comfy):
    d = make_shot(str(tmp_path))
    comfy.modes = {1: "shift", 2: "flat"}
    s = run(d, comfy)
    st = [c["status"] for c in s["chunks"]]
    assert st == ["done", "fallback", "fallback"], [c["qa"] for c in s["chunks"]]
    assert "drifts" in " ".join(s["chunks"][1]["qa"]["reasons"])
    assert any("contrast" in r or "not found" in r for r in s["chunks"][2]["qa"]["reasons"])
    # the fallback frames are our 3D frames (resized: same size here)
    f16 = os.path.join(d, "realism", "frames16")
    src = R.timeline(range(40), 30, 16)[1]
    assert R.load(os.path.join(f16, "f_00012.png")).rgb == R.load(os.path.join(d, "frames", f"f_{src[12]:04d}.png")).rgb
    cr = open(os.path.join(d, "CREDITS.md")).read()
    assert "1 chunk(s) AI-enhanced, 2 kept as the 3D render" in cr
    # all chunks fall back -> no AI credit at all
    comfy.modes = {3: "flat", 4: "flat", 5: "flat"}
    run(d, comfy, force=True)
    assert "AI-enhanced" not in open(os.path.join(d, "CREDITS.md")).read()


def test_flicker_flags_a_jump_between_chunks(tmp_path, comfy):
    d = make_shot(str(tmp_path))
    comfy.modes = {1: "bright"}                       # same layout, different exposure: QA passes, flicker does not
    s = run(d, comfy)
    assert [c["status"] for c in s["chunks"]] == ["done", "done", "done"]
    assert s["flicker"]["ai"] > s["flicker"]["limit"] and not s["flicker"]["ok"]


def test_preflight(comfy):
    tpl, _ = R.load_template("depth")
    assert R.preflight(comfy.client, tpl, "wan21-vace-14b-fp8")["weight_dtype"] == "fp8_e4m3fn"
    comfy.nodes["UNETLoader"]["input"]["required"]["unet_name"] = [["wan2.1_vace_14B_fp8_e4m3fn.safetensors"]]
    assert R.preflight(comfy.client, tpl, "wan21-vace-14b-fp8") == {
        "unet": "wan2.1_vace_14B_fp8_e4m3fn.safetensors", "clip": R.CLIP, "vae": R.VAE, "weight_dtype": "default",
        "loras": []}
    with pytest.raises(R.ComfyError, match="none of"):
        R.preflight(comfy.client, tpl, "wan21-vace-1.3b")
    pose, _ = R.load_template("depth_pose")
    with pytest.raises(R.ComfyError, match="comfyui_controlnet_aux"):
        R.preflight(comfy.client, pose, "wan21-vace-14b-fp8")


def test_presets_and_reference_in_the_library(tmp_path, comfy, monkeypatch):
    lib = R._library()
    monkeypatch.setattr(lib, "ROOT", str(tmp_path / "library"))
    d = make_shot(str(tmp_path))
    specp = tmp_path / "reel.json"
    specp.write_text(json.dumps({"name": "demo", "realism": SEC}))
    assert R.main(["preset", "save", "dusk_crew", "--spec", str(specp), "--shot", "A", "--tags", "dusk"]) == 0
    it = lib.get("realism_preset/dusk_crew")
    assert it["params"]["prompt"] == "a crew hauls a crate" and it["params"]["strength"] == 0.3 and "qa" not in it["params"]
    sec = json.loads(json.dumps(SEC))
    sec["shots"] = {"A": {"preset": "realism_preset/dusk_crew", "seed": 9}}
    s = R.settings_for(sec, "A")
    assert s["prompt"] == "a crew hauls a crate" and s["seed"] == 9 and s["preset"] == "realism_preset/dusk_crew"
    run(d, comfy, sec)
    assert R.main(["accept", d, "--spec", str(specp)]) == 0
    ref = lib.get("texture/ref_demo_A")
    assert ref["source"]["kind"] == "realism reference frame" and ref["files"] == ["f_0020.png"]
    sec["shots"]["A"]["ref"] = "texture/ref_demo_A"
    assert R._ref_image(R.settings_for(sec, "A"), {}, ".") == ref.path("f_0020.png")


def test_plugins_registered(registry):
    assert "passes.enable" in registry.names() and "realism.pass" in registry.names()
    from worldkit.plugins import realism as P
    with pytest.raises(ValueError, match="4n\\+1"):
        P._section(shots={"A": {"window": 80}})


def test_dry_run_on_look_frames(tmp_path, monkeypatch):
    shot = os.path.join(LOOK, "A")
    if not os.path.isdir(os.path.join(shot, "frames")):
        pytest.skip("pyramid look frames not on this machine")
    monkeypatch.delenv("WORLDKIT_NO_FFMPEG")
    if not R._ffmpeg():
        pytest.skip("ffmpeg needed for full-size look frames")
    d = tmp_path / "look" / "A"
    d.mkdir(parents=True)
    for f in ("frames", "tracks.json", "scene.json"):                   # read-only: mirrored by symlinks
        if os.path.exists(os.path.join(shot, f)):
            os.symlink(os.path.join(shot, f), d / f)
    specp = tmp_path / "reel.json"
    specp.write_text(json.dumps({"realism": {"shots": {"A": {"prompt": "a crew hauls a stone at golden hour"}}}}))
    before = sorted(os.listdir(shot))
    assert R.main(["run", str(tmp_path / "look"), "--spec", str(specp), "--dry-run"]) == 0
    summ = json.load(open(d / "realism" / "realism.json"))
    assert summ["frames_16fps"] == 57 and len(summ["chunks"]) == 1 and summ["chunks"][0]["length"] == 57
    wf = json.load(open(d / "realism" / "chunk_00.workflow.json"))
    assert wf["24"]["inputs"]["length"] == 57 and wf["24"]["inputs"]["width"] == 720
    assert len(os.listdir(d / "realism" / "work" / "c00" / "beauty")) == 57
    assert R.png_size(str(d / "realism" / "work" / "c00" / "beauty" / "f_00000.png")) == (720, 1280)
    assert "no passes/depth/" in open(d / "realism" / "REALISM.md").read()
    assert sorted(os.listdir(shot)) == before                           # nothing written next to the look frames


def test_auto_model_fits_the_card():
    import importlib.util, os
    spec = importlib.util.spec_from_file_location("realism_t", os.path.join(os.path.dirname(__file__), "..", "post", "realism.py"))
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    assert R.pick_model(80) == ("wan21-vace-14b", False)          # A100-80: the full model
    assert R.pick_model(48) == ("wan21-vace-14b", False)
    assert R.pick_model(24) == ("wan21-vace-14b-fp8", True)       # L4: fp8 with partial offload
    assert R.pick_model(16) == ("wan21-vace-1.3b", False)         # T4: the small model
    assert R.pick_model(None) == ("wan21-vace-1.3b", False)
    assert R.validate({"model": "auto"}) == [] or all("model" not in e for e in R.validate({"model": "auto"}))


def test_auto_runs_the_whole_pass_with_nothing_by_hand(tmp_path, comfy, monkeypatch):
    """realism.py auto (job.json "after"): ComfyUI ready, served, models checked, every shot run, server stopped."""
    root = str(tmp_path / "final")
    os.makedirs(root)
    make_shot(root)
    spec = tmp_path / "reel.json"
    spec.write_text(json.dumps({"realism": SEC}))
    calls = []
    monkeypatch.setattr(R, "ensure_comfy", lambda install=True: calls.append(("ensure", install)) or str(tmp_path))
    monkeypatch.setattr(R, "cmd_serve", lambda ns: calls.append(("serve", ns.port)) or 0)
    monkeypatch.setattr(R, "stop_server", lambda: calls.append(("stop",)))
    port = int(comfy.client.url.rsplit(":", 1)[1])
    assert R.main(["auto", root, "--spec", str(spec), "--port", str(port)]) == 0
    assert calls[0] == ("ensure", True) and ("serve", port) in calls and calls[-1] == ("stop",)
    assert len(R.frames_in(os.path.join(root, "A", "realism", "frames"))) == 40
    assert os.path.exists(os.path.join(root, "REALISM.md"))


def test_post_prefers_complete_realism_frames(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, os.path.join(REPO, "post"))
    import reelpost
    d = make_shot(str(tmp_path), n=6)
    assert reelpost.pick_frames(d).endswith(os.path.join("A", "frames"))
    os.makedirs(os.path.join(d, "realism", "frames"))
    for f in range(3):                                              # incomplete: the render is used
        R.write_png(os.path.join(d, "realism", "frames", f"f_{f:04d}.png"), W, H, frame(f))
    assert reelpost.pick_frames(d).endswith(os.path.join("A", "frames"))
    for f in range(3, 6):
        R.write_png(os.path.join(d, "realism", "frames", f"f_{f:04d}.png"), W, H, frame(f))
    assert reelpost.pick_frames(d).endswith(os.path.join("realism", "frames"))
    monkeypatch.setenv("WORLDKIT_FRAMES_SOURCE", "render")
    assert reelpost.pick_frames(d).endswith(os.path.join("A", "frames"))


# ------------------------------------------------------------------ time budget, acceleration, calibration
def test_model_choice_fits_the_time_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLDKIT_REALISM_BENCH", str(tmp_path / "bench.json"))
    # an L4: the 14B only fits with offload; even with the 6-step LoRA its ~20 chunks take a day -> the 1.3B
    m, off, h, rows = R.choose_model(20, 22.5, "NVIDIA L4", budget_h=6)
    assert m == "wan21-vace-1.3b" and h <= 6
    l4_14 = next(r for r in rows if r[0] == "wan21-vace-14b-fp8")
    assert l4_14[1] and l4_14[2] == "lightx2v" and l4_14[3] > 6
    # an H100 80 GB: the full 14B with the LoRA fits the budget
    m, off, h, rows = R.choose_model(20, 80.0, "NVIDIA H100 80GB HBM3", budget_h=6)
    assert m == "wan21-vace-14b" and not off and h <= 6
    # no LoRA: 20 steps, slower
    m2, _, h2, _ = R.choose_model(20, 80.0, "NVIDIA H100 80GB HBM3", budget_h=100, accel_available=False)
    assert m2 == "wan21-vace-14b" and h2 > h * 3


def test_calibration_replaces_the_table(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLDKIT_REALISM_BENCH", str(tmp_path / "bench.json"))
    assert R.speed_of("NVIDIA L4") == 0.16
    spd = R.calibrate("NVIDIA L4", "wan21-vace-1.3b", 300.0, 720, 1280, 81, 20)
    assert abs(spd - 0.5) < 1e-9 and R.speed_of("NVIDIA L4") == 0.5     # faster than the table said
    assert abs(R.chunk_seconds("wan21-vace-1.3b", "NVIDIA L4", 720, 1280, 81, 20) - 300.0) < 1e-6
    assert "NVIDIA L4" in json.load(open(tmp_path / "bench.json"))


def test_lora_goes_between_the_unet_and_its_users():
    import re
    tpl, _ = R.load_template("depth")
    vals = {k: "x" for k in re.findall(r"\{\{(\w+)\}\}", json.dumps(tpl["prompt"]))}
    wf = R.with_lora(R.fill(tpl, vals), "l.safetensors", 0.9)
    lora = [k for k, n in wf.items() if n["class_type"] == "LoraLoaderModelOnly"]
    assert len(lora) == 1 and wf[lora[0]]["inputs"]["model"] == ["1", 0]
    users = [n for n in wf.values() if any(v == ["1", 0] for v in n["inputs"].values() if isinstance(v, list))]
    assert users == [wf[lora[0]]]                                  # only the LoRA reads the UNET now


def test_accelerated_run_uses_the_lora_and_6_steps(tmp_path, comfy):
    comfy.nodes["LoraLoaderModelOnly"] = {"input": {"required": {"lora_name": [[R.ACCEL["lightx2v"]["lora"]]]}}}
    d = make_shot(str(tmp_path))
    s = run(d, comfy, max_chunks=1)
    p = comfy.prompts[-1]
    assert any(n["class_type"] == "LoraLoaderModelOnly" for n in p.values())
    assert p["30"]["inputs"]["steps"] == 6 and p["30"]["inputs"]["cfg"] == 1.0 and len(s["chunks"]) == 1
    assert s["accel"] == "lightx2v"


def test_count_chunks(tmp_path):
    d = make_shot(str(tmp_path), n=40)
    assert R.count_chunks([("A", d)], SEC) == 3                    # 20 frames at 15 fps, window 9, overlap 2


def test_auto_calibrates_a_new_card_then_runs(tmp_path, comfy, monkeypatch):
    root = str(tmp_path / "final")
    os.makedirs(root)
    make_shot(root)
    sec = json.loads(json.dumps(SEC))
    sec["model"] = "auto"
    spec = tmp_path / "reel.json"
    spec.write_text(json.dumps({"realism": sec}))
    comfy.nodes["UNETLoader"]["input"]["required"]["unet_name"] = [["wan2.1_vace_14B_fp16.safetensors",
                                                                    "wan2.1_vace_1.3B_fp16.safetensors"]]
    monkeypatch.setenv("WORLDKIT_REALISM_BENCH", str(tmp_path / "bench.json"))
    monkeypatch.setenv("WORLDKIT_GPU_NAME", "NVIDIA L4")
    monkeypatch.setenv("WORLDKIT_VRAM_GB", "22.5")
    monkeypatch.setattr(R, "ensure_comfy", lambda install=True: str(tmp_path))
    monkeypatch.setattr(R, "cmd_serve", lambda ns: 0)
    monkeypatch.setattr(R, "stop_server", lambda: None)
    port = int(comfy.client.url.rsplit(":", 1)[1])
    assert R.main(["auto", root, "--spec", str(spec), "--port", str(port), "--no-install"]) == 0
    bench = json.load(open(tmp_path / "bench.json"))
    # tiny test frames: even the 14B fits the budget; the card got measured on the model the plan chose
    assert bench["NVIDIA L4"]["model"] == "wan21-vace-14b-fp8" and bench["NVIDIA L4"]["speed"] > 0
    assert len(R.frames_in(os.path.join(root, "A", "realism", "frames"))) == 40
    first = len(comfy.prompts)
    assert R.main(["auto", root, "--spec", str(spec), "--port", str(port), "--no-install", "--bench"]) == 0
    assert len(comfy.prompts) >= first                                 # --bench measures again (cached chunk ok)


def test_exact_skeletons_replace_dwpose(tmp_path, comfy):
    """passes/pose.json (worldkit.passes.write_pose) turns workflow depth_pose into depth_rigpose: our skeletons are
    drawn per frame (OpenPose colours) and loaded instead of running DWPose on the render; they key the cache."""
    d = make_shot(str(tmp_path))
    person = {"d": 5.0, "h": 900.0, "k": [[0.5, 0.2], [0.5, 0.3], [0.4, 0.3], [0.35, 0.45], [0.33, 0.6], [0.6, 0.3],
                                         [0.65, 0.45], [0.67, 0.6], [0.45, 0.6], [0.45, 0.75], [0.45, 0.9], [0.55, 0.6],
                                         [0.55, 0.75], [0.55, 0.9], [0.48, 0.18], [0.52, 0.18], None, None]}
    json.dump({"format": "openpose-coco18", "frames": {str(f): [person] for f in range(40)}},
              open(os.path.join(d, "passes", "pose.json"), "w"))
    sec = json.loads(json.dumps(SEC))
    sec["defaults"]["workflow"] = "depth_pose"
    s = run(d, comfy, sec)
    assert s["settings"]["workflow"] == "depth_rigpose" and s["pose"].startswith("rig")
    p = comfy.prompts[0]
    assert p["25"]["class_type"] == "VHS_LoadImagesPath" and "DWPreprocessor" not in json.dumps(p)
    img = R.load(os.path.join(d, "realism", "pose", f"f_0000_{W}x{H}.png"))
    lit = sum(1 for i in range(0, len(img.rgb), 3) if any(img.rgb[i:i + 3]))
    assert lit > 0.03 * W * H                                     # limbs drawn
    x, y = int(0.4 * W), int(0.3 * H)                             # the right shoulder joint: full red-orange colour
    assert img.rgb[(y * W + x) * 3:(y * W + x) * 3 + 3] == bytes(R.POSE_COLORS[2])
    keys = [c["key"] for c in s["chunks"]]
    person["k"][4] = [0.2, 0.7]                                   # a wrist moves in the last frames -> new keys
    json.dump({"frames": {str(f): [person] if f < 30 else [dict(person, k=person["k"])] for f in range(40)}},
              open(os.path.join(d, "passes", "pose.json"), "w"))
    s2 = run(d, comfy, sec)
    assert [c["key"] for c in s2["chunks"]] != keys
