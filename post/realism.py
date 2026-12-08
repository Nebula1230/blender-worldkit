#!/usr/bin/env python3
"""AI realism pass: our rendered shots -> ComfyUI + Wan 2.1 VACE video-to-video, guided by our 3D (depth / line art /
normals, people masks, a reference frame), so faces, skin, cloth, stone and light turn photographic while the
layout, the camera, the hero object and its mark stay ours. Output is labelled "AI-enhanced" in OUT/CREDITS.md.

    python3 post/realism.py auto OUT_DIR --spec reel.json             # all of it, nothing by hand (job.json "after")
    python3 post/realism.py auto OUT_DIR --spec reel.json --bench --shots D   # one chunk: measured speed + estimates
    python3 post/realism.py serve                                     # start ComfyUI headless (tools/ComfyUI)
    python3 post/realism.py run OUT_DIR --spec reel.json [--shots A,B] [--server http://127.0.0.1:8188] [--dry-run]
    python3 post/realism.py check --spec reel.json                    # validate the spec section only
    python3 post/realism.py preset save golden_hour_crowd --spec reel.json --shot A --tags golden,crowd
    python3 post/realism.py accept OUT_DIR/A --spec reel.json         # store the shot's reference frame in the library

Spec: reel.json "realism" (or "post": {"realism": ...}; video.yaml post.realism compiles to it):
    {"model": "wan21-vace-14b-fp8", "workflow": "depth",
     "defaults": {"style": "photograph, 35 mm film, natural light", "strength": 0.35, "people": 0.6, "steps": 20},
     "qa": {"track": "hero", "max_drift_px": 24},
     "shots": {"A": {"prompt": "a crew hauls a heavy crate on a wooden sled at sunset", "people": 0.65},
               "B": {"preset": "realism_preset/dawn_market"}}}
Per shot, settings merge: DEFAULTS < model < defaults < preset (library unit realism_preset/<name>) < shot.

Per shot (a folder with frames/f_####.png, and from worldkit.passes: passes/{depth,people,...}/f_####.png):
  1. the model's frames on a uniform grid of the rendered ones (step = the whole number of frames closest to
     16 fps: 30 fps -> every 2nd frame = 15 fps); chunks of 81 frames overlapping by 8, each starting from the previous chunk's last frames
     (kept by the VACE mask); the control video is the depth pass (or line art / normals), the latent starts from
     our beauty frames (denoise = max(strength, people)), a per-pixel noise mask lets people change more than the
     set, the reference image is our beauty frame;
  2. cache per chunk (realism/cache/<key>): the key hashes the inputs, the settings, the workflow and the previous
     chunk, so a re-run recomputes only what changed;
  3. QA: the hero's screen track (OUT/tracks.json) must stay within max_drift_px and keep its contrast, else the
     chunk falls back to the 3D frames; flicker at the chunk joins vs the 3D; an A/B contact sheet;
  4. overlaps cross-faded, back to the shot's fps with RIFE in-betweens on exact half steps and, when the render had
     no motion blur, a synthetic shutter (post/retime.py), Lanczos back to the beauty size: realism/frames/f_####.png
     (same numbers as frames/), plus realism/REALISM.md, realism/realism.json, realism/contact.png.
Licences: Wan 2.1 Apache-2.0, ComfyUI GPL-3.0 (run as a separate program). Personal use; the output is AI-enhanced.
Pure standard library (+ ffmpeg when present, RIFE from tools/rife): runs on the GPU machine or the laptop.
"""
import argparse
import bisect
import copy
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import retime  # noqa: E402  (exact in-betweens + synthetic shutter, shared with reelpost)

WORKFLOWS = os.path.join(HERE, "realism_workflows")
TEMPLATES = {"depth": "wan_vace_depth.json", "depth_pose": "wan_vace_depth_pose.json",
             "depth_rigpose": "wan_vace_depth_rigpose.json"}
CREDIT_TAG = "realism"


def _find_tool(*rel):
    for r in (os.environ.get("WORLDKIT_TOOLS"), os.path.join(REPO, "tools"), HERE):
        if r and os.path.exists(os.path.join(r, *rel)):
            return os.path.join(r, *rel)
    return None


def _ffmpeg():
    p = os.environ.get("WORLDKIT_FFMPEG") or _find_tool("ffmpeg", "ffmpeg") or shutil.which("ffmpeg")
    return None if os.environ.get("WORLDKIT_NO_FFMPEG") == "1" else p


RIFE, RIFE_MODEL = _find_tool("rife", "rife-ncnn-vulkan"), _find_tool("rife", "rife-v4.6")

# ------------------------------------------------------------------ models and settings
CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE = "wan_2.1_vae.safetensors"
MODELS = {   # unet candidates in order of preference (the first one the server has is used)
    "wan21-vace-1.3b": {"unet": ["wan2.1_vace_1.3B_fp16.safetensors"], "weight_dtype": "default",
                        "vram_gb": 12, "licence": "Apache-2.0"},
    "wan21-vace-14b": {"unet": ["wan2.1_vace_14B_fp16.safetensors"], "weight_dtype": "default",
                       "vram_gb": 40, "licence": "Apache-2.0"},
    "wan21-vace-14b-fp8": {"unet": ["wan2.1_vace_14B_fp8_e4m3fn.safetensors", "wan2.1_vace_14B_fp16.safetensors"],
                           "weight_dtype": "fp8_e4m3fn", "vram_gb": 22, "licence": "Apache-2.0"},
}
NEGATIVE = ("cartoon, CGI, 3d render, video game, plastic skin, waxy, oversaturated, overexposed, blurred details, "
            "subtitles, text, watermark, painting, illustration, still picture, worst quality, low quality, JPEG "
            "artifacts, deformed, disfigured, extra fingers, poorly drawn hands, poorly drawn faces, fused fingers, "
            "extra limbs, walking backwards, flicker")
QA = {"track": None, "max_drift_px": 24.0, "min_contrast": 0.5, "min_match": 0.3, "max_flicker": 2.5, "sample_every": 8}
# "auto": the best model the GPU can hold (pick_model): quality order, a model that fits the card's budget first,
# else one that fits the card with ComfyUI's partial offload (slower), else the smallest
QUALITY_ORDER = ("wan21-vace-14b", "wan21-vace-14b-fp8", "wan21-vace-1.3b")


def gpu_vram_gb():
    """Largest card's VRAM in GB: $WORLDKIT_VRAM_GB, else nvidia-smi, else None (no GPU here)."""
    if os.environ.get("WORLDKIT_VRAM_GB"):
        return float(os.environ["WORLDKIT_VRAM_GB"])
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        vals = [float(x) for x in out.split() if x.strip().replace(".", "", 1).isdigit()]
        return max(vals) / 1024 if vals else None
    except (OSError, subprocess.SubprocessError):
        return None


def pick_model(vram_gb, margin=0.1):
    """(model, offload) for a card of vram_gb: in quality order, the first model that fits the budget
    (vram - max(1.5 GB, 10 %)) or, failing that, the whole card with ComfyUI's partial offload (slower, but a bigger
    model beats a smaller one); else the smallest. None vram: the smallest."""
    if not vram_gb:
        return QUALITY_ORDER[-1], False
    budget = vram_gb - max(1.5, margin * vram_gb)
    for m in QUALITY_ORDER:                     # quality first: a bigger model with offload beats a small one
        if MODELS[m]["vram_gb"] <= budget:
            return m, False
        if MODELS[m]["vram_gb"] <= vram_gb:
            return m, True
    return QUALITY_ORDER[-1], False


# ------------------------------------------------------------------ time: estimate, budget, calibration
# Seconds for one reference chunk (720x1280, 81 frames, 20 steps) on an H100, without acceleration. Rough public
# Wan 2.1 figures: the first chunk a GPU runs replaces them (calibrate(): realism_bench.json beside ComfyUI).
COST_H100_S = {"wan21-vace-14b": 1200.0, "wan21-vace-14b-fp8": 1200.0, "wan21-vace-1.3b": 150.0}
# relative speed of a card (H100 = 1), matched on its nvidia-smi name; unknown cards count as 0.2
GPU_SPEED = (("H200", 1.1), ("H100", 1.0), ("A100", 0.55), ("L40S", 0.5), ("L40", 0.45), ("4090", 0.6),
             ("A6000", 0.35), ("A10G", 0.22), ("A10", 0.22), ("L4", 0.16), ("T4", 0.06))
OFFLOAD_PENALTY = 2.5            # weights streamed from RAM when the model does not fit the card
REF_UNIT = 720 * 1280 * 81 * 20  # pixels x frames x steps of the reference chunk
BUDGET_H = 6.0                   # the whole pass, hours (section "budget_h", WORLDKIT_REALISM_BUDGET_H)
# Step-distilled LoRA for Wan 2.1 14B (lightx2v, Apache-2.0, extracted by Kijai): 6 steps at cfg 1 instead of 20 at
# cfg 5, ~3x faster per chunk with VACE; "accel": "auto" uses it with the 14B models when ComfyUI has the file.
ACCEL = {"lightx2v": {"lora": "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank32_bf16.safetensors",
                      "url": "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Lightx2v/"
                             "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank32_bf16.safetensors",
                      "models": ("wan21-vace-14b", "wan21-vace-14b-fp8"), "strength": 1.0, "steps": 6, "cfg": 1.0,
                      "sampler": "euler", "scheduler": "simple", "licence": "Apache-2.0"}}


def gpu_name():
    """The largest card's name: $WORLDKIT_GPU_NAME, else nvidia-smi, else None."""
    if os.environ.get("WORLDKIT_GPU_NAME"):
        return os.environ["WORLDKIT_GPU_NAME"]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=10).stdout.strip().splitlines()
        return out[0].strip() if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def bench_path():
    return os.environ.get("WORLDKIT_REALISM_BENCH") or os.path.join(_find_tool("ComfyUI") or os.path.join(
        os.environ.get("WORLDKIT_TOOLS") or os.path.join(REPO, "tools"), "ComfyUI"), "realism_bench.json")


def _bench():
    try:
        return json.load(open(bench_path()))
    except (OSError, ValueError):
        return {}


def speed_of(gpu):
    """Relative speed of `gpu` (H100 = 1): measured on this card (calibrate) > GPU_SPEED by name > 0.2."""
    b = _bench().get(gpu or "")
    if b and b.get("speed"):
        return float(b["speed"])
    name = (gpu or "").upper()
    return next((v for k, v in GPU_SPEED if k.upper() in name), 0.2)


def chunk_seconds(model, gpu, width, height, length, steps, offload=False):
    """Estimated seconds for one chunk."""
    unit = width * height * length * steps / REF_UNIT
    return COST_H100_S[model] * unit / speed_of(gpu) * (OFFLOAD_PENALTY if offload else 1.0)


def calibrate(gpu, model, seconds, width, height, length, steps, offload=False):
    """Store this card's measured speed from one chunk it ran (realism_bench.json); returns the speed."""
    unit = width * height * length * steps / REF_UNIT
    speed = COST_H100_S[model] * unit * (OFFLOAD_PENALTY if offload else 1.0) / max(1.0, seconds)
    b = _bench()
    b[gpu or "unknown"] = {"speed": round(speed, 4), "model": model, "seconds": round(seconds, 1), "offload": offload,
                           "chunk": [width, height, length, steps], "date": time.strftime("%Y-%m-%d")}
    os.makedirs(os.path.dirname(bench_path()), exist_ok=True)
    with open(bench_path(), "w") as fh:
        json.dump(b, fh, indent=1)
    return speed


def accel_for(model, accel="auto", available=True):
    """The acceleration (ACCEL entry name) a model runs with, or None."""
    if accel in (None, "none", False):
        return None
    for name, a in ACCEL.items():
        if (accel == "auto" or accel == name) and model in a["models"] and available:
            return name
    return None


def choose_model(n_chunks, vram_gb, gpu, size=(720, 1280), length=81, steps=20, budget_h=None, accel="auto",
                 accel_available=True):
    """(model, offload, estimated hours, rows): in quality order, the first model the card can hold (offload
    allowed) whose whole pass fits `budget_h`; else the fastest. rows: [(model, offload, accel, hours)]."""
    budget_h = float(budget_h if budget_h is not None else os.environ.get("WORLDKIT_REALISM_BUDGET_H", BUDGET_H))
    rows = []
    for m in QUALITY_ORDER:
        need = MODELS[m]["vram_gb"]
        budget_vram = (vram_gb or 0) - max(1.5, 0.1 * (vram_gb or 0))
        if vram_gb and need > vram_gb:
            continue
        off = bool(vram_gb) and need > budget_vram
        ac = accel_for(m, accel, accel_available)
        st = ACCEL[ac]["steps"] if ac else steps
        h = n_chunks * chunk_seconds(m, gpu, size[0], size[1], length, st, off) / 3600.0
        rows.append((m, off, ac, h))
    if not rows:
        return QUALITY_ORDER[-1], False, None, []
    fit = [r for r in rows if r[3] <= budget_h]
    best = fit[0] if fit else min(rows, key=lambda r: r[3])
    return best[0], best[1], best[3], rows


DEFAULTS = {"model": "auto", "workflow": "depth", "control": "depth", "prompt": "", "style": "",
            "negative": NEGATIVE, "strength": 0.35, "people": 0.6, "vace_strength": 1.0, "steps": 20, "cfg": 5.0,
            "seed": 1, "shift": 8.0, "sampler": "uni_pc", "scheduler": "simple", "width": 720, "height": 1280,
            "fps": 16, "window": 81, "overlap": 8, "ref": "middle", "pose_resolution": 512, "upscale": True,
            "enabled": True, "preset": None, "qa": QA, "accel": "auto", "shutter": "auto"}
PRESET_KEYS = ("model", "workflow", "control", "prompt", "style", "negative", "strength", "people", "vace_strength",
               "steps", "cfg", "seed", "shift", "sampler", "scheduler", "width", "height", "accel")
# what changes the generated pixels (the cache key); qa, upscale, enabled and preset do not
AI_KEYS = PRESET_KEYS + ("fps", "window", "overlap", "pose_resolution")
_TYPES = {"model": str, "workflow": str, "control": str, "prompt": str, "style": str, "negative": str,
          "strength": float, "people": float, "vace_strength": float, "steps": int, "cfg": float, "seed": int,
          "shift": float, "sampler": str, "scheduler": str, "width": int, "height": int, "fps": float, "window": int,
          "accel": str,
          "overlap": int, "ref": (str, int), "pose_resolution": int, "upscale": bool, "enabled": bool,
          "shutter": (str, float),
          "preset": (str, type(None)), "qa": dict}
_QA_TYPES = {"track": (str, type(None)), "max_drift_px": float, "min_contrast": float, "min_match": float,
             "max_flicker": float, "sample_every": int}
SECTION_KEYS = ("model", "workflow", "defaults", "shots", "qa", "server", "budget_h")


def log(*a):
    print("[realism]", *a, flush=True)


def _typed(v, t):
    ts = t if isinstance(t, tuple) else (t,)
    if float in ts and isinstance(v, int) and not isinstance(v, bool):
        return True
    if bool not in ts and isinstance(v, bool):
        return False
    return isinstance(v, ts)


def _check_settings(d, where, errs, partial=True):
    for k, v in d.items():
        if k not in _TYPES:
            sug = difflib.get_close_matches(k, list(_TYPES), 1)
            errs.append(f"{where}.{k}: unknown key" + (f" (did you mean {sug[0]!r}?)" if sug else ""))
            continue
        if not _typed(v, _TYPES[k]):
            errs.append(f"{where}.{k}: expected {getattr(_TYPES[k], '__name__', _TYPES[k])}, got {type(v).__name__}")
            continue
        if k in ("strength", "people", "vace_strength") and not 0 <= v <= 1 + (k == "vace_strength") * 9:
            errs.append(f"{where}.{k}: {v} out of range")
        if k == "model" and v not in MODELS and v != "auto":
            errs.append(f"{where}.model: {v!r} not in {', '.join(MODELS)}")
        if k == "workflow" and v not in TEMPLATES and not v.endswith(".json"):
            errs.append(f"{where}.workflow: {v!r} (use {', '.join(TEMPLATES)} or a .json template path)")
        if k == "control" and v not in ("depth", "lineart", "normal"):
            errs.append(f"{where}.control: {v!r} (depth, lineart or normal)")
        if k == "window" and (v < 5 or (v - 1) % 4):
            errs.append(f"{where}.window: {v} must be 4n+1 (Wan), e.g. 81")
        if k in ("width", "height") and v % 16:
            errs.append(f"{where}.{k}: {v} must be a multiple of 16")
        if k in ("steps", "fps") and v <= 0:
            errs.append(f"{where}.{k}: must be > 0")
        if k == "shutter" and (v != "auto" if isinstance(v, str) else not 0 <= v <= 360):
            errs.append(f"{where}.shutter: {v!r} (\"auto\" or degrees 0..360)")
        if k == "preset" and v is not None and not v.startswith("realism_preset/"):
            errs.append(f"{where}.preset: {v!r} must be realism_preset/<name>[@version]")
        if k == "ref" and isinstance(v, str) and v not in ("middle", "first", "last") and "/" not in v \
                and not v.lower().endswith((".png", ".jpg", ".jpeg")):
            errs.append(f"{where}.ref: {v!r} (middle, first, last, a frame number, an image path or texture/<name>)")
        if k == "qa":
            for q, qv in v.items():
                if q not in _QA_TYPES:
                    errs.append(f"{where}.qa.{q}: unknown key")
                elif not _typed(qv, _QA_TYPES[q]):
                    errs.append(f"{where}.qa.{q}: expected {_QA_TYPES[q]}")
    if "overlap" in d and "window" in d and not 0 <= d["overlap"] < d["window"] - 4:
        errs.append(f"{where}.overlap: must be in 0..window-5")


def validate(sec):
    """Problems in a realism section (list of 'path: message'); [] when it is valid. reelspec has no schema for
    it, so it lives here (worldkit.plugins.realism calls it when a video spec compiles)."""
    errs = []
    if sec is None:
        return []
    if not isinstance(sec, dict):
        return ["realism: a mapping"]
    for k in sec:
        if k not in SECTION_KEYS:
            sug = difflib.get_close_matches(k, SECTION_KEYS, 1)
            errs.append(f"realism.{k}: unknown key" + (f" (did you mean {sug[0]!r}?)" if sug else ""))
    top = {k: sec[k] for k in ("model", "workflow", "qa") if sec.get(k) is not None}
    _check_settings(top, "realism", errs)
    if not isinstance(sec.get("defaults") or {}, dict):
        errs.append("realism.defaults: a mapping")
    else:
        _check_settings(sec.get("defaults") or {}, "realism.defaults", errs)
    shots = sec.get("shots") or {}
    if not isinstance(shots, dict):
        errs.append("realism.shots: a mapping shot id -> settings")
    else:
        for sid, s in shots.items():
            if not isinstance(s, dict):
                errs.append(f"realism.shots.{sid}: a mapping")
            else:
                _check_settings(s, f"realism.shots.{sid}", errs)
    return errs


def section(spec):
    """The realism section of a reel spec (path or dict): top-level "realism" or "post.realism"."""
    d = json.load(open(spec)) if isinstance(spec, str) else (spec or {})
    return d.get("realism") or (d.get("post") or {}).get("realism") or {}


def _library():
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from worldkit import library
    return library


def needed_files(spec=None, env=None):
    """The weight files this pass may load (cloud.py launch: the machine pulls only these from the model cache): the
    text encoder, the VAE, every candidate model (the run picks one per card at its start) and the speed-up LoRA."""
    out = [CLIP, VAE]
    for m in MODELS.values():
        out += [u for u in m["unet"] if u not in out]
    out += [a["lora"] for a in ACCEL.values() if a["lora"] not in out]
    return out


def settings_for(sec, sid):
    """Merged settings of one shot (see the module docstring for the order)."""
    s = copy.deepcopy(DEFAULTS)
    shot = dict((sec.get("shots") or {}).get(sid) or {})
    for k in ("model", "workflow"):
        if k in sec:
            s[k] = sec[k]
    layers = [sec.get("defaults") or {}]
    preset = shot.get("preset") or (sec.get("defaults") or {}).get("preset")
    if preset:
        layers.append({k: v for k, v in _library().get(preset).get("params", {}).items() if k in _TYPES})
    layers.append(shot)
    qa = dict(QA, **(sec.get("qa") or {}))
    for layer in layers:
        for k, v in layer.items():
            if k == "qa":
                qa.update(v)
            else:
                s[k] = v
    s["qa"], s["preset"] = qa, preset
    if s.get("model") == "auto":                                    # the best model this GPU can hold
        s["model"], s["offload"] = pick_model(gpu_vram_gb())
    return s


# ------------------------------------------------------------------ images (ffmpeg, or pure Python for small ones)
class Img:
    def __init__(self, w, h, rgb):
        self.w, self.h, self.rgb = w, h, rgb                # rgb: bytes / bytearray, w*h*3

    def luma(self):
        p = self.rgb
        return [(p[i] * 54 + p[i + 1] * 183 + p[i + 2] * 19) >> 8 for i in range(0, len(p), 3)]


def png_size(path):
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: not a PNG")
    return struct.unpack(">II", head[16:24])


def write_png(path, w, h, rgb, ch=3):
    """8-bit PNG (ch 1 = gray, 3 = RGB) from raw bytes."""
    stride = w * ch
    raw = b"".join(b"\x00" + bytes(rgb[y * stride:(y + 1) * stride]) for y in range(h))

    def chunk(k, b):
        return struct.pack(">I", len(b)) + k + b + struct.pack(">I", zlib.crc32(k + b) & 0xFFFFFFFF)
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, {1: 0, 3: 2}[ch], 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _png_decode(path):
    data = open(path, "rb").read()
    pos, idat = 8, []
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            w, h, depth, ctype, _, _, inter = struct.unpack(">IIBBBBB", body)
            if inter or ctype == 3:
                raise ValueError(f"{path}: interlaced or palette PNG (install ffmpeg)")
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
        pos += 12 + n
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    bpp = ch * depth // 8
    raw = zlib.decompress(b"".join(idat))
    stride = w * bpp
    prev = bytearray(stride)
    out = bytearray()
    for y in range(h):
        ft = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - bpp] if i >= bpp else 0
            b = prev[i]
            if ft == 1:
                line[i] = (line[i] + a) & 255
            elif ft == 2:
                line[i] = (line[i] + b) & 255
            elif ft == 3:
                line[i] = (line[i] + ((a + b) >> 1)) & 255
            elif ft == 4:
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        out += line
        prev = line
    step = depth // 8
    rgb = bytearray(w * h * 3)
    for k in range(w * h):
        base = k * bpp
        if ch in (1, 2):
            rgb[k * 3:k * 3 + 3] = bytes((out[base],)) * 3
        else:
            rgb[k * 3:k * 3 + 3] = bytes((out[base], out[base + step], out[base + 2 * step]))
    return Img(w, h, rgb)


def _resize(img, w, h):
    if (img.w, img.h) == (w, h):
        return img
    out = bytearray(w * h * 3)
    for y in range(h):
        sy = min(img.h - 1, int((y + 0.5) * img.h / h))
        for x in range(w):
            sx = min(img.w - 1, int((x + 0.5) * img.w / w))
            j = (sy * img.w + sx) * 3
            out[(y * w + x) * 3:(y * w + x) * 3 + 3] = img.rgb[j:j + 3]
    return Img(w, h, out)


def load(path, size=None):
    """An Img (RGB) of `path`, resized to size=(w, h) when given."""
    ff = _ffmpeg()
    if ff:
        w, h = size or png_size(path)
        raw = subprocess.run([ff, "-v", "error", "-i", path, "-vf", f"scale={w}:{h}:flags=area", "-frames:v", "1",
                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        return Img(w, h, raw)
    img = _png_decode(path)
    return _resize(img, *size) if size else img


def convert(src, dst, size, levels=None):
    """src -> dst (8-bit RGB PNG at size). levels=(lo, hi): a gray mask mapped from 0..1 to lo..hi."""
    ff = _ffmpeg()
    if ff:
        vf = f"scale={size[0]}:{size[1]}:flags=lanczos,format=rgb24"
        if levels:
            lo, hi = levels
            vf += f",lutrgb=r='{lo * 255:.3f}+val*{hi - lo:.5f}':g='{lo * 255:.3f}+val*{hi - lo:.5f}'" \
                  f":b='{lo * 255:.3f}+val*{hi - lo:.5f}'"
        subprocess.run([ff, "-v", "error", "-y", "-i", src, "-vf", vf, "-frames:v", "1", dst], check=True)
        return dst
    img = load(src, size)
    rgb = img.rgb
    if levels:
        lo, hi = levels
        rgb = bytes(min(255, int(round(lo * 255 + v * (hi - lo)))) for v in rgb)
    write_png(dst, img.w, img.h, rgb)
    return dst


def solid(dst, size, value):
    """A flat gray frame (value 0..1)."""
    v = max(0, min(255, int(round(value * 255))))
    write_png(dst, size[0], size[1], bytes((v,)) * (size[0] * size[1]), ch=1)
    return dst


def blend(a, b, dst, t, size):
    """dst = a * (1 - t) + b * t."""
    ff = _ffmpeg()
    if ff:
        subprocess.run([ff, "-v", "error", "-y", "-i", b, "-i", a, "-filter_complex",
                        f"[0]scale={size[0]}:{size[1]},format=gbrp[t];[1]scale={size[0]}:{size[1]},format=gbrp[u];"
                        f"[t][u]blend=all_mode=normal:all_opacity={t:.4f},format=rgb24", "-frames:v", "1", dst],
                       check=True)
        return dst
    ia, ib = load(a, size), load(b, size)
    write_png(dst, size[0], size[1], bytes(int(round(x * (1 - t) + y * t)) for x, y in zip(ia.rgb, ib.rgb)))
    return dst


_HASHES = {}


def file_hash(path):
    if not path or not os.path.exists(path):
        return "-"
    st = os.stat(path)
    k = (path, st.st_size, st.st_mtime_ns)
    if k not in _HASHES:
        h = hashlib.sha1()
        with open(path, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        _HASHES[k] = h.hexdigest()
    return _HASHES[k]


# ------------------------------------------------------------------ shot inventory, timeline and chunks
FRAME = re.compile(r"^f_(\d+)\.png$")


def frames_in(d):
    """{frame number: path} of f_####.png in d."""
    if not os.path.isdir(d):
        return {}
    return {int(m.group(1)): os.path.join(d, f) for f in os.listdir(d) for m in [FRAME.match(f)] if m}


def shot_dirs(path, only=None):
    """[(shot id, dir)]: `path` itself when it holds frames/, else its sub-folders that do."""
    path = os.path.abspath(path)
    if os.path.isdir(os.path.join(path, "frames")):
        found = [(os.path.basename(path), path)]
    else:
        found = sorted((d, os.path.join(path, d)) for d in os.listdir(path)
                       if os.path.isdir(os.path.join(path, d, "frames")))
    return [(s, d) for s, d in found if not only or s in only]


def timeline(nums, fps_src, fps=16.0, first=None, last=None):
    """(first, [source frame numbers]): the model's frames, on a UNIFORM grid of the rendered frames.

    The grid step is the rendered spacing times the whole number closest to (render rate / fps): every model frame
    is a real rendered frame and two model frames are always the same time apart (30 fps, every frame or every 2nd
    -> 15 fps; 60 -> 15; 24 -> 12). The old rule (nearest rendered frame at exactly 16 fps) stepped 1 or 2 frames
    and, on an every-2nd render, repeated a frame every 8: a stall every 0.5 s in every shot (measured on the pyramid
    reel, 2026-12-05). A grid frame that failed to render takes its nearest neighbour (see grid_step()).
    Sparse frames (look stills far below the model's rate) keep nearest picks at `fps`: holds, not fast motion."""
    nums = sorted(nums)
    first = nums[0] if first is None else first
    last = nums[-1] if last is None else last
    inside = [n for n in nums if first <= n <= last]
    diffs = [b - a for a, b in zip(inside, inside[1:])]
    base = min(diffs) if diffs else 1
    if fps_src / base >= 0.6 * fps:                                # a video: uniform grid
        k = base * max(1, round(fps_src / base / fps))
        grid = range(first, last + 1, k)
    else:                                                          # sparse stills: nearest picks at `fps`
        n = int(math.floor((last - first) / fps_src * fps + 1e-6)) + 1
        grid = [first + i * fps_src / fps for i in range(n)]
    out = []
    for t in grid:
        j = bisect.bisect_left(inside, t)
        cand = [inside[k_] for k_ in (j - 1, j) if 0 <= k_ < len(inside)]
        out.append(min(cand, key=lambda x: (abs(x - t), x)))
    return first, out


def grid_step(src):
    """Source frames between two model frames when the timeline is uniform, else None (sparse or a hole)."""
    d = {b - a for a, b in zip(src, src[1:])}
    return d.pop() if len(d) == 1 and min(d) > 0 else None


def plan_chunks(n, window=81, overlap=8):
    """[{i, start, valid, length, keep}]: windows of `window` frames, each starting `overlap` frames before the
    previous one ends (keep = frames taken from the previous chunk); the last one is shortened to the next 4n+1
    length (padded with its last frame; the padding is dropped)."""
    chunks, s = [], 0
    while n > 0:
        valid = min(window, n - s)
        length = valid + (-(valid - 1)) % 4
        chunks.append({"i": len(chunks), "start": s, "valid": valid, "length": length, "keep": overlap if chunks else 0})
        if s + valid >= n:
            break
        s += window - overlap
    return chunks


# ------------------------------------------------------------------ ComfyUI client
class ComfyError(RuntimeError):
    pass


class Comfy:
    """Headless ComfyUI over HTTP: POST /prompt, poll GET /history/<id>, GET /view, GET /object_info."""

    def __init__(self, url="http://127.0.0.1:8188", timeout=3 * 3600, poll=2.0):
        self.url, self.timeout, self.poll, self.client_id = url.rstrip("/"), timeout, poll, uuid.uuid4().hex

    def _req(self, path, body=None, raw=False):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data,
                                     headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                out = r.read()
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")
            raise ComfyError(f"{path}: HTTP {e.code}: {msg[:2000]}") from None
        except urllib.error.URLError as e:
            raise ComfyError(f"ComfyUI not reachable at {self.url} ({e.reason}): start it with `realism.py serve`") \
                from None
        return out if raw else json.loads(out or b"{}")

    def alive(self):
        try:
            self._req("/system_stats")
            return True
        except ComfyError:
            return False

    def object_info(self):
        return self._req("/object_info")

    def submit(self, prompt):
        r = self._req("/prompt", {"prompt": prompt, "client_id": self.client_id})
        if r.get("node_errors"):
            raise ComfyError(f"workflow rejected: {json.dumps(r['node_errors'])[:2000]}")
        return r["prompt_id"]

    def wait(self, pid, label=""):
        t0 = time.time()
        while time.time() - t0 < self.timeout:
            h = self._req(f"/history/{pid}")
            if pid in h:
                st = h[pid].get("status") or {}
                if st.get("status_str") == "error":
                    msgs = [m for m in st.get("messages", []) if m and m[0] == "execution_error"]
                    raise ComfyError(f"{label}: ComfyUI execution error {json.dumps(msgs)[:2000]}")
                if st.get("completed", True):
                    return h[pid]
            time.sleep(self.poll)
        raise ComfyError(f"{label}: no result after {self.timeout} s")

    def fetch(self, img, dest):
        q = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img.get("subfolder", ""),
                                    "type": img.get("type", "output")})
        with open(dest, "wb") as fh:
            fh.write(self._req(f"/view?{q}", raw=True))
        return dest


def load_template(workflow):
    path = workflow if workflow.endswith(".json") else os.path.join(WORKFLOWS, TEMPLATES[workflow])
    with open(path) as fh:
        text = fh.read()
    return json.loads(text), text


_PH = re.compile(r"\{\{(\w+)\}\}")


def fill(template, values):
    """The API prompt: every "{{name}}" string replaced by values[name] (typed when the whole string is one
    placeholder). KeyError for a placeholder without a value."""
    def sub(v):
        if isinstance(v, str):
            m = _PH.fullmatch(v)
            if m:
                return values[m.group(1)]
            return _PH.sub(lambda mm: str(values[mm.group(1)]), v)
        if isinstance(v, dict):
            return {k: sub(x) for k, x in v.items()}
        if isinstance(v, list):
            return [sub(x) for x in v]
        return v
    return sub(template["prompt"])


def with_lora(prompt, lora, strength=1.0, unet_node="1"):
    """A LoraLoaderModelOnly between the UNET loader and everything that used it (the step-distilled LoRA)."""
    wf = copy.deepcopy(prompt)
    nid = "8"
    while nid in wf:
        nid = str(int(nid) + 100)
    for node in wf.values():
        for k, v in node["inputs"].items():
            if isinstance(v, list) and len(v) == 2 and v[0] == unet_node and v[1] == 0:
                node["inputs"][k] = [nid, 0]
    wf[nid] = {"class_type": "LoraLoaderModelOnly",
               "inputs": {"model": [unet_node, 0], "lora_name": lora, "strength_model": strength}}
    return wf


def preflight(client, template, model):
    """Check the server has every node class and the model files; returns the unet / clip / vae names to use."""
    info = client.object_info()
    missing = sorted({n["class_type"] for n in template["prompt"].values() if n["class_type"] not in info})
    if missing:
        packs = {template["meta"].get("custom_nodes", {}).get(m, "a newer ComfyUI") for m in missing}
        raise ComfyError(f"ComfyUI lacks nodes {missing}: install {sorted(packs)} "
                         f"(scripts/gpu_cloud_setup.sh --with-comfyui) or update ComfyUI")

    def options(cls, key):
        try:
            return info[cls]["input"]["required"][key][0]
        except (KeyError, IndexError, TypeError):
            return None
    m = MODELS[model]
    unets = options("UNETLoader", "unet_name")
    unet = next((u for u in m["unet"] if unets is None or u in unets), None)
    if unet is None:
        raise ComfyError(f"model {model}: none of {m['unet']} in ComfyUI models/diffusion_models "
                         f"(scripts/gpu_cloud_setup.sh --with-wan / --with-wan-14b-fp8)")
    for cls, key, name in (("CLIPLoader", "clip_name", CLIP), ("VAELoader", "vae_name", VAE)):
        opts = options(cls, key)
        if opts is not None and name not in opts:
            raise ComfyError(f"{name} missing from ComfyUI ({cls}): scripts/gpu_cloud_setup.sh --with-wan")
    dtype = m["weight_dtype"] if "fp16" in unet else "default"     # a pre-quantised file loads as it is
    loras = options("LoraLoaderModelOnly", "lora_name") or []
    return {"unet": unet, "clip": CLIP, "vae": VAE, "weight_dtype": dtype,
            "loras": [a["lora"] for a in ACCEL.values() if a["lora"] in loras]}


# ------------------------------------------------------------------ QA
def _crop(lum, w, h, cx, cy, r):
    out = []
    for y in range(cy - r, cy + r + 1):
        yy = min(h - 1, max(0, y))
        out += [lum[yy * w + min(w - 1, max(0, x))] for x in range(cx - r, cx + r + 1)]
    return out


def _stats(v):
    n = len(v)
    m = sum(v) / n
    var = sum((x - m) ** 2 for x in v) / n
    return m, math.sqrt(var)


def locate(ref_lum, ai_lum, w, h, cx, cy, r, search):
    """Where the 3D patch around (cx, cy) best matches in the AI frame (normalised cross-correlation within
    +-search px): (dx, dy, ncc, contrast ratio of the AI patch at the match vs the 3D patch)."""
    t = _crop(ref_lum, w, h, cx, cy, r)
    tm, ts = _stats(t)
    if ts < 1e-6:
        return 0, 0, 0.0, 0.0
    tz = [x - tm for x in t]
    best = (-2.0, 0, 0, 0.0)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            p = _crop(ai_lum, w, h, cx + dx, cy + dy, r)
            pm, ps = _stats(p)
            if ps < 1e-6:
                continue
            ncc = sum(a * (b - pm) for a, b in zip(tz, p)) / (len(p) * ts * ps)
            if ncc > best[0] or (ncc == best[0] and dx * dx + dy * dy < best[1] ** 2 + best[2] ** 2):
                best = (ncc, dx, dy, ps / ts)
    return best[1], best[2], best[0], best[3]


def load_tracks(shot_dir):
    p = os.path.join(shot_dir, "tracks.json")
    return json.load(open(p)) if os.path.exists(p) else None


def drift_check(pairs, tracks, qa, beauty_h, work_h=320):
    """pairs: [(source frame number, 3D image path, AI image path)]. Returns {ok, frames, p90_drift_px,
    median_contrast, median_match, reasons}. Drift in beauty pixels."""
    res = {"ok": True, "frames": 0, "p90_drift_px": 0.0, "median_contrast": None, "median_match": None,
           "reasons": []}
    if not tracks or not tracks.get("tracks"):
        res["reasons"].append("no tracks.json: drift not checked")
        return res
    name = qa.get("track") or sorted(tracks["tracks"])[0]
    tr = tracks["tracks"].get(name)
    if tr is None:
        res["reasons"].append(f"track {name!r} not in tracks.json: drift not checked")
        return res
    th = tracks.get("res", [1080, 1920])[1]
    work_h = min(work_h, beauty_h)
    drifts, contr, match = [], [], []
    for num, ref, ai in pairs:
        v = tr["frames"].get(str(num))
        if not v or not v[4] or v[0] is None:
            continue
        w, h = png_size(ref)
        ww = max(8, round(work_h * w / h))
        a, b = load(ref, (ww, work_h)).luma(), load(ai, (ww, work_h)).luma()
        r = int(max(3, min(16, v[3] * work_h / th)))
        search = max(2, int(math.ceil(qa["max_drift_px"] * 2 * work_h / beauty_h)))
        dx, dy, ncc, c = locate(a, b, ww, work_h, int(v[0] * ww), int(v[1] * work_h), r, search)
        drifts.append(math.hypot(dx, dy) * beauty_h / work_h)
        contr.append(c)
        match.append(ncc)
    res["frames"] = len(drifts)
    if not drifts:
        res["reasons"].append(f"track {name!r} not in view: drift not checked")
        return res
    drifts.sort()
    res["p90_drift_px"] = round(drifts[min(len(drifts) - 1, int(0.9 * len(drifts)))], 1)
    res["median_contrast"] = round(sorted(contr)[len(contr) // 2], 3)
    res["median_match"] = round(sorted(match)[len(match) // 2], 3)
    if res["p90_drift_px"] > qa["max_drift_px"]:
        res["reasons"].append(f"{name} drifts {res['p90_drift_px']} px > {qa['max_drift_px']}")
    if res["median_contrast"] < qa["min_contrast"]:
        res["reasons"].append(f"{name} contrast x{res['median_contrast']} < {qa['min_contrast']} (mark lost)")
    if res["median_match"] < qa["min_match"]:
        res["reasons"].append(f"{name} not found (match {res['median_match']} < {qa['min_match']})")
    res["ok"] = not any(("drifts" in x or "contrast" in x or "not found" in x) for x in res["reasons"])
    return res


def flicker(paths, joins, size=(64, 114)):
    """Mean absolute luma step between consecutive frames: (worst join step / median step, steps)."""
    lums = [load(p, size).luma() for p in paths]
    steps = [sum(abs(a - b) for a, b in zip(lums[i], lums[i + 1])) / len(lums[i]) for i in range(len(lums) - 1)]
    if not steps:
        return 0.0, steps
    inner = sorted(s for i, s in enumerate(steps) if i not in joins) or sorted(steps)
    med = max(0.25, inner[len(inner) // 2])
    worst = max((steps[i] for i in joins if 0 <= i < len(steps)), default=0.0)
    return round(worst / med, 2), steps


def contact_sheet(rows, dst, tile=(180, 320), gap=4, marks=None):
    """A/B sheet: rows of (3D path, AI path), two pairs per row; marks: {(row, col): (x, y)} 0..1 crosses."""
    tw, th = tile
    cols = 4
    nrow = (len(rows) + 1) // 2
    W, H = cols * tw + (cols + 1) * gap, nrow * th + (nrow + 1) * gap
    canvas = bytearray(b"\x18\x18\x18" * (W * H))
    for k, (a, b) in enumerate(rows):
        for j, p in enumerate((a, b)):
            col, row = (k % 2) * 2 + j, k // 2
            img = load(p, tile)
            x0, y0 = gap + col * (tw + gap), gap + row * (th + gap)
            for y in range(th):
                o = ((y0 + y) * W + x0) * 3
                canvas[o:o + tw * 3] = img.rgb[y * tw * 3:(y + 1) * tw * 3]
            m = (marks or {}).get(k)
            if m:
                cx, cy = x0 + int(m[0] * tw), y0 + int(m[1] * th)
                for d in range(-6, 7):
                    for (x, y) in ((cx + d, cy), (cx, cy + d)):
                        if x0 <= x < x0 + tw and y0 <= y < y0 + th:
                            canvas[(y * W + x) * 3:(y * W + x) * 3 + 3] = b"\xff\x30\x30"
    write_png(dst, W, H, canvas)
    return dst


# ------------------------------------------------------------------ one shot
# ------------------------------------------------------------------ exact skeletons (worldkit.passes.write_pose)
POSE_LIMBS = ((1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
              (1, 0), (0, 14), (14, 16), (0, 15), (15, 17))                 # OpenPose COCO-18 limbs (0-based)
POSE_COLORS = ((255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
               (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
               (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85))


def load_pose(shot_dir):
    """OUT/<shot>/passes/pose.json frames {frame: [person]} or None."""
    p = os.path.join(shot_dir, "passes", "pose.json")
    try:
        return json.load(open(p))["frames"]
    except (OSError, ValueError, KeyError):
        return None


def draw_pose(people, w, h):
    """RGB bytes of OpenPose-style skeletons (black background, limbs at 60 % of their colour, joints full), drawn
    far to near; limb width follows the detector's look (4 px at 512) but never thicker than the person allows."""
    buf = bytearray(w * h * 3)

    def disc_seg(x0, y0, x1, y1, r, col):
        bx0, bx1 = max(0, int(min(x0, x1) - r)), min(w - 1, int(max(x0, x1) + r) + 1)
        by0, by1 = max(0, int(min(y0, y1) - r)), min(h - 1, int(max(y0, y1) + r) + 1)
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy or 1e-9
        r2 = r * r
        px = bytes(col)
        for y in range(by0, by1 + 1):
            row = y * w
            for x in range(bx0, bx1 + 1):
                t = ((x - x0) * dx + (y - y0) * dy) / L2
                t = 0.0 if t < 0 else 1.0 if t > 1 else t
                ex, ey = x - (x0 + t * dx), y - (y0 + t * dy)
                if ex * ex + ey * ey <= r2:
                    i = (row + x) * 3
                    buf[i:i + 3] = px

    base = 4.0 * min(w, h) / 512.0
    for person in people:
        k = person["k"]
        hp = person.get("h", 400.0) * h / 1920.0                       # the person's height on this canvas
        r = max(1.0, min(base / 2, hp / 60.0))
        pts = [None if q is None else (q[0] * w, q[1] * h) for q in k]
        for i, (a, b) in enumerate(POSE_LIMBS):
            if pts[a] is not None and pts[b] is not None:
                c = POSE_COLORS[i]
                disc_seg(pts[a][0], pts[a][1], pts[b][0], pts[b][1], r, tuple(int(v * 0.6) for v in c))
        for i, q in enumerate(pts):
            if q is not None:
                disc_seg(q[0], q[1], q[0], q[1], r * 1.4, POSE_COLORS[i])
    return bytes(buf)


def pose_png(poses, frame, size, cache_dir):
    """The skeleton image of `frame` at `size` (cached; black when nobody is big enough)."""
    os.makedirs(cache_dir, exist_ok=True)
    dst = os.path.join(cache_dir, f"f_{frame:04d}_{size[0]}x{size[1]}.png")
    if not os.path.exists(dst):
        write_png(dst, size[0], size[1], draw_pose(poses.get(str(frame), []), size[0], size[1]))
    return dst


def _link(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _ref_image(s, beauty, spec_dir):
    r = s["ref"]
    if isinstance(r, int):
        return beauty[min(beauty, key=lambda n: abs(n - r))]
    if r in ("middle", "first", "last"):
        nums = sorted(beauty)
        return beauty[{"first": nums[0], "last": nums[-1], "middle": nums[len(nums) // 2]}[r]]
    if r.startswith("texture/"):
        it = _library().get(r)
        return it.path(next(f for f in it["files"] if f.lower().endswith((".png", ".jpg", ".jpeg"))))
    return r if os.path.isabs(r) else os.path.join(spec_dir, r)


def _credit(shot_dir, sid, s, n_ai, n_fb):
    p = os.path.join(shot_dir, "CREDITS.md")
    text = open(p).read() if os.path.exists(p) else ""
    text = re.sub(rf"\n?<!-- {CREDIT_TAG}:begin -->.*?<!-- {CREDIT_TAG}:end -->\n?", "\n", text, flags=re.S).rstrip()
    if n_ai:
        text += (f"\n\n<!-- {CREDIT_TAG}:begin -->\n## AI-enhanced\n"
                 f"- Shot {sid}: AI realism pass (video-to-video) with Wan 2.1 VACE ({s['model']}, Apache-2.0) in "
                 f"ComfyUI (GPL-3.0), guided by our 3D render (depth, people mask, reference frame). Layout, camera "
                 f"and hero objects are ours; textures, faces and light are AI-enhanced. {n_ai} chunk(s) AI-enhanced"
                 + (f", {n_fb} kept as the 3D render (QA fallback)" if n_fb else "") + f".\n<!-- {CREDIT_TAG}:end -->")
    with open(p, "w") as fh:
        fh.write(text.strip("\n") + "\n")
    return p


def run_shot(sid, shot_dir, sec, client=None, dry=False, spec_dir=".", force=False, allow_missing=False,
             keep_work=False, max_chunks=None):
    """Run (or plan, dry=True) the realism pass for one shot folder. Returns the summary dict."""
    s = settings_for(sec, sid)
    rdir = os.path.join(shot_dir, "realism")
    os.makedirs(rdir, exist_ok=True)
    summary = {"shot": sid, "dir": shot_dir, "dry_run": dry, "settings": {k: v for k, v in s.items() if k != "negative"},
               "chunks": [], "warnings": []}
    if not s["enabled"]:
        summary["skipped"] = "enabled: false"
        return summary
    beauty = frames_in(os.path.join(shot_dir, "frames"))
    if not beauty:
        raise SystemExit(f"{shot_dir}: no frames/f_####.png")
    meta = json.load(open(os.path.join(shot_dir, "scene.json"))) if os.path.exists(os.path.join(shot_dir, "scene.json")) else {}
    fps_src = float(meta.get("fps", 30))
    first, src = timeline(beauty, fps_src, s["fps"])
    n16 = len(src)
    step = grid_step(src)
    uniform = step is not None
    if step is None:                                               # sparse stills or a hole: approximate timing
        step = max(1, round(fps_src / s["fps"]))
        if len(src) > 1:
            summary["warnings"].append(f"frames not on a uniform grid: model frames by nearest pick, output x{step}")
    summary["fps_model"] = round(fps_src / step, 3)
    size = (s["width"], s["height"])
    bw, bh = png_size(beauty[first])
    controls = {k: frames_in(os.path.join(shot_dir, "passes", k)) for k in ("depth", "lineart", "normal", "people")}
    ctrl = controls[s["control"]]
    if not ctrl:
        msg = f"no passes/{s['control']}/ frames (render with worldkit.passes.enable): control = flat gray"
        if not (dry or allow_missing):
            raise SystemExit(f"{sid}: {msg}; pass --allow-missing-controls to run anyway")
        summary["warnings"].append(msg)
    if not controls["people"]:
        summary["warnings"].append("no passes/people/: one strength everywhere (people strength not applied)")
    chunks = plan_chunks(n16, s["window"], s["overlap"])
    if max_chunks:
        chunks = chunks[:max_chunks]
    poses = load_pose(shot_dir)
    if s["workflow"] == "depth_pose" and poses:                   # exact skeletons beat DWPose's guess
        s["workflow"] = "depth_rigpose"
        summary["settings"]["workflow"] = s["workflow"]
        summary["pose"] = "rig skeletons (passes/pose.json)"
    template, ttext = load_template(s["workflow"])
    names = {"unet": MODELS[s["model"]]["unet"][0], "clip": CLIP, "vae": VAE,
             "weight_dtype": MODELS[s["model"]]["weight_dtype"]}
    if client is not None and not dry:
        names = preflight(client, template, s["model"])
    ac = accel_for(s["model"], s.get("accel", "auto"),
                   available=(client is None or dry) or ACCEL.get("lightx2v", {}).get("lora") in names.get("loras", []))
    if ac:                                                         # the step-distilled sampler settings
        a_ = ACCEL[ac]
        s.update(steps=a_["steps"], cfg=a_["cfg"], sampler=a_["sampler"], scheduler=a_["scheduler"])
        summary["accel"] = ac
    summary["settings"]["steps"] = s["steps"]
    denoise = max(s["strength"], s["people"]) if controls["people"] else s["strength"]
    env_level = s["strength"] / denoise if denoise > 0 else 0.0
    ref = _ref_image(s, beauty, spec_dir)
    tracks = load_tracks(shot_dir)
    ai_set = {k: s[k] for k in AI_KEYS}
    base_key = hashlib.sha256(json.dumps([ai_set, names, ttext, file_hash(ref), bool(controls["people"])],
                                         sort_keys=True).encode()).hexdigest()
    cache, work = os.path.join(rdir, "cache"), os.path.join(rdir, "work")
    f16 = os.path.join(rdir, "frames16")
    os.makedirs(f16, exist_ok=True)

    def nearest(d, num):
        if not d:
            return None
        return d[num] if num in d else d[min(d, key=lambda k: abs(k - num))]

    used = {}                     # timeline index -> the frame this chunk used (AI or fallback), size W x H
    prev_key, prev_fb, n_ai, n_fb = "", False, 0, 0
    for c in chunks:
        idx = list(range(c["start"], c["start"] + c["valid"]))
        h = hashlib.sha256((base_key + prev_key + ("F" if prev_fb else "")).encode())
        for i in idx:
            for p in (beauty[src[i]], nearest(ctrl, src[i]), nearest(controls["people"], src[i])):
                h.update(file_hash(p).encode())
            if poses is not None:                                  # the skeletons are an input too
                h.update(json.dumps(poses.get(str(src[i]), []), sort_keys=True).encode())
        h.update(json.dumps(c, sort_keys=True).encode())
        key = h.hexdigest()[:24]
        cdir = os.path.join(cache, key)
        cinfo = {**c, "key": key, "cached": os.path.exists(os.path.join(cdir, "done.json")) and not force}
        wdir = os.path.join(work, f"c{c['i']:02d}")
        values = {**names, "prompt": ", ".join(x for x in (s["prompt"], s["style"]) if x), "negative": s["negative"],
                  "shift": s["shift"], "seed": s["seed"] + c["i"], "steps": s["steps"], "cfg": s["cfg"],
                  "sampler": s["sampler"], "scheduler": s["scheduler"], "width": size[0], "height": size[1],
                  "length": c["length"], "vace_strength": s["vace_strength"], "denoise": round(denoise, 3),
                  "pose_resolution": s["pose_resolution"], "prefix": f"realism/{sid}_{key}"}
        for k in ("control", "beauty", "vace_mask", "noise_mask", "ref", "people", "pose"):
            values[f"{k}_dir"] = os.path.join(wdir, k)
        wf = fill(template, values)
        if ac:
            wf = with_lora(wf, ACCEL[ac]["lora"], ACCEL[ac]["strength"])
        if dry:
            with open(os.path.join(rdir, f"chunk_{c['i']:02d}.workflow.json"), "w") as fh:
                json.dump(wf, fh, indent=1)
        need_inputs = not cinfo["cached"] and (not dry or c["i"] == 0)
        if need_inputs:                                            # prepare the chunk's input folders
            shutil.rmtree(wdir, ignore_errors=True)
            for k in ("control", "beauty", "vace_mask", "noise_mask", "ref", "people", "pose"):
                os.makedirs(os.path.join(wdir, k))
            convert(ref, os.path.join(wdir, "ref", "f_00000.png"), size)
            solid(os.path.join(wdir, "noise_mask", "f_00000.png"), size, 0.0)     # the reference latent: kept
            for j in range(c["length"]):
                i = idx[min(j, len(idx) - 1)]
                nm = f"f_{j:05d}.png"
                kept = j < c["keep"] and i in used
                if kept:                                           # continue from the previous chunk
                    for k in ("beauty", "control"):
                        _link(used[i], os.path.join(wdir, k, nm))
                    solid(os.path.join(wdir, "vace_mask", nm), size, 0.0)
                    solid(os.path.join(wdir, "noise_mask", f"f_{j + 1:05d}.png"), size, 0.0)
                    solid(os.path.join(wdir, "people", nm), size, 0.0)
                    solid(os.path.join(wdir, "pose", nm), size, 0.0)
                else:
                    if poses is not None:
                        _link(pose_png(poses, src[i], size, os.path.join(rdir, "pose")),
                              os.path.join(wdir, "pose", nm))
                    else:
                        solid(os.path.join(wdir, "pose", nm), size, 0.0)
                    convert(beauty[src[i]], os.path.join(wdir, "beauty", nm), size)
                    cp = nearest(ctrl, src[i])
                    (convert(cp, os.path.join(wdir, "control", nm), size) if cp
                     else solid(os.path.join(wdir, "control", nm), size, 0.5))
                    solid(os.path.join(wdir, "vace_mask", nm), size, 1.0)
                    pp = nearest(controls["people"], src[i])
                    if pp:
                        convert(pp, os.path.join(wdir, "noise_mask", f"f_{j + 1:05d}.png"), size, (env_level, 1.0))
                        convert(pp, os.path.join(wdir, "people", nm), size)
                    else:
                        solid(os.path.join(wdir, "noise_mask", f"f_{j + 1:05d}.png"), size, 1.0)
                        solid(os.path.join(wdir, "people", nm), size, 0.0)
        if dry:
            cinfo["status"] = "cached" if cinfo["cached"] else "would run"
            summary["chunks"].append(cinfo)
            prev_key, prev_fb = key, False
            continue
        if not cinfo["cached"]:
            t0 = time.time()
            pid = client.submit(wf)
            log(f"{sid} chunk {c['i'] + 1}/{len(chunks)}: frames {c['start']}-{c['start'] + c['valid'] - 1} "
                f"({c['length']} at {summary['fps_model']:g} fps) queued as {pid}")
            entry = client.wait(pid, f"{sid} chunk {c['i']}")
            imgs = (entry.get("outputs", {}).get(template["meta"]["save_node"]) or {}).get("images", [])
            if len(imgs) < c["valid"]:
                raise ComfyError(f"{sid} chunk {c['i']}: {len(imgs)} frames back, {c['length']} expected")
            tmp = cdir + ".part"
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
            for j, im in enumerate(sorted(imgs, key=lambda x: x["filename"])[:c["valid"]]):
                client.fetch(im, os.path.join(tmp, f"f_{j:05d}.png"))
            with open(os.path.join(tmp, "done.json"), "w") as fh:
                json.dump({"prompt_id": pid, "seconds": round(time.time() - t0, 1), "values": values}, fh, indent=1)
            shutil.rmtree(cdir, ignore_errors=True)
            os.rename(tmp, cdir)
            if not keep_work:
                shutil.rmtree(wdir, ignore_errors=True)
            cinfo["seconds"] = round(time.time() - t0, 1)
        ai = [os.path.join(cdir, f"f_{j:05d}.png") for j in range(c["valid"])]
        pairs = [(src[i], beauty[src[i]], ai[j]) for j, i in enumerate(idx)
                 if j >= c["keep"] and (j - c["keep"]) % max(1, s["qa"]["sample_every"]) == 0]
        qa = drift_check(pairs, tracks, s["qa"], bh)
        cinfo["qa"] = qa
        fb = not qa["ok"]
        if fb:                                                       # keep our 3D frames for this chunk
            fdir = os.path.join(rdir, "fallback", key)
            os.makedirs(fdir, exist_ok=True)
            ai = [convert(beauty[src[i]], os.path.join(fdir, f"f_{j:05d}.png"), size) for j, i in enumerate(idx)]
            log(f"{sid} chunk {c['i']}: fallback to 3D ({'; '.join(qa['reasons'])})")
            n_fb += 1
        else:
            n_ai += 1
        cinfo["status"] = "fallback" if fb else ("cached" if cinfo["cached"] else "done")
        for j, i in enumerate(idx):                                  # cross-fade the overlap with the previous chunk
            dst = os.path.join(f16, f"f_{i:05d}.png")
            if j < c["keep"] and i in used:
                blend(used[i], ai[j], dst, (j + 1) / (c["keep"] + 1), size)
            else:
                _link(ai[j], dst)
        for j, i in enumerate(idx):
            used[i] = ai[j]
        summary["chunks"].append(cinfo)
        prev_key, prev_fb = key, fb
    summary.update({"frames_16fps": n16, "first": first, "fps_src": fps_src, "beauty_size": [bw, bh], "ref": ref,
                    "ai_chunks": n_ai, "fallback_chunks": n_fb})
    if dry:
        return _report(summary, rdir)
    # flicker at the joins, against the same measure on the 3D input
    if max_chunks:                                       # a measurement (auto --bench / calibration): no output
        summary["partial"] = len(chunks)
        return summary
    joins = sorted({j for c in chunks[1:] for j in (c["start"] - 1, c["start"] + c["keep"] - 1)})
    seq = [os.path.join(f16, f"f_{i:05d}.png") for i in range(n16)]
    fl_ai, _ = flicker(seq, joins)
    fl_3d, _ = flicker([beauty[n] for n in src], joins)
    summary["flicker"] = {"ai": fl_ai, "3d": fl_3d, "limit": s["qa"]["max_flicker"],
                          "ok": fl_ai <= max(s["qa"]["max_flicker"], 1.5 * fl_3d)}
    # back to the shot's frame rate and size
    out_dir = os.path.join(rdir, "frames")
    n_out = max(beauty) - first + 1
    shutter = shutter_for(s, meta, first, n_out) if uniform else 0.0   # no blur made between distant stills
    summary["shutter"] = shutter if not isinstance(shutter, list) else {"per_frame": True,
                                                                         "min": min(shutter), "max": max(shutter)}
    summary["frames_out"] = to_output(seq, first, step, out_dir, (bw, bh) if s["upscale"] else size, n_out,
                                      summary["warnings"], shutter)
    picks = [round(k * (n16 - 1) / 5) for k in range(6)] if n16 > 1 else [0]
    marks = {}
    if tracks and tracks.get("tracks"):
        tr = tracks["tracks"].get(s["qa"]["track"] or sorted(tracks["tracks"])[0], {}).get("frames", {})
        marks = {k: tuple(tr[str(src[i])][:2]) for k, i in enumerate(picks)
                 if str(src[i]) in tr and tr[str(src[i])][4]}
    summary["contact"] = contact_sheet([(beauty[src[i]], seq[i]) for i in picks], os.path.join(rdir, "contact.png"),
                                       marks=marks)
    summary["credits"] = _credit(shot_dir, sid, s, n_ai, n_fb)
    return _report(summary, rdir)


def to_output(seq, first, step, out_dir, size, n_src, warnings, shutter=0):
    """Model frames -> the shot's frame numbers (first, first + 1, ...), resized: post/retime.py puts RIFE's
    in-betweens on exact 1/step times (step = source frames between two model frames, grid_step()) and adds the
    shutter (degrees, or one angle per output frame) when the render had no motion blur of its own."""
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.endswith(".png"):
            os.remove(os.path.join(out_dir, f))
    tmp = os.path.join(os.path.dirname(out_dir), "interp")
    if not (RIFE and RIFE_MODEL) and (step > 1 or shutter):
        warnings.append("RIFE not found (tools/rife): in-betweens repeat the previous model frame, no shutter")
    got = retime.retime(seq, tmp, mult=step, shutter=shutter, n_out=n_src, log=log, rife=(RIFE, RIFE_MODEL))
    for j, pth in enumerate(got):
        convert(pth, os.path.join(out_dir, f"f_{first + j:04d}.png"), size)
    shutil.rmtree(tmp, ignore_errors=True)
    return len(got)


def shutter_for(s, meta, first, n_out):
    """The synthetic shutter for a shot's realism output: settings "shutter" (degrees) wins; "auto" = the render's
    own when it had no Cycles motion blur (scene.json "motion_blur": false, "shutter_curve" per frame or "shutter"
    degrees, default 180), else 0 (the guide frames carry their blur)."""
    v = s.get("shutter", "auto")
    if v != "auto":
        return float(v)
    if meta.get("motion_blur", True) is not False:
        return 0.0
    curve = meta.get("shutter_curve") or {}
    base = float(meta.get("shutter", 180.0))
    if not curve:
        return base
    return [float(curve.get(str(first + j), base)) for j in range(n_out)]


def _report(summary, rdir):
    with open(os.path.join(rdir, "realism.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    s, L = summary["settings"], []
    L.append(f"# Realism pass: shot {summary['shot']}" + (" (dry run)" if summary["dry_run"] else ""))
    L.append("")
    L.append(f"- model `{s['model']}`, workflow `{s['workflow']}`, control `{s['control']}`, {s['width']}x{s['height']} "
             f"at {s['fps']:g} fps, {s['steps']} steps, cfg {s['cfg']}, seed {s['seed']}"
             + (f", preset `{s['preset']}`" if s.get("preset") else ""))
    L.append(f"- strength {s['strength']} (environment), people {s['people']}; prompt: {s['prompt'] or '-'}"
             + (f" + style: {s['style']}" if s.get("style") else ""))
    if "frames_16fps" in summary:
        L.append(f"- {summary['frames_16fps']} frames at 16 fps from frame {summary['first']} "
                 f"({summary['fps_src']:g} fps source), reference `{summary['ref']}`")
    for w in summary["warnings"]:
        L.append(f"- **warning:** {w}")
    L.append("")
    L.append("| chunk | frames (16 fps) | length | kept | key | status | drift p90 px | contrast | match |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for c in summary["chunks"]:
        q = c.get("qa") or {}
        L.append(f"| {c['i']} | {c['start']}-{c['start'] + c['valid'] - 1} | {c['length']} | {c['keep']} | "
                 f"`{c['key'][:10]}` | {c['status']} | {q.get('p90_drift_px', '-')} | {q.get('median_contrast', '-')} "
                 f"| {q.get('median_match', '-')} |")
        for r in q.get("reasons", []):
            L.append(f"|  |  |  |  |  | {r} |  |  |  |")
    if "flicker" in summary:
        f = summary["flicker"]
        L.append("")
        L.append(f"Flicker at the chunk joins: {f['ai']} x the median frame step (3D input: {f['3d']}; limit "
                 f"{f['limit']}): {'ok' if f['ok'] else 'TOO HIGH'}.")
    if summary.get("contact"):
        L.append("")
        L.append("A/B contact sheet `contact.png`: pairs of 3D | AI, two pairs per row, red cross = the hero track.")
    if summary.get("frames_out"):
        L.append(f"Output: `realism/frames/` ({summary['frames_out']} frames, same numbers as `frames/`); credits in "
                 f"`CREDITS.md` (AI-enhanced).")
    with open(os.path.join(rdir, "REALISM.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    return summary


# ------------------------------------------------------------------ commands
def count_chunks(shots, sec):
    """Chunks the pass will run over these (shot id, folder) pairs (the planning of run_shot, no image read)."""
    n = 0
    for sid, d in shots:
        s = settings_for(dict(sec, model="wan21-vace-1.3b"), sid)
        if not s["enabled"]:
            continue
        fr = frames_in(os.path.join(d, "frames"))
        if not fr:
            continue
        meta = json.load(open(os.path.join(d, "scene.json"))) if os.path.exists(os.path.join(d, "scene.json")) else {}
        _, src = timeline(fr, float(meta.get("fps", 30)), s["fps"])
        n += len(plan_chunks(len(src), s["window"], s["overlap"]))
    return n


def plan_model(sec, shots, accel_available=True, log_rows=True):
    """sec with "model" fixed when it is "auto": the best model whose whole pass fits the time budget on this GPU
    (choose_model, calibrated speeds). Returns (sec, choice dict)."""
    if (sec.get("model") or DEFAULTS["model"]) != "auto":
        return sec, {"model": sec.get("model"), "chosen": False}
    d = settings_for(dict(sec, model="wan21-vace-1.3b"), next(iter(dict(shots)), ""))
    n = count_chunks(shots, sec)
    gpu, vram = gpu_name(), gpu_vram_gb()
    m, off, hours, rows = choose_model(n, vram, gpu, (d["width"], d["height"]), d["window"], d["steps"],
                                       sec.get("budget_h"), d.get("accel", "auto"), accel_available)
    if log_rows:
        log(f"model choice for {n} chunk(s) on {gpu or 'no GPU'} ({vram or 0:.0f} GB), budget "
            f"{float(sec.get('budget_h') or os.environ.get('WORLDKIT_REALISM_BUDGET_H', BUDGET_H)):g} h:")
        for r in rows:
            log(f"   {r[0]:<20} {'offload ' if r[1] else ''}{('+ ' + r[2]) if r[2] else ''}: ~{r[3]:.1f} h"
                + ("   <- chosen" if r[0] == m else ""))
    return dict(sec, model=m), {"model": m, "offload": off, "hours": hours, "chunks": n, "gpu": gpu, "chosen": True,
                                "rows": rows}


def cmd_run(a):
    sec = section(a.spec)
    errs = validate(sec)
    if errs:
        raise SystemExit("realism spec:\n  " + "\n  ".join(errs))
    only = set(a.shots.split(",")) if a.shots else None
    shots = shot_dirs(a.path, only)
    listed = set((sec.get("shots") or {}))
    if not only:
        shots = [(sid, d) for sid, d in shots if sid in listed]
    if not shots:
        raise SystemExit(f"no shot to run under {a.path} (spec shots: {sorted(listed) or 'none'}; use --shots)")
    client = None if a.dry_run else Comfy(a.server or sec.get("server") or "http://127.0.0.1:8188", timeout=a.timeout)
    if client is not None and not client.alive():
        raise SystemExit(f"ComfyUI not reachable at {client.url}: `python3 post/realism.py serve` first")
    sec, choice = plan_model(sec, shots)
    out = []
    for sid, d in shots:
        log(f"shot {sid}: {d}")
        out.append(run_shot(sid, d, sec, client, a.dry_run, os.path.dirname(os.path.abspath(a.spec)), a.force,
                            a.allow_missing_controls, a.keep_work))
    if os.path.isdir(os.path.join(a.path, "frames")):         # one shot: its realism/REALISM.md is the report
        return out
    root = os.path.abspath(a.path)
    L = ["# Realism pass" + (" (dry run)" if a.dry_run else ""), "",
         "| shot | chunks | AI | fallback | cached | flicker | warnings |", "|---|---|---|---|---|---|---|"]
    for s in out:
        cs = s.get("chunks", [])
        L.append(f"| {s['shot']} | {len(cs)} | {s.get('ai_chunks', '-')} | {s.get('fallback_chunks', '-')} | "
                 f"{sum(1 for c in cs if c.get('cached'))} | {(s.get('flicker') or {}).get('ai', '-')} | "
                 f"{len(s.get('warnings', []))} |")
    L += ["", "Per shot: `<shot>/realism/REALISM.md`. Output labelled AI-enhanced in each shot's CREDITS.md."]
    with open(os.path.join(root, "REALISM.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    log(f"report {os.path.join(root, 'REALISM.md')}")
    return out


def cmd_check(a):
    errs = validate(section(a.spec))
    print("\n".join(errs) if errs else "realism section ok")
    return 1 if errs else 0


def cmd_serve(a):
    comfy = os.path.abspath(a.comfy or _find_tool("ComfyUI")
                            or os.path.join(os.environ.get("WORLDKIT_TOOLS") or os.path.join(REPO, "tools"), "ComfyUI"))
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from worldkit import toolenv
    py = toolenv.python(comfy)           # comfy/PYTHON (venv or conda env, scripts/lib/pyenv.sh), else comfy/.venv
    if not os.path.exists(os.path.join(comfy, "main.py")):
        raise SystemExit(f"no ComfyUI in {comfy}: scripts/gpu_cloud_setup.sh --with-comfyui --with-wan")
    url = f"http://127.0.0.1:{a.port}"
    if Comfy(url).alive():
        log(f"ComfyUI already up at {url}")
        return 0
    logf = open(os.path.join(comfy, "realism_server.log"), "a")
    cmd = [py or sys.executable, os.path.join(comfy, "main.py"), "--listen", "127.0.0.1",
           "--port", str(a.port), "--disable-auto-launch"] + (a.extra or [])
    p = subprocess.Popen(cmd, cwd=comfy, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    SERVER["proc"] = p
    t0 = time.time()
    while time.time() - t0 < a.wait:
        if Comfy(url).alive():
            log(f"ComfyUI up at {url} (pid {p.pid}, log {logf.name})")
            return 0
        if p.poll() is not None:
            raise SystemExit(f"ComfyUI exited ({p.returncode}): see {logf.name}")
        time.sleep(2)
    raise SystemExit(f"ComfyUI not answering after {a.wait} s: see {logf.name}")


SERVER = {}                                  # the ComfyUI process cmd_serve started (auto stops it at the end)


def comfy_dir():
    return os.path.abspath(_find_tool("ComfyUI")
                           or os.path.join(os.environ.get("WORLDKIT_TOOLS") or os.path.join(REPO, "tools"), "ComfyUI"))


def ensure_comfy(install=True):
    """ComfyUI ready to start: unparked when scripts/studio_files.sh parked it, installed (with the Wan models,
    scripts/prefetch_all.sh --only comfyui,wan) when missing and `install`. Returns the ComfyUI folder."""
    comfy = comfy_dir()
    if os.path.exists(os.path.join(comfy, "main.py")):
        return comfy
    root = os.environ.get("WORLDKIT_STUDIO_ROOT") or ("/teamspace/studios/this_studio"
                                                       if os.path.isdir("/teamspace/studios/this_studio")
                                                       else os.path.expanduser("~"))
    parked = os.environ.get("WORLDKIT_PARKED") or os.path.join(root, ".worldkit_parked")
    if os.path.exists(os.path.join(parked, "ComfyUI.path")):
        log("ComfyUI is parked: unparking it (scripts/studio_files.sh unpark ComfyUI)")
        subprocess.run(["bash", os.path.join(REPO, "scripts", "studio_files.sh"), "unpark", "ComfyUI"], check=False)
    if not os.path.exists(os.path.join(comfy, "main.py")) and install:
        log("ComfyUI missing: installing it with the Wan models (scripts/prefetch_all.sh --only comfyui,wan)")
        subprocess.run(["bash", os.path.join(REPO, "scripts", "prefetch_all.sh"), "--only", "comfyui,wan"], check=False)
    comfy = comfy_dir()
    if not os.path.exists(os.path.join(comfy, "main.py")):
        raise SystemExit(f"no ComfyUI in {comfy} after unpark/install: see the lines above")
    return comfy


def stop_server():
    p = SERVER.pop("proc", None)
    if p is not None and p.poll() is None:
        import signal
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass
        log("ComfyUI stopped")


def cmd_auto(a):
    """The whole pass with nothing by hand (job.json "after" runs it once the final frames are rendered): ComfyUI
    unparked / installed, started headless, the models checked (installed and restarted when the Wan files are
    missing), every shot the spec lists run (cached chunks reused, hero-drift fallback to the 3D frames), the server
    stopped. Post-production (post/reelpost.py) then uses <shot>/realism/frames when they are complete."""
    errs = validate(section(a.spec))
    if errs:
        raise SystemExit("realism spec:\n  " + "\n  ".join(errs))
    comfy = ensure_comfy(install=not a.no_install)
    url = f"http://127.0.0.1:{a.port}"
    serve_ns = argparse.Namespace(comfy=comfy, port=a.port, wait=a.wait, extra=[])
    try:
        cmd_serve(serve_ns)
        sec = section(a.spec)
        only = set(a.shots.split(",")) if a.shots else None
        shots = [(sid, d) for sid, d in shot_dirs(a.path, only) if only or sid in (sec.get("shots") or {})]
        if not shots:
            raise SystemExit(f"realism: no shot to run under {a.path}")
        template = load_template(sec.get("workflow", "depth"))[0]

        def ready(model):
            try:
                return preflight(Comfy(url), template, model)
            except ComfyError as e:
                if a.no_install:
                    raise SystemExit(f"realism: {e}")
                log(f"realism: {e}: installing the models (scripts/prefetch_all.sh --only wan) and restarting ComfyUI")
                stop_server()
                subprocess.run(["bash", os.path.join(REPO, "scripts", "prefetch_all.sh"), "--only", "wan"],
                               check=False)
                cmd_serve(serve_ns)
                return preflight(Comfy(url), template, model)
        planned, choice = plan_model(sec, shots)
        names = ready(planned["model"])
        if a.bench or (choice.get("chosen") and gpu_name() and gpu_name() not in _bench()):
            # this card has never been measured: run the first chunk of the first shot, calibrate its speed, plan
            # again (the chunk stays in the cache: the real run reuses it when the model does not change)
            sid, d = shots[0]
            log(f"calibrating {gpu_name()}: one chunk of shot {sid} with {planned['model']}")
            t0 = time.time()
            r = run_shot(sid, d, planned, Comfy(url, timeout=a.timeout), spec_dir=os.path.dirname(os.path.abspath(a.spec)),
                         force=a.force, allow_missing=a.allow_missing_controls, max_chunks=1)
            secs = (r.get("chunks") or [{}])[0].get("seconds") or (time.time() - t0)
            st = r.get("settings", {})
            spd = calibrate(gpu_name(), planned["model"], secs, st.get("width", 720), st.get("height", 1280),
                            (r.get("chunks") or [{}])[0].get("length", 81), st.get("steps", 20),
                            bool(choice.get("offload")))
            log(f"calibrated: {secs:.0f} s per chunk, speed {spd:.3f} x H100")
            planned2, choice2 = plan_model(dict(sec, model=sec.get("model") or "auto"), shots,
                                           accel_available=bool(names.get("loras")))
            if a.bench:                                         # measure only: the estimates above, then stop
                return 0
            if planned2["model"] != planned["model"]:
                log(f"realism: {planned2['model']} instead of {planned['model']} (measured speed vs the budget)")
                ready(planned2["model"])
        run_ns = argparse.Namespace(path=a.path, spec=a.spec, shots=a.shots, server=url, dry_run=False, force=a.force,
                                    allow_missing_controls=a.allow_missing_controls, keep_work=False,
                                    timeout=a.timeout)
        cmd_run(run_ns)
    finally:
        stop_server()
    return 0


def cmd_preset(a):
    lib = _library()
    if a.action == "list":
        for it in lib.items("realism_preset"):
            print(f"{it.id}@{it['version']}  {', '.join(it.get('tags', []))}  {it.get('note', '')}")
        return 0
    if not (a.name and a.spec and a.shot):
        raise SystemExit("preset save NAME --spec reel.json --shot ID")
    s = settings_for(section(a.spec), a.shot)
    params = {k: s[k] for k in PRESET_KEYS}
    it = lib.add("realism_preset", a.name, tags=[t for t in (a.tags or "").split(",") if t] + ["realism"],
                 licence="procedural", params=params, note=a.note or "",
                 source={"spec": os.path.abspath(a.spec), "shot": a.shot,
                         "model_licence": MODELS[s["model"]]["licence"], "tool": "post/realism.py"})
    print(f"saved {it.id}@{it['version']} -> {it.dir}")
    return 0


def cmd_accept(a):
    """Store the reference frame of a shot's last run as a library texture (texture/ref_<video>_<shot>)."""
    rj = os.path.join(a.shot_dir, "realism", "realism.json")
    if not os.path.exists(rj):
        raise SystemExit(f"{rj} missing: run the pass first")
    summ = json.load(open(rj))
    video = a.video or (os.path.splitext(os.path.basename(a.spec))[0] if a.spec else "video")
    if a.spec:
        try:
            video = a.video or json.load(open(a.spec)).get("name") or video
        except (OSError, ValueError):
            pass
    name = a.name or re.sub(r"[^A-Za-z0-9_.-]", "_", f"ref_{video}_{summ['shot']}")
    lib = _library()
    it = lib.add("texture", name, files=[summ["ref"]], tags=["realism-ref", str(summ["shot"])], licence="procedural",
                 source={"kind": "realism reference frame", "image": summ["ref"], "shot_dir": summ["dir"],
                         "settings": {k: summ["settings"].get(k) for k in ("model", "prompt", "preset")},
                         "contact": summ.get("contact")}, note=a.note or "accepted realism reference frame")
    print(f"saved {it.id}@{it['version']} -> {it.dir}  (use it as \"ref\": \"{it.id}\")")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the pass on a shot folder or an output folder of shots")
    r.add_argument("path")
    r.add_argument("--spec", required=True)
    r.add_argument("--shots")
    r.add_argument("--server")
    r.add_argument("--dry-run", action="store_true", help="plan, write the workflows and prepare chunk 0; no ComfyUI")
    r.add_argument("--force", action="store_true", help="ignore the cache")
    r.add_argument("--allow-missing-controls", action="store_true")
    r.add_argument("--keep-work", action="store_true", help="keep each chunk's prepared input folders")
    r.add_argument("--timeout", type=float, default=3 * 3600, help="seconds per chunk")
    au = sub.add_parser("auto", help="everything: unpark/install ComfyUI + models, serve, run every shot, stop")
    au.add_argument("path")
    au.add_argument("--spec", required=True)
    au.add_argument("--shots")
    au.add_argument("--port", type=int, default=8188)
    au.add_argument("--wait", type=float, default=600)
    au.add_argument("--force", action="store_true")
    au.add_argument("--allow-missing-controls", action="store_true")
    au.add_argument("--no-install", action="store_true", help="never install ComfyUI or models (fail instead)")
    au.add_argument("--bench", action="store_true",
                    help="run one chunk of the first shot, store this GPU's measured speed, print the estimates, stop")
    au.add_argument("--timeout", type=float, default=3 * 3600, help="seconds per chunk")
    c = sub.add_parser("check", help="validate the spec's realism section")
    c.add_argument("--spec", required=True)
    s = sub.add_parser("serve", help="start ComfyUI headless on 127.0.0.1 (extra ComfyUI args after --)")
    s.add_argument("--comfy")
    s.add_argument("--port", type=int, default=8188)
    s.add_argument("--wait", type=float, default=300)
    s.add_argument("extra", nargs="*")
    p = sub.add_parser("preset", help="save / list realism presets (library units realism_preset/<name>)")
    p.add_argument("action", choices=("save", "list"))
    p.add_argument("name", nargs="?")
    p.add_argument("--spec")
    p.add_argument("--shot")
    p.add_argument("--tags")
    p.add_argument("--note")
    ac = sub.add_parser("accept", help="store a shot's reference frame in the library (texture/ref_<video>_<shot>)")
    ac.add_argument("shot_dir")
    ac.add_argument("--spec")
    ac.add_argument("--video")
    ac.add_argument("--name")
    ac.add_argument("--note")
    a = ap.parse_args(argv)
    fn = {"run": cmd_run, "auto": cmd_auto, "check": cmd_check, "serve": cmd_serve, "preset": cmd_preset,
          "accept": cmd_accept}[a.cmd]
    res = fn(a)
    return res if isinstance(res, int) else 0


if __name__ == "__main__":
    sys.exit(main())
