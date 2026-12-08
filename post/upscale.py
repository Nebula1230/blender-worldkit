#!/usr/bin/env python3
"""AI upscale of a video's frames: SeedVR2 (ByteDance, Apache-2.0) in ComfyUI, after the realism pass. It redraws
each shot at the final size and invents the fine texture a plain resize cannot (stone grain, cloth, sand, skin),
where reelpost's Lanczos resize from 720x1280 only blurs. Runs on the GPU machine (job.json "after":
`realism.py auto ... && upscale.py auto {out} --spec ... --shots '{only}'`); the laptop's post pipeline then grades
<shot>/upscale/frames (post/pipeline.py: upscale > realism > render).

    upscale.py auto OUT [--spec reel.json] [--shots A,B] [--model 7b-sharp] [--height 1920] [--bench]

  OUT/<shot>/                       a job's final output folder of shots
    realism/frames/f_####.png       the source when complete (else frames/: reelpost.pick_frames)
    upscale/frames/f_####.png       written here, same names; upscale/upscale.json records source, model, timings
Native ComfyUI nodes (>= 0.28: SeedVR2Preprocess, SeedVR2Conditioning, SeedVR2TemporalChunk/Merge,
SeedVR2PostProcessing): frames -> Lanczos to the target size -> one-step SeedVR2 restoration -> colours matched back
to the input (lab), in windows of --window frames (4n+1, 121) overlapping by --overlap (8), crossfaded at the joins.
The model weights (Comfy-Org/SeedVR2 on Hugging Face, Apache-2.0, pinned revision) are fetched when missing; on a
cloud machine the model cache (cloud_boot.sh) keeps them for the next one.

A spec without an "upscale" section skips the pass (job.json can chain it after realism for every video: the
spec opts in). Section (every key optional): {"model": "7b-sharp", "height": 1920, "window": 121, "overlap": 8,
"color": "lab", "shots": ["A", ...] (default: every shot), "seed": 42}.
--bench (or WORLDKIT_UPSCALE_BENCH=3b,7b,7b-sharp, e.g. from `cloud.py launch --env`): the first window of the
first shot with each model (--models), timed, and a side-by-side crop
(upscale_bench/compare.png); prints seconds per frame and the cost of the whole video at $WK_PRICE per hour.
Plan lines ("model choice for N chunk(s) ... ~X h <- chosen", "chunk i/k ... queued as") feed scripts/budget.py.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import realism as R  # noqa: E402  (ComfyUI server + client, GPU name/speed: shared with the realism pass)
import reelpost  # noqa: E402  (pick_frames, frames_in: the frames a shot is graded from)

HF = "https://huggingface.co/Comfy-Org/SeedVR2/resolve/a31b4bb015e3c4c5e0f518cfbe071c808e3929ce"
VAE = "seedvr2_ema_vae_fp16.safetensors"
MODELS = {   # key -> diffusion model file (fp8: fits 24 GB cards with the VAE; quality close to fp16)
    "3b": "seedvr2_3b_fp8_e4m3fn.safetensors",
    "7b": "seedvr2_7b_fp8_e4m3fn.safetensors",
    "7b-sharp": "seedvr2_7b_sharp_fp8_e4m3fn.safetensors",
}
# seconds per output megapixel-frame on an RTX 4090 before a measurement (one step; 1080x1920 = 2.07 Mpx). The
# first window measures this card and the plan is redone.
SEC_PER_MPX_4090 = {"3b": 0.6, "7b": 1.4, "7b-sharp": 1.4}
DEFAULTS = {"model": "7b-sharp", "height": 1920, "window": 121, "overlap": 8, "color": "lab", "seed": 42}
COLORS = ("lab", "wavelet", "adain", "none")
CREDIT = ("SeedVR2 (ByteDance Seed, Apache-2.0), weights repackaged by Comfy-Org "
          "(huggingface.co/Comfy-Org/SeedVR2), run in ComfyUI")


def log(*a):
    print("[upscale]", *a, flush=True)


# ------------------------------------------------------------------ settings and plan
def needed_files(spec=None, env=None):
    """The weight files this pass loads in a run (cloud.py launch: the machine pulls only these from the model
    cache): the VAE and the chosen model, every bench model with WORLDKIT_UPSCALE_BENCH, none when the spec does not
    opt in."""
    env = os.environ if env is None else env
    bench = env.get("WORLDKIT_UPSCALE_BENCH")
    if bench:
        return [VAE] + [MODELS[m] for m in bench.split(",") if m in MODELS]
    if spec and "upscale" not in json.load(open(spec)):
        return []
    return [VAE, MODELS[settings(spec)["model"]]]


def settings(spec=None, **over):
    """DEFAULTS < the spec's "upscale" section < the command line (values not None)."""
    sec = {}
    if spec:
        sec = (json.load(open(spec)).get("upscale") or {})
    s = dict(DEFAULTS, **{k: v for k, v in sec.items() if k in DEFAULTS})
    s.update({k: v for k, v in over.items() if v is not None})
    errs = []
    if s["model"] not in MODELS:
        errs.append(f"model {s['model']!r}: one of {', '.join(MODELS)}")
    if (int(s["window"]) - 1) % 4:
        errs.append(f"window {s['window']}: 4n+1 frames (SeedVR2's temporal latent: 1, 5, 9, ... 121)")
    if not 0 <= int(s["overlap"]) < int(s["window"]):
        errs.append(f"overlap {s['overlap']}: 0 .. window - 1")
    if s["color"] not in COLORS:
        errs.append(f"color {s['color']!r}: one of {', '.join(COLORS)}")
    if errs:
        raise SystemExit("upscale settings:\n  " + "\n  ".join(errs))
    s["shots"] = sec.get("shots")
    return s


def plan_windows(n, window=121, overlap=8):
    """[(start, length)] covering n frames: windows of `window` frames, each starting `overlap` frames before the
    previous one ends (the crossfade); the last one is shorter, or shifted back to stay `window` long when the
    sequence is long enough (a short tail upscales worse: little temporal context)."""
    if n <= window:
        return [(0, n)] if n else []
    out, start = [], 0
    while True:
        if start + window >= n:
            out.append((max(0, n - window), min(window, n)))
            return out
        out.append((start, window))
        start += window - overlap


def target_size(src_w, src_h, height):
    """The output size for a target height, the source's aspect kept, both even."""
    w = round(src_w * height / src_h / 2) * 2
    return w, height - height % 2


def est_seconds(model, gpu, w, h, frames, measured=None):
    """Seconds for `frames` output frames of w x h: measured s/Mpx-frame on this card, else the 4090 guess scaled by
    the realism pass's GPU speed table."""
    mpx = w * h / 1e6
    if measured:
        return measured * mpx * frames
    return SEC_PER_MPX_4090[model] * R.speed_of("4090") / R.speed_of(gpu) * mpx * frames


# ------------------------------------------------------------------ the ComfyUI workflow
def workflow(src_dir, start, length, model, w, h, color="lab", seed=42, prefix="wk_upscale/x", overlap_latent=2):
    """API prompt: load frames [start, start+length) of src_dir, resize to w x h (Lanczos), SeedVR2 one step in
    temporal chunks sized to free VRAM, colours matched to the resized input, saved under ComfyUI/output/<prefix>."""
    return {
        "1": {"class_type": "VHS_LoadImagesPath",
              "inputs": {"directory": src_dir, "image_load_cap": length, "skip_first_images": start,
                         "select_every_nth": 1}},
        "2": {"class_type": "ImageScale",
              "inputs": {"image": ["1", 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "disabled"}},
        "3": {"class_type": "SeedVR2Preprocess", "inputs": {"resized_images": ["2", 0]}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "5": {"class_type": "UNETLoader", "inputs": {"unet_name": MODELS[model], "weight_dtype": "default"}},
        "6": {"class_type": "VAEEncodeTiled",
              "inputs": {"pixels": ["3", 0], "vae": ["4", 0], "tile_size": 512, "overlap": 128, "temporal_size": 64,
                         "temporal_overlap": 8}},
        "7": {"class_type": "SeedVR2TemporalChunk",
              "inputs": {"latent": ["6", 0], "temporal_overlap": overlap_latent, "chunking_mode": "auto"}},
        "8": {"class_type": "SeedVR2Conditioning", "inputs": {"model": ["5", 0], "vae_conditioning": ["7", 0]}},
        "9": {"class_type": "KSampler",
              "inputs": {"model": ["5", 0], "seed": seed, "steps": 1, "cfg": 1.0, "sampler_name": "euler",
                         "scheduler": "simple", "positive": ["8", 0], "negative": ["8", 1], "latent_image": ["7", 0],
                         "denoise": 1.0}},
        "10": {"class_type": "SeedVR2TemporalMerge", "inputs": {"latents": ["9", 0], "temporal_overlap": ["7", 1]}},
        "11": {"class_type": "VAEDecodeTiled",
               "inputs": {"samples": ["10", 0], "vae": ["4", 0], "tile_size": 512, "overlap": 128,
                          "temporal_size": 64, "temporal_overlap": 8}},
        "12": {"class_type": "SeedVR2PostProcessing",
               "inputs": {"images": ["11", 0], "original_resized_images": ["2", 0],
                          "color_correction_method": color}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": prefix}},
    }


def check_nodes(info, model):
    """What the server lacks for the workflow: node types and model files ([] = ready)."""
    need = ("VHS_LoadImagesPath", "ImageScale", "SeedVR2Preprocess", "SeedVR2Conditioning", "SeedVR2TemporalChunk",
            "SeedVR2TemporalMerge", "SeedVR2PostProcessing", "VAEEncodeTiled", "VAEDecodeTiled", "UNETLoader",
            "VAELoader", "KSampler", "SaveImage")
    miss = [f"node {n} (ComfyUI >= 0.28 has the SeedVR2 nodes; VideoHelperSuite)" for n in need if n not in info]

    def options(node, field):
        try:
            spec = info[node]["input"]["required"][field][0]
            return spec if isinstance(spec, list) else (info[node]["input"]["required"][field][1] or {}).get("options", [])
        except (KeyError, IndexError, TypeError):
            return []
    if "UNETLoader" in info and MODELS[model] not in options("UNETLoader", "unet_name"):
        miss.append(f"model diffusion_models/{MODELS[model]}")
    if "VAELoader" in info and VAE not in options("VAELoader", "vae_name"):
        miss.append(f"model vae/{VAE}")
    return miss


def fetch_models(comfy, model):
    """The weights the workflow needs into ComfyUI/models (pinned revision); returns the files downloaded."""
    got = []
    for sub, name in (("diffusion_models", MODELS[model]), ("vae", VAE)):
        dest = os.path.join(comfy, "models", sub, name)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        url = f"{HF}/{sub}/{name}"
        log(f"downloading {sub}/{name}")
        t0 = time.time()
        with urllib.request.urlopen(url, timeout=120) as r, open(dest + ".part", "wb") as fh:
            want = int(r.headers.get("Content-Length") or 0)
            shutil.copyfileobj(r, fh, 16 << 20)
        if want and os.path.getsize(dest + ".part") != want:
            os.remove(dest + ".part")
            raise SystemExit(f"upscale: {name} download incomplete ({url})")
        os.replace(dest + ".part", dest)
        log(f"  {name}: {os.path.getsize(dest) / 1e9:.1f} GB in {time.time() - t0:.0f} s")
        got.append(dest)
    return got


# ------------------------------------------------------------------ frames
def source_of(shot_dir):
    """(folder, [names]) a shot is upscaled from: what its grade would read without the upscale."""
    d = reelpost.pick_frames(shot_dir)
    return d, (reelpost.frames_in(d) if os.path.isdir(d) else [])


def film_frames(shot_dir, present):
    """Frames the whole shot has (its scene.json range on its step), not only those on disk: a bench machine is
    seeded with one window (cloud.py --seed-frames) and must still price the whole video. Falls back to present."""
    try:
        meta = json.load(open(os.path.join(shot_dir, "scene.json")))
        step = max(1, int(meta.get("frame_step") or 1))
        return max(present, (int(meta["frame_end"]) - int(meta["frame_start"])) // step + 1)
    except (OSError, ValueError, KeyError, TypeError):
        return present


def png_size(path):
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit(f"upscale: {path} is not a PNG")
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def crossfade(a, b, dst, t, ffmpeg):
    """dst = a * (1 - t) + b * t (PNG, through ffmpeg)."""
    subprocess.run([ffmpeg, "-v", "error", "-y", "-i", a, "-i", b, "-filter_complex",
                    f"[0:v][1:v]blend=all_expr='A*{1 - t:.4f}+B*{t:.4f}'", "-frames:v", "1", dst], check=True)


def run_window(client, src_dir, names, start, length, s, w, h, prefix, label):
    """One window through ComfyUI -> [local paths of its output frames, in order], seconds."""
    pid = client.submit(workflow(src_dir, start, length, s["model"], w, h, s["color"], s["seed"], prefix))
    log(f"{label}: frames {start}-{start + length - 1} ({length} at {w}x{h}) queued as {pid}")
    t0 = time.time()
    hist = client.wait(pid, label)
    secs = time.time() - t0
    imgs = []
    for node in (hist.get("outputs") or {}).values():
        imgs += node.get("images") or []
    imgs.sort(key=lambda i: i["filename"])
    if len(imgs) != length:
        raise R.ComfyError(f"{label}: {len(imgs)} frames back for {length} sent")
    return imgs, secs


def upscale_shot(sid, shot_dir, s, client, gpu, measured=None, ffmpeg=None, max_windows=None, out_name="upscale"):
    """Upscale one shot into <shot>/<out_name>/frames (resumable: a finished shot with the same source and settings
    is kept). Returns its record (upscale.json)."""
    src, names = source_of(shot_dir)
    if not names:
        raise SystemExit(f"upscale: no frames for shot {sid} in {shot_dir}")
    sw, sh = png_size(os.path.join(src, names[0]))
    w, h = target_size(sw, sh, int(s["height"]))
    odir = os.path.join(shot_dir, out_name)
    frames_out = os.path.join(odir, "frames")
    key = {"source": os.path.relpath(src, shot_dir), "n": len(names), "first": names[0], "last": names[-1],
           "model": s["model"], "size": [w, h], "window": s["window"], "overlap": s["overlap"], "color": s["color"],
           "seed": s["seed"]}
    rec_path = os.path.join(odir, "upscale.json")
    try:
        old = json.load(open(rec_path))
    except (OSError, ValueError):
        old = None
    if old and old.get("key") == key and old.get("complete") and \
            set(names) <= set(reelpost.frames_in(frames_out) if os.path.isdir(frames_out) else []):
        log(f"shot {sid}: up to date ({len(names)} frames, {s['model']})")
        return old
    shutil.rmtree(frames_out, ignore_errors=True)
    os.makedirs(frames_out)
    wins = plan_windows(len(names), int(s["window"]), int(s["overlap"]))
    if max_windows:
        wins = wins[:max_windows]
    work = os.path.join(odir, "work")
    rec = {"key": key, "windows": [], "complete": False, "credit": CREDIT}
    prev = None                                     # (start, length, [local paths]) of the window before
    for i, (start, length) in enumerate(wins):
        imgs, secs = run_window(client, src, names, start, length, s, w, h,
                                f"wk_upscale/{sid}_{i:03d}", f"{sid} chunk {i + 1}/{len(wins)}")
        wdir = os.path.join(work, f"w{i:03d}")
        os.makedirs(wdir, exist_ok=True)
        paths = [client.fetch(im, os.path.join(wdir, f"{j:05d}.png")) for j, im in enumerate(imgs)]
        for im in imgs:                              # ComfyUI's own copy (same machine): ~0.5 GB a window
            try:
                os.remove(os.path.join(R.comfy_dir(), "output", im.get("subfolder") or "", im["filename"]))
            except (OSError, KeyError):
                pass
        spf = secs / (w * h / 1e6) / length
        rec["windows"].append({"start": start, "length": length, "seconds": round(secs, 1),
                               "sec_per_mpx_frame": round(spf, 4)})
        if measured is not None and not measured:
            measured.append(spf)
        lo = start
        if prev is not None:                         # the frames both windows cover: crossfade prev -> this
            p_start, p_len, p_paths = prev
            ov = range(start, p_start + p_len)
            for k, f in enumerate(ov):
                t = (k + 1) / (len(ov) + 1)
                crossfade(p_paths[f - p_start], paths[f - start], os.path.join(frames_out, names[f]), t, ffmpeg)
            lo = p_start + p_len
        for f in range(lo, start + length):
            shutil.move(paths[f - start], os.path.join(frames_out, names[f]))
        if prev is not None:
            shutil.rmtree(os.path.dirname(prev[2][0]), ignore_errors=True)
        prev = (start, length, paths)
        left = sum(L for _, L in wins[i + 1:])
        log(f"{sid} chunk {i + 1}/{len(wins)} done in {secs:.0f} s ({spf:.2f} s per Mpx-frame); "
            f"~{est_seconds(s['model'], gpu, w, h, left, spf) / 60:.0f} min left for this shot")
    shutil.rmtree(work, ignore_errors=True)
    rec["complete"] = max_windows is None or len(wins) == len(plan_windows(len(names), int(s["window"]),
                                                                           int(s["overlap"])))
    with open(rec_path, "w") as fh:
        json.dump(rec, fh, indent=1)
    with open(os.path.join(odir, "CREDITS.md"), "w") as fh:
        fh.write(f"# Upscale of shot {sid}\n\n- {CREDIT}\n- model {MODELS[s['model']]}, {w}x{h}, "
                 f"from {key['source']}\n")
    return rec


# ------------------------------------------------------------------ commands
def shot_list(path, only, s):
    shots = [(sid, d) for sid, d in R.shot_dirs(path, set(only) if only else None)]
    if s.get("shots") and not only:
        shots = [(sid, d) for sid, d in shots if sid in s["shots"]]
    return [(sid, d) for sid, d in shots if source_of(d)[1]]


def plan_line(shots, s, gpu, measured=None):
    """Log the plan in the realism pass's shape (scripts/budget.py reads it); returns the hours."""
    n = 0
    secs = 0.0
    for _, d in shots:
        src, names = source_of(d)
        w, h = target_size(*png_size(os.path.join(src, names[0])), int(s["height"]))
        wins = plan_windows(len(names), int(s["window"]), int(s["overlap"]))
        n += len(wins)
        secs += est_seconds(s["model"], gpu, w, h, sum(L for _, L in wins), measured)
    log(f"model choice for {n} chunk(s) on {gpu or 'this GPU'}:")
    log(f"   seedvr2-{s['model']}: ~{secs / 3600:.1f} h   <- chosen")
    return secs / 3600


def ensure_ready(url, serve_ns, comfy, model, no_install):
    info = R.Comfy(url).object_info()
    miss = check_nodes(info, model)
    if miss and any(m.startswith("model") for m in miss) and not no_install:
        fetch_models(comfy, model)
        R.stop_server()                              # ComfyUI lists model files at start: restart to see them
        R.cmd_serve(serve_ns)
        miss = check_nodes(R.Comfy(url).object_info(), model)
    if miss:
        raise SystemExit("upscale: ComfyUI is missing " + "; ".join(miss))


def cmd_auto(a):
    bench_env = os.environ.get("WORLDKIT_UPSCALE_BENCH")
    if a.spec and "upscale" not in json.load(open(a.spec)) and not (a.bench or bench_env):
        log(f"no \"upscale\" section in {a.spec}: skipped (the spec opts in)")
        return 0
    s = settings(a.spec, model=a.model, height=a.height, window=a.window, overlap=a.overlap, color=a.color)
    only = [x for x in (a.shots or "").split(",") if x]
    shots = shot_list(a.path, only, s)
    if not shots:
        log(f"no shot to upscale under {a.path}")
        return 0
    comfy = R.ensure_comfy(install=not a.no_install)
    url = f"http://127.0.0.1:{a.port}"
    serve_ns = argparse.Namespace(comfy=comfy, port=a.port, wait=a.wait, extra=[])
    gpu = R.gpu_name()
    ffmpeg = R._ffmpeg() or sys.exit("upscale: ffmpeg not found (crossfades at the window joins)")
    try:
        R.cmd_serve(serve_ns)
        if a.bench or os.environ.get("WORLDKIT_UPSCALE_BENCH"):
            a.models = os.environ.get("WORLDKIT_UPSCALE_BENCH") or a.models
            return bench(a, s, shots, url, serve_ns, comfy, gpu, ffmpeg)
        ensure_ready(url, serve_ns, comfy, s["model"], a.no_install)
        plan_line(shots, s, gpu)
        measured = []
        client = R.Comfy(url, timeout=a.timeout)
        t0 = time.time()
        for k, (sid, d) in enumerate(shots):
            log(f"shot {sid}: {d}")
            upscale_shot(sid, d, s, client, gpu, measured, ffmpeg)
            if measured and k == 0 and len(shots) > 1:
                plan_line(shots[1:], s, gpu, measured[0])   # measured on this card: the rest re-planned
        log(f"{len(shots)} shot(s) upscaled in {(time.time() - t0) / 60:.0f} min")
    finally:
        R.stop_server()
    return 0


def bench(a, s, shots, url, serve_ns, comfy, gpu, ffmpeg):
    """The first window of the first shot with each model: seconds per frame, whole-video cost, a comparison crop."""
    sid, d = shots[0]
    price = float(os.environ.get("WK_PRICE") or 0)
    total = sum(film_frames(dd, len(source_of(dd)[1])) for _, dd in shots)
    src, names = source_of(d)
    w, h = target_size(*png_size(os.path.join(src, names[0])), int(s["height"]))
    rows, crops = [], []
    out = os.path.join(a.path, "upscale_bench")
    os.makedirs(out, exist_ok=True)
    mid = names[min(len(names) - 1, int(s["window"]) // 2)]
    crop = f"crop={w // 2}:{h // 4}:{w // 4}:{h * 3 // 8}"
    base = os.path.join(out, "lanczos.png")
    subprocess.run([ffmpeg, "-v", "error", "-y", "-i", os.path.join(src, mid), "-vf",
                    f"scale={w}:{h}:flags=lanczos,{crop}", base], check=True)
    crops.append(("lanczos", base))
    for model in a.models.split(","):
        ensure_ready(url, serve_ns, comfy, model, a.no_install)
        sm = dict(s, model=model)
        t0 = time.time()
        rec = upscale_shot(sid, d, sm, R.Comfy(url, timeout=a.timeout), gpu, None, ffmpeg, max_windows=1,
                           out_name=f"upscale_bench_{model}")
        win = rec["windows"][0]
        spf = win["sec_per_mpx_frame"]
        whole = est_seconds(model, gpu, w, h, total, spf)
        rows.append((model, win["length"], win["seconds"], spf * w * h / 1e6, whole, time.time() - t0))
        img = os.path.join(d, f"upscale_bench_{model}", "frames", mid)
        if os.path.exists(img):
            c = os.path.join(out, f"{model}.png")
            subprocess.run([ffmpeg, "-v", "error", "-y", "-i", img, "-vf", crop, c], check=True)
            crops.append((model, c))
    log(f"bench on {gpu}, shot {sid}, {w}x{h}, {total} frames in the video:")
    for model, n, secs, spf, whole, wall in rows:
        cost = f", ~${whole / 3600 * price:.2f} at ${price:g}/h" if price else ""
        log(f"   seedvr2-{model}: {n} frames in {secs:.0f} s = {spf:.2f} s per frame; whole video "
            f"~{whole / 3600:.2f} h{cost} (with model load {wall:.0f} s)")
    inputs = sum((["-i", p] for _, p in crops), [])
    labels = "".join(f"[{i}:v]drawtext=text='{n}':x=10:y=10:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6[v{i}];"
                     for i, (n, _) in enumerate(crops))
    stack = "".join(f"[v{i}]" for i in range(len(crops))) + f"hstack=inputs={len(crops)}[o]"
    r = subprocess.run([ffmpeg, "-v", "error", "-y", *inputs, "-filter_complex", labels + stack, "-map", "[o]",
                        os.path.join(out, "compare.png")])
    if r.returncode:                                   # an ffmpeg without drawtext: the crops unlabelled, in order
        subprocess.run([ffmpeg, "-v", "error", "-y", *inputs, "-filter_complex",
                        "".join(f"[{i}:v]" for i in range(len(crops))) + f"hstack=inputs={len(crops)}[o]",
                        "-map", "[o]", os.path.join(out, "compare.png")], check=False)
    with open(os.path.join(out, "bench.json"), "w") as fh:
        json.dump({"gpu": gpu, "shot": sid, "size": [w, h], "frames_in_video": total, "price_h": price,
                   "order": [n for n, _ in crops],
                   "models": {m: {"frames": n, "seconds": s_, "sec_per_frame": round(spf, 3),
                                  "whole_video_h": round(wh / 3600, 3)} for m, n, s_, spf, wh, _ in rows}},
                  fh, indent=1)
    log(f"comparison: {os.path.join(out, 'compare.png')} ({', '.join(n for n, _ in crops)})")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    au = sub.add_parser("auto", help="serve ComfyUI, fetch the models, upscale every shot, stop")
    au.add_argument("path", help="a job's final output folder: <path>/<shot>/(realism/)frames")
    au.add_argument("--spec", help="reel.json (its \"upscale\" section)")
    au.add_argument("--shots", help="comma list (empty = the spec's, else every shot)")
    au.add_argument("--model", choices=sorted(MODELS))
    au.add_argument("--height", type=int, help="output height (1920); the width keeps the aspect")
    au.add_argument("--window", type=int, help="frames per ComfyUI run, 4n+1 (121)")
    au.add_argument("--overlap", type=int, help="frames crossfaded between windows (8)")
    au.add_argument("--color", choices=COLORS)
    au.add_argument("--bench", action="store_true", help="time the first window with each of --models, compare")
    au.add_argument("--models", default="3b,7b,7b-sharp", help="for --bench")
    au.add_argument("--port", type=int, default=8188)
    au.add_argument("--wait", type=float, default=600)
    au.add_argument("--timeout", type=float, default=3600, help="seconds per window")
    au.add_argument("--no-install", action="store_true", help="never download models (fail instead)")
    a = ap.parse_args(argv)
    return {"auto": cmd_auto}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
