#!/usr/bin/env python3
"""AI music bed for a reel (GPU, NON-COMMERCIAL projects only): a texture generated from a prompt over the reel's
length, mixed by music.py *under* the structural layers (drone, ney, drums...) as a "bed" layer.

    WORLDKIT_ALLOW_NONCOMMERCIAL=1 python3 post/musicgen.py --spec reel.json [--backend stable-audio|musicgen]
                                       [--prompt "..."] [--seconds S] [--seed N] [--out OUT/music_ai/bed.wav]
    python3 post/musicgen.py task --spec reel.json [--repo PATH] [--task-spec ../reel.json]   job.py gpu_tasks entry
    python3 post/musicgen.py plan --spec reel.json                  what would run (no GPU, no model)
    --variant NAME   the prompt of music_alternatives[NAME] -> OUT/music_ai/bed_NAME.wav

Prompt, negative prompt, backend and seed come from the spec's music "ai_bed" (or its style's), the length from
OUT/timeline.json. Long reels are generated in overlapping chunks (Stable Audio Open: up to 47 s, MusicGen: 30 s)
joined with equal-power crossfades. Output: OUT/music_ai/bed.wav (48 kHz stereo) + bed.wav.json (model, prompt,
seed, licence "non-commercial: ...", label "AI-generated music"). music.py's "bed" layer refuses a non-commercial file
unless WORLDKIT_ALLOW_NONCOMMERCIAL=1, and OUT/SOUND_CREDITS.md lists it as AI-generated.

Backends (installed by scripts/gpu_cloud_setup.sh --with-musicgen, each in its own tools/<env>):
  stable-audio  stabilityai/stable-audio-open-1.0 (Stability AI Community License; HF model gated: accept it and
                set HF_TOKEN), env tools/StableAudio, ~8 GB VRAM, 44.1 kHz stereo
  musicgen      facebook/musicgen-medium (audiocraft; weights CC-BY-NC 4.0), env tools/MusicGen, ~8 GB, 32 kHz mono
Licence switch: without WORLDKIT_ALLOW_NONCOMMERCIAL=1 the script stops before loading anything (exit 0, "skipped"),
so a commercial video can never pick up an AI bed by accident.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reelspec import REPO, Spec  # noqa: E402
import musicstyles  # noqa: E402

BACKENDS = {
    "stable-audio": {"env": "StableAudio", "chunk": 45.0, "overlap": 4.0, "vram_gb": 10,
                     "model": "stabilityai/stable-audio-open-1.0",
                     "license": "non-commercial: Stability AI Community License (stable-audio-open-1.0)"},
    "musicgen": {"env": "MusicGen", "chunk": 30.0, "overlap": 4.0, "vram_gb": 8, "model": "facebook/musicgen-medium",
                 "license": "non-commercial: CC-BY-NC-4.0 (MusicGen weights)"},
}
DEFAULT = {"prompt": "cinematic ambient bed, slow, sparse, no drums, no vocals", "negative": "vocals, drums",
           "backend": "stable-audio", "seed": 1, "steps": 100, "cfg": 7.0, "gain_db": -10}

# runs inside the backend's Python env (torch + the model library); args: json file
WORKER = r'''
import json, sys
import numpy as np
a = json.load(open(sys.argv[1]))
if a["backend"] == "stable-audio":
    import torch
    from einops import rearrange
    from stable_audio_tools import get_pretrained_model
    from stable_audio_tools.inference.generation import generate_diffusion_cond
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = get_pretrained_model(a["model"])
    model = model.to(dev)
    sr, size = cfg["sample_rate"], cfg["sample_size"]
    for k, (secs, seed) in enumerate(a["chunks"]):
        cond = [{"prompt": a["prompt"], "seconds_start": 0, "seconds_total": secs}]
        neg = [{"prompt": a["negative"], "seconds_start": 0, "seconds_total": secs}] if a["negative"] else None
        out = generate_diffusion_cond(model, steps=a["steps"], cfg_scale=a["cfg"], conditioning=cond,
                                      negative_conditioning=neg, sample_size=size, sigma_min=0.3, sigma_max=500,
                                      sampler_type="dpmpp-3m-sde", device=dev, seed=seed)
        x = rearrange(out, "b d n -> d (b n)").float().cpu().numpy()[:, :int(secs * sr)]
        np.save(a["out"] + f".{k}.npy", x)
else:
    import torch
    from audiocraft.models import MusicGen
    m = MusicGen.get_pretrained(a["model"])
    sr = m.sample_rate
    for k, (secs, seed) in enumerate(a["chunks"]):
        torch.manual_seed(seed)
        m.set_generation_params(duration=secs)
        x = m.generate([a["prompt"]])[0].float().cpu().numpy()
        np.save(a["out"] + f".{k}.npy", x)
json.dump({"sr": sr}, open(a["out"] + ".sr.json", "w"))
'''


def settings(S, args):
    v = getattr(args, "variant", None)
    M = musicstyles.expand(((S.d.get("music_alternatives") or {}).get(v) if v else S.d.get("music")) or {})
    b = {**DEFAULT, **(M.get("ai_bed") or {})}
    for k in ("prompt", "negative", "backend", "seed"):
        if getattr(args, k, None) is not None:
            b[k] = getattr(args, k)
    if b["backend"] not in BACKENDS:
        sys.exit(f"musicgen: backend {b['backend']!r} (known: {', '.join(BACKENDS)})")
    return b


def chunks(total, chunk, overlap, seed):
    """[(seconds, seed)] covering total with overlaps: n chunks of equal length <= chunk."""
    if total <= chunk:
        return [(round(total, 3), seed)]
    n = 1
    while (total + (n - 1) * overlap) / n > chunk:
        n += 1
    L = (total + (n - 1) * overlap) / n
    return [(round(L, 3), seed + k) for k in range(n)]


def join(parts, overlap_s, sr, total):
    """Chunks (each (channels, n)) joined with equal-power crossfades of overlap_s, trimmed to total seconds."""
    import numpy as np
    parts = [p if p.ndim == 2 else p[None, :] for p in parts]
    parts = [np.repeat(p, 2, 0) if p.shape[0] == 1 else p[:2] for p in parts]
    ov = int(overlap_s * sr)
    out = parts[0]
    for p in parts[1:]:
        k = min(ov, out.shape[1], p.shape[1])
        u = np.linspace(0, 1, k)
        mix = out[:, -k:] * np.cos(u * np.pi / 2) + p[:, :k] * np.sin(u * np.pi / 2)
        out = np.concatenate([out[:, :-k], mix, p[:, k:]], 1)
    return out[:, :int(total * sr)]


def gpu_task(spec_path, backend="stable-audio", repo=None, task_id=None, variant=None):
    """A job.py gpu_tasks entry: the bed is generated while the shots render (idle-GPU windows)."""
    repo = repo or '"${WORLDKIT_REPO:-%s}"' % REPO
    cmd = (f"WORLDKIT_ALLOW_NONCOMMERCIAL=1 python3 {repo}/post/musicgen.py --spec {shlex.quote(spec_path)} "
           f"--backend {backend}" + (f" --variant {variant}" if variant else ""))
    return {"id": task_id or ("music_ai_bed" + (f"_{variant}" if variant else "")), "cmd": cmd, "vram_gb": BACKENDS[backend]["vram_gb"], "priority": 2,
            "env": {"WORLDKIT_ALLOW_NONCOMMERCIAL": "1"}}


def generate(S, b, seconds, out, dry_run=False):
    B = BACKENDS[b["backend"]]
    plan = chunks(seconds, B["chunk"], B["overlap"], int(b["seed"]))
    print(f"musicgen: {b['backend']} ({B['model']}), {seconds:.2f} s in {len(plan)} chunk(s) {plan}, "
          f"prompt {b['prompt']!r}")
    if dry_run:
        return 0
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from worldkit import toolenv
    py = toolenv.python(B["env"])
    if not py:
        print(f"musicgen: skipped, tools/{B['env']} not installed (scripts/gpu_cloud_setup.sh --with-musicgen on the "
              "GPU machine)")
        return 0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    work = tempfile.mkdtemp(prefix="musicgen_", dir=os.path.dirname(out))
    try:
        job = os.path.join(work, "job.json")
        base = os.path.join(work, "chunk")
        json.dump({"backend": b["backend"], "model": B["model"], "prompt": b["prompt"], "negative": b.get("negative"),
                   "steps": b.get("steps", 100), "cfg": b.get("cfg", 7.0), "chunks": plan, "out": base}, open(job, "w"))
        wf = os.path.join(work, "worker.py")
        open(wf, "w").write(WORKER)
        subprocess.run([py, wf, job], check=True)
        import numpy as np
        sr = json.load(open(base + ".sr.json"))["sr"]
        x = join([np.load(f"{base}.{k}.npy") for k in range(len(plan))], B["overlap"], sr, seconds)
        x = x / (np.abs(x).max() + 1e-9) * 0.9
        raw = os.path.join(work, "bed.f32")
        x.T.astype("<f4").tofile(raw)
        subprocess.run([S.ffmpeg(), "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(sr), "-i", raw,
                        "-ar", "48000", out], check=True)
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    json.dump({"license": B["license"], "label": "AI-generated music", "model": B["model"], "backend": b["backend"],
               "prompt": b["prompt"], "negative": b.get("negative"), "seed": int(b["seed"]), "seconds": seconds,
               "chunks": plan, "source": "post/musicgen.py"}, open(out + ".json", "w"), indent=1)
    print(f"musicgen: {out} (+ .json sidecar; add {{\"type\": \"bed\", \"file\": \"{{out}}/music_ai/bed.wav\"}} to "
          "music.layers)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="generate", choices=["generate", "task", "plan"])
    ap.add_argument("--spec")
    ap.add_argument("--backend", choices=list(BACKENDS))
    ap.add_argument("--prompt")
    ap.add_argument("--negative")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--seconds", type=float, help="default: the reel's length (OUT/timeline.json)")
    ap.add_argument("--out", help="default OUT/music_ai/bed.wav (bed_<variant>.wav with --variant)")
    ap.add_argument("--variant", help="use music_alternatives[VARIANT] (its ai_bed / style prompt)")
    ap.add_argument("--repo", help="task: the engine path on the GPU machine")
    ap.add_argument("--task-spec", help="task: the spec path as the GPU job sees it (e.g. ../reel.json)")
    a = ap.parse_args()
    S = Spec(a.spec)
    b = settings(S, a)
    if a.cmd == "task":
        print(json.dumps(gpu_task(a.task_spec or S.path, b["backend"], a.repo, variant=a.variant), indent=1))
        return 0
    seconds = a.seconds or S.timeline()["total"]
    out = os.path.abspath(a.out or S.o("music_ai", f"bed_{a.variant}.wav" if a.variant else "bed.wav"))
    if a.cmd == "plan":
        return generate(S, b, seconds, out, dry_run=True)
    if os.environ.get("WORLDKIT_ALLOW_NONCOMMERCIAL", "0") != "1":
        print("musicgen: skipped: AI music models here are non-commercial (Stable Audio Open community licence, "
              "MusicGen CC-BY-NC weights). Set WORLDKIT_ALLOW_NONCOMMERCIAL=1 for a personal, non-commercial video.")
        return 0
    return generate(S, b, seconds, out)


if __name__ == "__main__":
    sys.exit(main())
