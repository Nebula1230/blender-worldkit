#!/usr/bin/env python3
"""Image -> textured 3D model with Microsoft TRELLIS (MIT), on the GPU. Run through scripts/gen3d.sh (it activates
the "gen3d" env made by scripts/gen3d_setup.sh).

    bash scripts/gen3d.sh IMAGES_DIR OUT_DIR [--seed 1] [--texture 2048] [--simplify 0.95] [--force]

For every image IMAGES_DIR/<name>.(jpg|png|webp) it writes OUT_DIR/<name>/model.glb and info.json. If the image
has a sidecar IMAGES_DIR/<name>.json (worldkit.museum writes one: title, museum, licence, url), its credit is
carried into info.json, so worldkit.gen3d can list "AI-reconstructed from <museum photo>" in CREDITS.md.
Existing models are skipped (resume), unless --force.

Best inputs: one object, whole and centred, plain or removable background (museum photos are ideal).
"""
import argparse
import glob
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRELLIS = os.path.join(os.environ.get("WORLDKIT_TOOLS", os.path.join(REPO, "tools")), "TRELLIS")
os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")
sys.path.insert(0, TRELLIS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--texture", type=int, default=2048)
    ap.add_argument("--simplify", type=float, default=0.95)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    from PIL import Image
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import postprocessing_utils

    imgs = sorted(p for ext in ("jpg", "jpeg", "png", "webp") for p in glob.glob(os.path.join(a.images, f"*.{ext}")))
    if not imgs:
        raise SystemExit(f"gen3d: no images in {a.images}")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    pipe = TrellisImageTo3DPipeline.from_pretrained("JeffreyXiang/TRELLIS-image-large")
    pipe.cuda()
    print(f"GEN3D model loaded in {time.time() - t0:.0f} s; {len(imgs)} image(s)", flush=True)
    done = 0
    for p in imgs:
        name = os.path.splitext(os.path.basename(p))[0]
        d = os.path.join(a.out, name)
        glb_path = os.path.join(d, "model.glb")
        if os.path.exists(glb_path) and not a.force:
            print(f"GEN3D {name}: exists, skipped", flush=True)
            continue
        os.makedirs(d, exist_ok=True)
        t = time.time()
        try:
            img = Image.open(p)
            out = pipe.run(img, seed=a.seed,
                           sparse_structure_sampler_params={"steps": a.steps, "cfg_strength": 7.5},
                           slat_sampler_params={"steps": a.steps, "cfg_strength": 3.0})
            glb = postprocessing_utils.to_glb(out["gaussian"][0], out["mesh"][0], simplify=a.simplify, texture_size=a.texture)
            glb.export(glb_path)
        except Exception as e:                                       # one bad image never stops the batch
            print(f"GEN3D {name}: FAILED {type(e).__name__}: {e}", flush=True)
            continue
        side = os.path.splitext(p)[0] + ".json"
        source = json.load(open(side)) if os.path.exists(side) else {"title": name, "credit": "own image"}
        info = {"name": name, "ai": True, "license": "ai", "generator": "TRELLIS-image-large (Microsoft, MIT licence)",
                "source": source, "seed": a.seed, "seconds": round(time.time() - t, 1)}
        json.dump(info, open(os.path.join(d, "info.json"), "w"), indent=1)
        done += 1
        print(f"GEN3D {name}: {time.time() - t:.0f} s -> {glb_path}", flush=True)
    print(f"GEN3D done: {done} new model(s) in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
