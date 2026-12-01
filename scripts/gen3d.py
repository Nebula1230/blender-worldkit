#!/usr/bin/env python3
"""Image or text -> 3D model with Microsoft TRELLIS (MIT), on the GPU. Run through scripts/gen3d.sh (it activates
the "gen3d" env made by scripts/gen3d_setup.sh).

    bash scripts/gen3d.sh IMAGES_DIR OUT_DIR [--seed 1] [--simplify 0.95] [--force]
    bash scripts/gen3d.sh --text PROMPTS.txt OUT_DIR       # one "name: prompt" per line (TRELLIS-text-xlarge)
    bash scripts/gen3d.sh IMAGES_DIR OUT_DIR --export textured-noncommercial --texture 2048

For every image IMAGES_DIR/<name>.(jpg|png|webp) (or every prompt line) it writes OUT_DIR/<name>/model.glb and
info.json. If the image has a sidecar IMAGES_DIR/<name>.json (worldkit.museum writes one: title, museum, licence,
url), its credit is carried into info.json, so worldkit.gen3d can list "AI-reconstructed from <museum photo>" in
CREDITS.md. Existing models are skipped (resume), unless --force.

Export modes (recorded in info.json as "export" and "commercial"):
  vertex-colors (licence-safe): the TRELLIS mesh with per-vertex colours taken from the decoded 3D Gaussians
      (nearest Gaussian's base colour; no rendering) or, if absent, from the mesh decoder's colours. Only MIT
      TRELLIS code + numpy/torch/trimesh run: neither nvdiffrast (NVIDIA Source Code License, non-commercial) nor
      diffoctreerast (no commercial use). Blender shows the colours through worldkit.gen3d's material.
  textured-noncommercial (better look): TRELLIS's own postprocessing_utils.to_glb (UV texture baked and holes
      filled with nvdiffrast). Non-commercial use only: a warning is printed and the model is marked;
      worldkit.gen3d loads it only when the project sets WORLDKIT_ALLOW_NONCOMMERCIAL=1.
Default: textured-noncommercial when WORLDKIT_ALLOW_NONCOMMERCIAL=1 (a personal / non-commercial project), else
vertex-colors. A monetised project leaves the switch off and only ever gets licence-safe models.

Best inputs: one object, whole and centred, plain or removable background (museum photos are ideal). Characters to
be rigged (worldkit.characters): full body, arms slightly away from the body (A or T pose), feet apart, front view,
plain background; text prompts likewise ("..., full body, T-pose, standing, plain background").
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

EXPORTS = ("vertex-colors", "textured-noncommercial")
NONCOMMERCIAL = os.environ.get("WORLDKIT_ALLOW_NONCOMMERCIAL", "0") == "1"
SH_C0 = 0.28209479177387814                         # degree-0 spherical harmonic: colour = 0.5 + C0 * f_dc
# TRELLIS works Z-up; glTF is Y-up (the same turn TRELLIS's own to_glb applies)
Z_UP_TO_Y_UP = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))


def _np(t):
    return t.detach().float().cpu().numpy() if hasattr(t, "detach") else t


def gaussian_colors(gaussian, points, chunk=8192):
    """Base colour of the nearest decoded Gaussian for each point (N x 3, 0..1). No rasteriser involved."""
    import numpy as np
    import torch
    xyz = gaussian.get_xyz.detach()
    feats = gaussian.get_features.detach()                         # (G, 1 + rest, 3) or (G, 3)
    dc = feats[:, 0, :] if feats.dim() == 3 else feats[:, :3]
    rgb = (0.5 + SH_C0 * dc).clamp(0.0, 1.0)
    pts = torch.as_tensor(points, device=xyz.device, dtype=xyz.dtype)
    out = []
    for i in range(0, len(pts), chunk):
        d = torch.cdist(pts[i:i + chunk], xyz)
        out.append(rgb[d.argmin(dim=1)])
    return np.concatenate([_np(o) for o in out]) if out else np.zeros((0, 3))


def export_vertex_colors(out, path, simplify=0.0):
    """Licence-safe GLB: TRELLIS mesh + per-vertex colours (Gaussians first, else the mesh decoder's colours)."""
    import numpy as np
    import trimesh
    mesh = out["mesh"][0]
    v = _np(mesh.vertices)
    f = _np(mesh.faces).astype(np.int64)
    source = "gaussians"
    try:
        col = gaussian_colors(out["gaussian"][0], v)
    except Exception as e:                                         # no gaussian decoded: the mesh decoder colours
        attrs = getattr(mesh, "vertex_attrs", None)
        if attrs is None or attrs.shape[1] < 3:
            raise RuntimeError(f"no colour source ({type(e).__name__}: {e})")
        col = np.clip(_np(attrs)[:, :3], 0.0, 1.0)
        source = "mesh decoder"
    if simplify and simplify > 0:
        try:                                                       # optional, MIT: pip install fast-simplification
            import fast_simplification
            v2, f2 = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), simplify)
            if source == "gaussians":
                col = gaussian_colors(out["gaussian"][0], v2)
            else:                                                  # nearest original vertex's colour
                import torch
                idx = torch.cdist(torch.as_tensor(v2), torch.as_tensor(v)).argmin(dim=1).numpy()
                col = col[idx]
            v, f = v2, f2.astype(np.int64)
        except ImportError:
            print("GEN3D fast-simplification not installed: full-resolution mesh kept", flush=True)
    v = v @ np.array(Z_UP_TO_Y_UP).T
    rgba = np.concatenate([(col * 255).round().astype(np.uint8), np.full((len(col), 1), 255, np.uint8)], axis=1)
    trimesh.Trimesh(vertices=v, faces=f, vertex_colors=rgba, process=False).export(path)
    return {"faces": int(len(f)), "vertices": int(len(v)), "colors": source}


def export_textured(out, path, simplify, texture):
    """TRELLIS's own textured GLB (nvdiffrast bake): NON-COMMERCIAL."""
    from trellis.utils import postprocessing_utils
    glb = postprocessing_utils.to_glb(out["gaussian"][0], out["mesh"][0], simplify=simplify, texture_size=texture)
    glb.export(path)
    return {"texture": texture}


def _jobs(a):
    """[(name, input, source credit)] for images or prompt lines."""
    if a.text:
        jobs = []
        for line in open(a.src, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            name, prompt = (s.strip() for s in line.split(":", 1))
            jobs.append((name, prompt, {"title": name, "credit": f"text prompt “{prompt}”", "prompt": prompt}))
        return jobs
    imgs = sorted(p for ext in ("jpg", "jpeg", "png", "webp") for p in glob.glob(os.path.join(a.src, f"*.{ext}")))
    out = []
    for p in imgs:
        name = os.path.splitext(os.path.basename(p))[0]
        side = os.path.splitext(p)[0] + ".json"
        out.append((name, p, json.load(open(side)) if os.path.exists(side) else {"title": name, "credit": "own image"}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="images folder, or a prompts file with --text")
    ap.add_argument("out")
    ap.add_argument("--text", action="store_true", help="src is a prompts file (name: prompt per line)")
    ap.add_argument("--model", default=None, help="HF model id (default TRELLIS-image-large / TRELLIS-text-xlarge)")
    ap.add_argument("--export", choices=EXPORTS, default=None,
                    help="default: textured-noncommercial if WORLDKIT_ALLOW_NONCOMMERCIAL=1, else vertex-colors")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--texture", type=int, default=2048)
    ap.add_argument("--simplify", type=float, default=0.95)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    a.export = a.export or ("textured-noncommercial" if NONCOMMERCIAL else "vertex-colors")
    if a.export == "textured-noncommercial":
        print("GEN3D WARNING: textured-noncommercial bakes textures with nvdiffrast (NVIDIA Source Code License: "
              "non-commercial use only). Models are marked \"commercial\": false; worldkit.gen3d loads them only "
              "with WORLDKIT_ALLOW_NONCOMMERCIAL=1. Never use them in a monetised video.", flush=True)

    jobs = _jobs(a)
    if not jobs:
        raise SystemExit(f"gen3d: nothing to do in {a.src}")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    if a.text:
        from trellis.pipelines import TrellisTextTo3DPipeline
        model = a.model or "JeffreyXiang/TRELLIS-text-xlarge"
        pipe = TrellisTextTo3DPipeline.from_pretrained(model)
    else:
        from PIL import Image
        from trellis.pipelines import TrellisImageTo3DPipeline
        model = a.model or "JeffreyXiang/TRELLIS-image-large"
        pipe = TrellisImageTo3DPipeline.from_pretrained(model)
    pipe.cuda()
    print(f"GEN3D {model} loaded in {time.time() - t0:.0f} s; {len(jobs)} job(s); export {a.export}", flush=True)
    done = 0
    for name, src, source in jobs:
        d = os.path.join(a.out, name)
        glb_path = os.path.join(d, "model.glb")
        if os.path.exists(glb_path) and not a.force:
            print(f"GEN3D {name}: exists, skipped", flush=True)
            continue
        os.makedirs(d, exist_ok=True)
        t = time.time()
        try:
            out = pipe.run(src if a.text else Image.open(src), seed=a.seed, formats=["mesh", "gaussian"],
                           sparse_structure_sampler_params={"steps": a.steps, "cfg_strength": 7.5},
                           slat_sampler_params={"steps": a.steps, "cfg_strength": 3.0})
            if a.export == "vertex-colors":
                extra = export_vertex_colors(out, glb_path, a.simplify)
            else:
                extra = export_textured(out, glb_path, a.simplify, a.texture)
        except Exception as e:                                       # one bad input never stops the batch
            print(f"GEN3D {name}: FAILED {type(e).__name__}: {e}", flush=True)
            continue
        info = {"name": name, "ai": True, "license": "ai", "export": a.export,
                "commercial": a.export == "vertex-colors",
                "generator": f"{model.split('/')[-1]} (Microsoft TRELLIS, MIT licence)", "source": source,
                "seed": a.seed, "seconds": round(time.time() - t, 1), **extra}
        json.dump(info, open(os.path.join(d, "info.json"), "w"), indent=1)
        done += 1
        print(f"GEN3D {name}: {time.time() - t:.0f} s -> {glb_path} ({a.export})", flush=True)
    print(f"GEN3D done: {done} new model(s) in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
