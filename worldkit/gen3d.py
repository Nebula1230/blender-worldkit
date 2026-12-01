"""Use AI-reconstructed 3D models (made by scripts/gen3d.sh with open-source TRELLIS on our own GPU) in a scene.

    from worldkit import gen3d
    ob = gen3d.model("cma_152161_spouted_bowl", height=0.25, max_polys=20000)   # OUT_DIR/<name>/model.glb

Off unless the project allows it: WORLDKIT_ALLOW_AI=1 (projects mix human-made and AI assets by choice).
Models live in $WORLDKIT_GEN3D (default <data>/gen3d), one folder per model with model.glb + info.json.
Every model used is listed in OUT/CREDITS.md under "AI-reconstructed", with the photo it came from.
"""
import json
import os

from . import assets, config

ROOT = os.environ.get("WORLDKIT_GEN3D", os.path.join(config.DATA, "gen3d"))


def allowed():
    return os.environ.get("WORLDKIT_ALLOW_AI", "0") == "1"


def available():
    """Names of the generated models on disk."""
    if not os.path.isdir(ROOT):
        return []
    return sorted(d for d in os.listdir(ROOT) if _model_file(os.path.join(ROOT, d)))


def _model_file(d):
    for f in ("model.glb", "model.gltf"):
        if os.path.exists(os.path.join(d, f)):
            return os.path.join(d, f)
    return None


def model(name, height=None, length=None, max_polys=None):
    if not allowed():
        raise RuntimeError("gen3d: AI-reconstructed models are off for this project (set WORLDKIT_ALLOW_AI=1 to mix them in)")
    d = os.path.join(ROOT, name)
    glb = _model_file(d)
    if not glb:
        raise RuntimeError(f"gen3d: {d}/model.glb missing (run scripts/gen3d.sh on the GPU machine first)")
    info = json.load(open(os.path.join(d, "info.json"))) if os.path.exists(os.path.join(d, "info.json")) else {}
    ob = assets.import_joined(glb, height=height, length=length, max_polys=max_polys, name=f"ai_{name}")
    ob["ai_generated"] = True
    src = info.get("source", {})
    credit = src.get("credit") or src.get("title") or "own image"
    assets._credit_add({"text": f"{name}: AI-reconstructed with TRELLIS (MIT) from {credit}", "license": "ai"})
    return ob
