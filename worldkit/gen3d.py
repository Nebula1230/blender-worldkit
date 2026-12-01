"""Use AI-reconstructed 3D models (made by scripts/gen3d.sh with open-source TRELLIS on our own GPU) in a scene.

    from worldkit import gen3d
    ob = gen3d.model("cma_152161_spouted_bowl", height=0.25, max_polys=20000)   # OUT_DIR/<name>/model.glb

Off unless the project allows it: WORLDKIT_ALLOW_AI=1 (projects mix human-made and AI assets by choice).
Models live in $WORLDKIT_GEN3D (default <data>/gen3d), one folder per model with model.glb + info.json.
Every model used is listed in OUT/CREDITS.md under "AI-reconstructed", with the photo or prompt it came from.

Licence switch (generic, default off): WORLDKIT_ALLOW_NONCOMMERCIAL=1 says the project is personal /
non-commercial. Only then are models exported with TRELLIS's nvdiffrast texture bake (info.json "export":
"textured-noncommercial", and models made before the export field existed, which used that bake) loaded; they
are labelled "non-commercial" in CREDITS.md. With the switch off only licence-safe "vertex-colors" models load,
so a monetised project can never pick up a non-commercial asset by accident.
"""
import json
import os

from . import assets, config

ROOT = os.environ.get("WORLDKIT_GEN3D", os.path.join(config.DATA, "gen3d"))


def allowed():
    return os.environ.get("WORLDKIT_ALLOW_AI", "0") == "1"


def noncommercial_allowed():
    """True when the project declares itself non-commercial (WORLDKIT_ALLOW_NONCOMMERCIAL=1; default off)."""
    return os.environ.get("WORLDKIT_ALLOW_NONCOMMERCIAL", "0") == "1"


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


def info(name, root=None):
    """info.json of a generated model ({} if missing), with "export" and "commercial" filled in for models made
    before those fields existed (TRELLIS to_glb: nvdiffrast bake, non-commercial)."""
    d = os.path.join(root or ROOT, name)
    p = os.path.join(d, "info.json")
    inf = json.load(open(p)) if os.path.exists(p) else {}
    inf.setdefault("export", "textured-noncommercial")
    inf.setdefault("commercial", inf["export"] == "vertex-colors")
    return inf


def check_licence(inf, what):
    """Raise unless the model's export licence fits this project (see the module doc)."""
    if not inf.get("commercial", False) and not noncommercial_allowed():
        raise RuntimeError(f"gen3d: {what} was exported as {inf.get('export')!r} (non-commercial licence); set "
                           "WORLDKIT_ALLOW_NONCOMMERCIAL=1 for a non-commercial project, or regenerate it with "
                           "scripts/gen3d.sh --export vertex-colors")


def credit_text(name, inf, generator="TRELLIS (MIT)"):
    src = inf.get("source", {})
    credit = src.get("credit") or src.get("title") or "own image"
    nc = "" if inf.get("commercial", False) else ", non-commercial texture bake (nvdiffrast)"
    return f"{name}: AI-reconstructed with {generator} from {credit}{nc}"


def vertex_color_material(ob, name="ai_vertex_color"):
    """Give a vertex-coloured mesh (licence-safe export) a material that shows its colour attribute."""
    me = ob.data
    if not len(me.color_attributes) or any(m and m.use_nodes and any(n.type == "TEX_IMAGE" for n in m.node_tree.nodes)
                                           for m in me.materials):
        return None
    import bpy
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        a = nt.nodes.new("ShaderNodeVertexColor")
        nt.links.new(a.outputs["Color"], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = 0.7
    me.materials.clear()
    me.materials.append(m)
    return m


def model(name, height=None, length=None, max_polys=None):
    if not allowed():
        raise RuntimeError("gen3d: AI-reconstructed models are off for this project (set WORLDKIT_ALLOW_AI=1 to mix them in)")
    d = os.path.join(ROOT, name)
    glb = _model_file(d)
    if not glb:
        raise RuntimeError(f"gen3d: {d}/model.glb missing (run scripts/gen3d.sh on the GPU machine first)")
    inf = info(name)
    check_licence(inf, name)
    ob = assets.import_joined(glb, height=height, length=length, max_polys=max_polys, name=f"ai_{name}")
    vertex_color_material(ob)
    ob["ai_generated"] = True
    ob["ai_export"] = inf["export"]
    assets._credit_add({"text": credit_text(name, inf), "license": "ai"})
    return ob
