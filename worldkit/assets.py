"""Human-made 3D models from outside libraries, with licences and credits tracked for every scene.

    from worldkit import assets
    hits = assets.search("donkey", licenses=("cc0", "by"))        # no login needed to search
    ob = assets.model(hits[0]["uid"], height=1.25, max_polys=8000) # needs SKETCHFAB_API_TOKEN to download
    assets.write_credits(out_dir)                                   # CREDITS.md for the caption (render.py does it)

Sources:
  - Sketchfab (CC0 and CC BY only; CC BY needs the credit line, which is recorded automatically).
    Downloading needs a free account's API token: $SKETCHFAB_API_TOKEN or ~/.config/worldkit/sketchfab_token
    (never in code or a repo). Downloads are cached in $WORLDKIT_SKETCHFAB (ship that folder; no token needed then).
  - Poly Haven (CC0) through worldkit.polyhaven; skies through worldkit.sky (credited too).
Models tagged or described as AI-generated (Meshy, Tripo, Luma, CSM, Rodin, "AI generated", ...) are refused:
the project uses human-made assets only.
"""
import json
import os
import urllib.parse
import urllib.request
import zipfile

import bpy
import bmesh

from . import config

API = "https://api.sketchfab.com/v3"
ROOT = os.environ.get("WORLDKIT_SKETCHFAB", os.path.join(config.DATA, "sketchfab"))
UA = {"User-Agent": "worldkit/1.0"}
AI_MARKERS = ("ai generated", "ai-generated", "aigenerated", "generated with ai", "text to 3d", "text-to-3d", "image to 3d",
              "image-to-3d", "meshy", "tripo", "luma genie", "lumaai", "csm.ai", "csm ai", "rodin", "hyper3d", "genie",
              "kaedim", "masterpiece x", "spline ai", "3daistudio", "#ai", " ai model")
LICENSES = {"cc0": "CC0 1.0 (public domain)", "by": "CC BY 4.0"}


def allowed():
    """Licences this run may use: $WORLDKIT_ALLOW_LICENSES (default "cc0,by"). Set it to "cc0" when the
    video will carry no credit line: CC BY models are then refused (scenes fall back to their own props)."""
    return {x.strip() for x in os.environ.get("WORLDKIT_ALLOW_LICENSES", "cc0,by").split(",") if x.strip()}


def _token_file():
    """~/.config/worldkit/sketchfab_token (mode 600), outside every repo."""
    p = os.path.expanduser("~/.config/worldkit/sketchfab_token")
    try:
        return open(p).read().strip() or None
    except OSError:
        return None


def _get(url, token=None):
    h = dict(UA)
    if token:
        h["Authorization"] = f"Token {token}"
    return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60).read())


def is_ai(m):
    text = " ".join([m.get("name", ""), m.get("description", "") or ""] + [t.get("name", "") if isinstance(t, dict) else str(t)
                                                                         for t in m.get("tags", [])]).lower()
    return any(k in text for k in AI_MARKERS)


def search(query, licenses=("cc0", "by"), count=24, max_faces=None, min_faces=None):
    """Downloadable models matching query, CC0/CC BY only, AI-generated ones removed. No login needed."""
    out = []
    for lic in licenses:
        q = {"type": "models", "q": query, "downloadable": "true", "license": lic, "count": count, "sort_by": "-likeCount"}
        if max_faces:
            q["max_face_count"] = max_faces
        if min_faces:
            q["min_face_count"] = min_faces
        try:
            res = _get(f"{API}/search?{urllib.parse.urlencode(q)}")
        except Exception as e:
            print(f"[assets] search {query!r} ({lic}) failed: {type(e).__name__}", flush=True)
            continue
        for m in res.get("results", []):
            if is_ai(m):
                continue
            out.append({"uid": m["uid"], "name": m.get("name"), "author": (m.get("user") or {}).get("displayName"),
                        "license": lic, "faces": m.get("faceCount"), "likes": m.get("likeCount"),
                        "url": m.get("viewerUrl")})
    return out


def _credit_add(entry):
    sc = bpy.context.scene
    lst = json.loads(sc.get("worldkit_credits", "[]"))
    if entry not in lst:
        lst.append(entry)
    sc["worldkit_credits"] = json.dumps(lst)


def credit(text):
    """Record a free-form credit line (skies, textures...) for this scene."""
    _credit_add({"text": text})


def fetch(uid):
    """Download a Sketchfab model's glTF (cached). Returns (path to .gltf, model info)."""
    d = os.path.join(ROOT, uid)
    info_p = os.path.join(d, "info.json")
    if os.path.exists(info_p):
        info = json.load(open(info_p))
        for root, _, files in os.walk(d):
            for f in files:
                if f.endswith((".gltf", ".glb")):
                    return os.path.join(root, f), info
    info = _get(f"{API}/models/{uid}")
    lic_d = info.get("license") or {}
    lic = lic_d.get("slug") or {"CC Attribution": "by", "CC0 Public Domain": "cc0"}.get(lic_d.get("label", ""), "")
    if lic not in LICENSES:
        raise RuntimeError(f"assets: {uid} licence {lic!r} not allowed (CC0 / CC BY only)")
    if is_ai(info):
        raise RuntimeError(f"assets: {uid} looks AI-generated; refused")
    token = os.environ.get("SKETCHFAB_API_TOKEN") or _token_file()
    if not token:
        raise RuntimeError("assets: set SKETCHFAB_API_TOKEN (free Sketchfab account > Settings > Password & API) to download")
    dl = _get(f"{API}/models/{uid}/download", token=token)
    url = (dl.get("gltf") or {}).get("url")
    if not url:
        raise RuntimeError(f"assets: no glTF download for {uid}")
    os.makedirs(d, exist_ok=True)
    zp = os.path.join(d, "model.zip")
    with open(zp + ".part", "wb") as fh:
        fh.write(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600).read())
    os.replace(zp + ".part", zp)
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():                                    # no path escapes from the archive
            if n.startswith("/") or ".." in n.split("/"):
                raise RuntimeError(f"assets: unsafe path in {uid} archive: {n}")
        z.extractall(d)
    os.remove(zp)                                                 # keep the extracted model only
    keep = {"uid": uid, "name": info.get("name"), "author": (info.get("user") or {}).get("displayName"),
            "license": lic, "url": info.get("viewerUrl")}
    json.dump(keep, open(info_p, "w"), indent=1)
    return fetch(uid)


def model(uid, height=None, length=None, max_polys=None, name=None):
    """Import a model as ONE mesh object at the origin, standing on z = 0, optionally scaled to a real height
    (or length) in metres and decimated. Not linked to the scene (use it as an instancing variant or link it)."""
    path, info = fetch(uid)
    if info["license"] not in allowed():
        raise RuntimeError(f"assets: {info['name']!r} is {LICENSES[info['license']]}, not allowed in this run "
                           f"(WORLDKIT_ALLOW_LICENSES={','.join(sorted(allowed()))})")
    ob = import_joined(path, height=height, length=length, max_polys=max_polys, name=name or (info["name"] or uid))
    title, author, lic_name, url = info["name"], info["author"], LICENSES[info["license"]], info["url"]
    _credit_add({"text": f"\u201c{title}\u201d by {author} (Sketchfab), {lic_name}, {url}", "license": info["license"]})
    return ob


def import_joined(path, height=None, length=None, max_polys=None, name="asset"):
    """Import a glTF/GLB as ONE mesh object at the origin, standing on z = 0, optionally scaled to a real height
    (or length) in metres and decimated. Not linked to the scene."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"assets: {path} has no mesh")
    bpy.context.view_layer.update()
    bm = bmesh.new()
    mats = []
    for o in meshes:
        b2 = bmesh.new()
        b2.from_mesh(o.data)
        b2.transform(o.matrix_world)
        base = len(mats)
        mats += list(o.data.materials)
        for f in b2.faces:
            f.material_index += base
        tme = bpy.data.meshes.new("_t")
        b2.to_mesh(tme)
        b2.free()
        bm.from_mesh(tme)
        bpy.data.meshes.remove(tme)
    xs, ys, zs = ([v.co[i] for v in bm.verts] for i in range(3))
    bmesh.ops.translate(bm, verts=list(bm.verts), vec=(-(min(xs) + max(xs)) / 2, -(min(ys) + max(ys)) / 2, -min(zs)))
    s = 1.0
    if height:
        s = height / max(1e-6, max(zs) - min(zs))
    elif length:
        s = length / max(1e-6, max(max(xs) - min(xs), max(ys) - min(ys)))
    if s != 1.0:
        bmesh.ops.scale(bm, vec=(s, s, s), verts=list(bm.verts))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    if max_polys and len(me.polygons) > max_polys:
        bpy.context.scene.collection.objects.link(ob)
        from . import polyhaven as ph
        ph.decimate(ob, max_polys)
        bpy.context.scene.collection.objects.unlink(ob)
    return ob


def write_credits(out_dir, scene=None):
    """OUT/CREDITS.md: every external asset this scene used, with its licence (CC BY lines must go in the caption)."""
    sc = scene or bpy.context.scene
    lst = json.loads(sc.get("worldkit_credits", "[]"))
    if not lst:
        return None
    p = os.path.join(out_dir, "CREDITS.md")
    ai = [e for e in lst if e.get("license") == "ai"]
    lines = ["# Credits", "", "Assets used in this render" + (" (includes AI-reconstructed models, listed below)." if ai else
                                                           " (human-made; no AI-generated assets)."), ""]
    by = [e for e in lst if e.get("license") == "by"]
    if by:
        lines += ["CC BY: put these lines in the caption or description:", ""] + [f"- {e['text']}" for e in by] + [""]
    if ai:
        lines += ["AI-reconstructed 3D models (open-source TRELLIS on our GPU; disclose if the platform asks):", ""] + \
                 [f"- {e['text']}" for e in ai] + [""]
    nc = [e for e in lst if e.get("license") not in ("by", "ai") and "non-commercial" in (e.get("license", "") + e.get("text", "")).lower()]
    if nc:
        lines += ["Non-commercial (personal videos only: remove before any monetised use):", ""] + [f"- {e['text']}" for e in nc] + [""]
    mo = [e for e in lst if e.get("license") == "motion" or e.get("kind") == "motion"]
    mo = [e for e in mo if e not in nc]
    if mo:
        lines += ["Motion (capture libraries, captured or generated motion):", ""] + [f"- {e['text']}" for e in mo] + [""]
    rest = [e for e in lst if e.get("license") not in ("by", "ai") and e not in nc and e not in mo]
    lines += ["Other (CC0, no credit required, listed for the record):", ""] + [f"- {e['text']}" for e in rest]
    with open(p, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return p
