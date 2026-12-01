"""Hero plug-ins: the object a story follows (worldkit.hero), its painted mark (worldkit.decal), light cards on it
(worldkit.lighting), and generic hero builders / stroke sets."""
from ..registry import P, get, register

PROC = "procedural"
MARK_DOC = "{strokes, colour, reveal, fill, aspect, wear, opacity, image_size}"


def strokes_from(ctx, spec):
    """Brush strokes for worldkit.decal from a spec value: a strokes plug-in name, or a list whose items are
    {line: [[x, y], ...], w}, {arc: [cx, cy, rx, ry, (a0, a1)], w}, {rounded_rect: [x0, x1, y0, y1, r], w},
    {plugin: name, ...params}, or raw [[[x, y], ...], w] polylines."""
    from worldkit import decal
    if isinstance(spec, str):
        return list(get(spec).fn(ctx))
    out = []
    for it in spec or []:
        if isinstance(it, dict):
            w = it.get("w", 11.0)
            if "line" in it:
                out.append(decal.line(it["line"], w))
            elif "arc" in it:
                out.append(decal.arc(*it["arc"], w=w))
            elif "rounded_rect" in it:
                out.append(decal.rounded_rect(*it["rounded_rect"], w=w))
            elif "plugin" in it:
                out += list(get(it["plugin"]).fn(ctx, **{k: v for k, v in it.items() if k != "plugin"}))
            else:
                raise ValueError(f"stroke {it!r}: one of line, arc, rounded_rect, plugin")
        else:
            pts, w = it
            out.append(decal.line(pts, w))
    return out


def _mark(ctx, mark):
    if not mark:
        return None
    m = {k: v for k, v in mark.items() if v is not None}
    m["strokes"] = strokes_from(ctx, mark.get("strokes"))
    for k in ("reveal", "image_size"):
        if k in m:
            m[k] = tuple(m[k])
    if "colour" in m:
        m["colour"] = tuple(tuple(c) for c in m["colour"])
    return m


def _hero(ctx, name):
    from worldkit import hero
    H = ctx.heroes.get(name)
    if H is None:
        H = ctx.heroes[name] = hero.Hero(name)
    return H


def _subject(ctx, v):
    """An object for a hero ref, an object ref / name, or a point."""
    if isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v):
        return tuple(v)
    if hasattr(v, "obj") and hasattr(v, "mark"):                 # a worldkit.hero.Hero
        return v.obj
    return ctx.obj(v)


@register("hero.make", doc="Build the story's hero with a builder plug-in (origin bottom centre, size = x, y, z "
          "extents), optionally with a painted mark on one face. Result: the worldkit.hero.Hero (@hero.<name>, "
          "@hero.<name>.obj, @hero.<name>.mark). Usually generated from a shot's `hero:`.",
          params={"name": P("str", "hero"), "builder": P("str", doc="a builder plug-in"), "params": P("dict", {}),
                  "size": P("vec3", [1.3, 1.0, 0.85]), "face": P("str", "-Y", choices=("+X", "-X", "+Y", "-Y")),
                  "mark": P("dict", None, doc=MARK_DOC), "location": P("vec3", None), "rotation_z": P("float", None)},
          cost="cpu-build", licence=PROC, example={"name": "block", "builder": "core.box", "size": [1.3, 1.0, 0.85]})
def make(ctx, name, builder, params, size, face, mark, location, rotation_z):
    import math
    H = _hero(ctx, name)
    b = get(builder)
    ob = H.make(lambda sz: b.fn(ctx, tuple(sz), **(params or {})), tuple(size), face=face, mark=_mark(ctx, mark), name=name)
    if location is not None:
        ob.location = tuple(location)
    if rotation_z is not None:
        ob.rotation_euler.z = math.radians(rotation_z)
    return H


@register("hero.adopt", doc="Make an object an earlier step built (e.g. a kit's hero piece: @wall.hero) the hero, "
          "and paint its mark. Size defaults to the object's 'dims' property, else its dimensions.",
          params={"name": P("str", "hero"), "object": P("obj"), "face": P("str", "-Y", choices=("+X", "-X", "+Y", "-Y")),
                  "size": P("vec3", None), "mark": P("dict", None, doc=MARK_DOC)},
          cost="free", licence=PROC, example={"name": "block", "object": "@wall.hero", "mark": {"strokes": "decal.sample_mark"}})
def adopt(ctx, name, object, face, size, mark):
    import bpy
    ob = ctx.obj(object)
    bpy.context.view_layer.update()
    sz = tuple(size) if size else tuple(ob.get("dims") or ob.dimensions)
    H = _hero(ctx, name)
    H.make(lambda _sz: ob, sz, face=face, mark=_mark(ctx, mark), name=ob.name)       # the builder returns it as is
    return H


@register("hero.swap", doc="Replace a stand-in (same parent, place, rotation and bounds) by the hero.",
          params={"name": P("str", "hero"), "old": P("obj"), "builder": P("str"), "params": P("dict", {}),
                  "face": P("str", None, choices=("+X", "-X", "+Y", "-Y")), "toward": P("vec3", None),
                  "mark": P("dict", None, doc=MARK_DOC)},
          cost="cpu-build", licence=PROC, example={"name": "block", "old": "cargo_3", "builder": "core.box"})
def swap(ctx, name, old, builder, params, face, toward, mark):
    H = _hero(ctx, name)
    b = get(builder)
    H.swap(ctx.obj(old), lambda sz: b.fn(ctx, tuple(sz), **(params or {})), face=face,
           toward=tuple(toward) if toward else None, mark=_mark(ctx, mark))
    return H


@register("hero.point", doc="Track a fixed place (its empty spot, later) as well as or instead of the object.",
          params={"name": P("str", "hero"), "p": P("vec3"), "radius": P("float", 1.0, range=(0, None))},
          cost="free", licence=PROC, example={"name": "block", "p": [3.0, -18.2, 123.5]})
def point(ctx, name, p, radius):
    H = _hero(ctx, name)
    H.point(tuple(p), radius=radius)
    return H


@register("hero.finish", doc="After the camera is animated: depth of field on the mark (or the object) and the "
          "screen tracks (OUT/tracks.json) with the safe-frame count. Generated for every shot hero.",
          params={"hero": P("ref", doc="@hero.<name>"), "focus": P("bool", True), "fstop": P("float", 4.0, range=(0.5, 64)),
                  "track": P("str", "block"), "spot": P("str", "spot"), "radius": P("float", None)},
          cost="free", licence=PROC, stage="after_camera", example={"hero": "@hero.block", "fstop": 4.0})
def finish(ctx, hero, focus, fstop, track, spot, radius):
    return hero.finish(ctx.scene, focus=focus, fstop=fstop, track_name=track, spot_name=spot, radius=radius)


@register("decal.mark", doc="Paint brush strokes on one face of any box-like object (origin bottom centre), "
          "optionally revealed stroke by stroke over a time window.",
          params={"object": P("obj"), "strokes": P("strokes"), "face": P("str", "-Y", choices=("+X", "-X", "+Y", "-Y")),
                  "size": P("vec3", None, doc="default: the object's dims / dimensions"), "name": P("str", "mark"),
                  "colour": P("list", None, doc="[[dark rgb], [light rgb]]"), "reveal": P("vec2", None),
                  "wear": P("float", 0.0, range=(0, 1)), "opacity": P("float", 0.93, range=(0, 1)),
                  "fill": P("float", 0.86, range=(0.05, 1)), "aspect": P("float", 2.0), "image_size": P("vec2", [1024, 512])},
          cost="free", licence=PROC, example={"object": "@wall.hero", "strokes": "decal.sample_mark", "reveal": [0.5, 2.0]})
def decal_mark(ctx, object, strokes, face, size, name, colour, reveal, wear, opacity, fill, aspect, image_size):
    import bpy
    from worldkit import decal
    ob = ctx.obj(object)
    bpy.context.view_layer.update()
    sz = tuple(size) if size else tuple(ob.get("dims") or ob.dimensions)
    img = decal.image(name + "_img", strokes_from(ctx, strokes), size=tuple(image_size))
    kw = {"colour": tuple(tuple(c) for c in colour)} if colour else {}
    m = decal.material(name + "_paint", img, reveal=tuple(reveal) if reveal else None, wear=wear, opacity=opacity, **kw)
    return decal.on_face(ob, face, sz, m, name=name, fill=fill, aspect=aspect)


@register("decal.sample_mark", kind="strokes", doc="A generic sample mark (rounded frame, ring, two bars) in a "
          "1024 x 512 image: a placeholder until a kit's mark (e.g. egypt_ok.crew_mark) or the video's own.",
          params={"w": P("float", 13.0, range=(1, 80), doc="brush width (px)")}, cost="free", licence=PROC,
          example={"w": 13})
def sample_mark(ctx, w=13.0):
    from worldkit import decal
    return [decal.rounded_rect(120, 900, 110, 400, 110, w=w + 1), decal.arc(330, 255, 70, 70, w=w - 1),
            decal.line([(520, 170), (520, 340)], w + 1), decal.line([(600, 255), (820, 255)], w - 1)]


@register("core.box", kind="builder", doc="A bevelled box with a plain material (origin bottom centre): the reel "
          "template's placeholder hero. Swap in a kit builder (egypt_ok.block) for the real thing.",
          params={"color": P("color", [0.8, 0.75, 0.65]), "bevel": P("float", 0.02, range=(0, 1)),
                  "material": P("str", "stone")},
          cost="free", licence=PROC, example={"color": [0.8, 0.75, 0.65]})
def box(ctx, size, color=(0.8, 0.75, 0.65), bevel=0.02, material="stone"):
    import bmesh
    import bpy
    L, D, H = size
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x, v.co.y, v.co.z = v.co.x * L, v.co.y * D, (v.co.z + 0.5) * H
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect="EDGES")
    me = bpy.data.meshes.new("hero")
    bm.to_mesh(me)
    bm.free()
    m = bpy.data.materials.get(material) or bpy.data.materials.new(material)
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*color[:3], 1)
    me.materials.append(m)
    return bpy.data.objects.new("hero", me)


@register("lighting.card", doc="A light card aimed at a subject, placed from the camera and the sun like a gaffer "
          "would: rim (behind, warm), fill (camera side, cool, soft), kicker (grazing). Invisible to the camera.",
          params={"subject": P("any", "@hero", doc="@hero.<name>, an object (@ref / name) or a point"),
                  "kind": P("str", "rim", choices=("rim", "fill", "kicker")), "strength": P("float", 1.0, range=(0, 100)),
                  "size": P("float", None, range=(0.01, None)), "color": P("color", None), "follow": P("bool", False),
                  "name": P("str", None), "frame": P("int", None, doc="frame the placement is computed at"),
                  "aim": P("str", "object", choices=("object", "mark"), doc="a hero's object or its mark")},
          cost="gpu", licence=PROC, stage="after_camera", example={"subject": "@hero.block", "kind": "rim", "strength": 1.5})
def card(ctx, subject, kind, strength, size, color, follow, name, frame, aim):
    from worldkit import lighting
    if hasattr(subject, "obj") and hasattr(subject, "mark"):
        subj = (subject.mark if aim == "mark" and subject.mark is not None else subject.obj)
    else:
        subj = _subject(ctx, subject)
    return lighting.card(subj, kind=kind, strength=strength, size=size, color=tuple(color) if color else None,
                         scene=ctx.scene, follow=follow, name=name, frame=frame)
