"""The hero object of a story ("follow one block", "follow one letter"...): build it, put it in the place of a
stand-in (a cargo, a load), make its marked face look at the camera, and register it so the shot focuses on
it and records where it appears on screen (OUT/tracks.json, for an overlay ring or label).

    from worldkit import hero, decal
    H = hero.Hero("hero_block", size=(1.3, 1.0, 0.85))        # one identity: the same size in every shot
    ob = H.make(builder, face="-Y", mark=dict(strokes=S, colour=(...), reveal=(4.0, 5.7)))
    ob = H.swap(stand_in, builder, toward=(0, -1, 0))           # stand-in's place, parent, rotation; OUR size
    ob = H.swap(wall_slot, builder, face="-Y", align="front")   # set into a wall: its face flush with the slot's
    H.point((3.0, -18.2, 123.5))                                # or a place (its empty spot, later)
    H.finish(scene, focus=True, fstop=4.0)                      # after the camera is animated: DOF + tracks

builder(size) -> a mesh object with origin at its bottom centre and `size` = (x, y, z) extents.

Identity guards (a hero must look the same in every shot):
    issues = hero.qa(scene)             # mark too faint or too thin, painted before its shot opens, not its
                                        # identity's size, set into an oversized socket, lost among lookalikes
    sig = hero.signature(scene)         # {name: {size, materials, albedo, mark_contrast}} (into OUT/sceneqa.json)
    issues = hero.drift({"A": sigA, "Q": sigQ, ...})   # one hero, several looks between shots (pure python)
    python3 -m worldkit.hero drift OUT_A/sceneqa.json OUT_Q/sceneqa.json ...
"""
try:
    import bpy
    from mathutils import Vector

    from . import camera, decal, track
except ImportError:                                      # drift() and the CLI run without Blender
    bpy = None
    from . import decal

MIN_CONTRAST = 0.30                     # Weber luminance contrast of the mark against its block, after wear
MIN_STROKE_M = 0.025                    # median brush width of the mark on the object (a 1 cm line vanishes at 10 m)
REVEAL_OPEN = 0.25                      # a revealed mark may be at most this share painted when its shot opens
MIN_REVEAL_S = 0.8                      # and takes at least this long to paint (else it pops on)
LOOKALIKE = (0.10, 0.025)               # neighbour stone within 10 % luminance and 0.025 chroma = the hero's look


def face_toward(matrix, world_dir):
    """The box face (+X, -X, +Y, -Y in the frame of `matrix`) that looks most along `world_dir`."""
    v = matrix.to_3x3().inverted() @ Vector(world_dir)
    if abs(v.x) > abs(v.y):
        return "+X" if v.x > 0 else "-X"
    return "+Y" if v.y > 0 else "-Y"


def _albedo(ob):
    try:
        from . import lookdev
        ms = [s.material for s in ob.material_slots if s.material]
        return tuple(round(c, 3) for c in lookdev.mean_albedo(ms[0])) if ms else None
    except Exception:                                    # noqa: BLE001
        return None


class Hero:
    def __init__(self, name="hero", size=None):
        self.name = name
        self.size = tuple(size) if size else None        # the identity's size: kept by swap()
        self.obj = None
        self.mark = None
        self.spot = None
        self.radius = None

    def _tag(self, ob):
        ob["wk_hero"] = self.name
        ob["wk_hero_size"] = tuple(self.size or ob.get("dims", (0, 0, 0)))
        return ob

    def make(self, builder, size=None, face="-Y", mark=None, name=None):
        """Build the hero with `builder(size)`; mark = dict(strokes, image_name, colour, reveal, fill, aspect,
        wear, opacity). size defaults to the identity's size (the first make sets it)."""
        size = tuple(size or self.size or (1.0, 1.0, 1.0))
        if self.size is None:
            self.size = size
        ob = builder(size)
        if ob.name not in bpy.context.scene.objects:
            bpy.context.scene.collection.objects.link(ob)
        ob.name = name or self.name
        ob["dims"] = tuple(size)
        self.obj = self._tag(ob)
        if mark:
            self.mark = self.paint(face, mark)
        return ob

    def paint(self, face, mark, ob=None):
        """The mark decal on `face` of the hero (or of `ob`)."""
        ob = ob or self.obj
        size = tuple(ob.get("dims", self.size))
        img = decal.image(mark.get("image_name", self.name + "_mark"), mark["strokes"], size=mark.get("image_size", (1024, 512)))
        m = decal.material(mark.get("material_name", self.name + "_paint"), img,
                           colour=mark.get("colour", decal.OCHRE), reveal=mark.get("reveal"),
                           wear=mark.get("wear", 0.0), opacity=mark.get("opacity", 0.93))
        d = decal.on_face(ob, face, size, m, name=ob.name + "_mark", fill=mark.get("fill", 0.86),
                          aspect=mark.get("aspect", 2.0))
        d["wk_hero_mark"] = self.name
        d["wk_stroke_m"] = round(decal.stroke_m(mark["strokes"], mark.get("image_size", (1024, 512)), d["wk_decal_m"][0]), 4)
        return d

    def swap(self, old, builder, face=None, toward=None, mark=None, align="bottom"):
        """Replace `old` by the hero: same parent, place and rotation, but the hero's own size (a stand-in of
        another size must not change the hero between shots). align: 'bottom' (origin at the stand-in's bottom
        centre) or 'front' (the marked face flush with the stand-in's same face: a block set into a wall)."""
        if isinstance(old, str):
            old = bpy.data.objects.get(old)
        if old is None:
            print(f"[hero] {self.name}: no stand-in to replace", flush=True)
            return None
        bpy.context.view_layer.update()
        if face is None:
            face = face_toward(old.matrix_world, toward or (0, -1, 0))
        if self.size is None:
            self.size = tuple(old.dimensions) if old.type == "MESH" else (1, 1, 1)
        ob = self.make(builder, self.size, face=face, mark=mark)
        ob.parent = old.parent
        ob.matrix_parent_inverse = old.matrix_parent_inverse.copy()
        ob.location = old.location.copy()
        ob.rotation_euler = old.rotation_euler.copy()
        if align == "front" and old.type == "MESH":
            ax = 0 if face in ("+X", "-X") else 1
            sg = -1 if face.startswith("-") else 1
            plane = (min if sg < 0 else max)(c[ax] * old.scale[ax] for c in old.bound_box)
            shift = Vector((0.0, 0.0, 0.0))
            shift[ax] = plane - sg * self.size[ax] / 2
            ob.location = ob.location + old.rotation_euler.to_matrix() @ shift
            ob["wk_set_in"] = face                       # set into a wall: hero.qa checks its socket
        bpy.data.objects.remove(old, do_unlink=True)
        return ob

    def point(self, p, radius=1.0):
        """Track a fixed place instead of (or as well as) the object."""
        self.spot = tuple(p)
        self.radius = radius

    def finish(self, scene=None, focus=False, fstop=5.6, track_name="block", spot_name="spot", radius=None):
        """After camera.animate: optional DOF on the mark (or the object), and the screen tracks."""
        sc = scene or bpy.context.scene
        if focus and (self.mark or self.obj) is not None:
            camera.focus_on(self.mark or self.obj, fstop=fstop)
        rep = {}
        if self.obj is not None:
            track.add(sc, track_name, self.obj, radius=radius or self.radius)
            rep[track_name] = track.check_in_frame(sc, track_name)
        if self.spot is not None:
            track.add(sc, spot_name, self.spot, radius=self.radius or 1.0)
            rep[spot_name] = track.check_in_frame(sc, spot_name)
        for k, (ok, n) in rep.items():
            print(f"[hero] {self.name}/{k}: inside the safe frame on {ok}/{n} frames", flush=True)
        if self.mark is not None and self.obj is not None:
            print(f"[hero] {self.name}: mark contrast {mark_contrast(self.mark, self.obj):.2f} (min {MIN_CONTRAST})", flush=True)
        return rep


# ================================================================== identity guards
def mark_contrast(mark_ob, block_ob):
    """Weber luminance contrast of a mark decal against its block (decal.contrast on their materials)."""
    mm = mark_ob.material_slots[0].material if mark_ob.material_slots else None
    alb = _albedo(block_ob)
    return decal.contrast(mm, alb) if mm is not None and alb else 0.0


def socket_gap(ob, face=None, near=(0.04, 0.18), recess=0.04, n=24, scene=None):
    """Share of the wall around a set-in hero that is recessed: rays shot straight at its `face` plane from
    `near` m outside its outline; a hit more than `recess` m behind the face (or none) is a gap or a sunken
    socket (mortar showing around an undersized block). 0 = stones fit tight around it."""
    sc = scene or bpy.context.scene
    face = face or ob.get("wk_set_in", "-Y")
    L, Dp, H = ob.get("dims", ob.get("wk_hero_size"))
    ax = 0 if face in ("+X", "-X") else 1
    sg = -1 if face.startswith("-") else 1
    half = (L if ax == 1 else Dp) / 2
    depth = Dp if ax == 1 else L
    M = ob.matrix_world.copy()
    hidden = ob.hide_get()
    ob.hide_set(True)
    for c in ob.children:
        c.hide_set(True)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()

    def solid(o):                                        # skip volumes (atmosphere boxes) on the way
        return not any(sl.material and sl.material.node_tree and any(
            n.bl_idname.startswith("ShaderNodeVolume") for n in sl.material.node_tree.nodes) for sl in o.material_slots)
    bad = tot = 0
    try:
        for k in range(n):
            u = (k + 0.5) / n
            for off in near:
                pts = [(-half - off, H * u), (half + off, H * u), (-half + 2 * half * u, -off)]   # beside and below
                # (not above: a block in a top course or under a lintel gap is legitimately free on top)
                for a, zz in pts:
                    v = [0.0, 0.0, zz]
                    v[1 - ax] = a                                    # along the face
                    v[ax] = sg * (depth / 2 + 0.5)                   # 0.5 m in front of the face plane
                    o = M @ Vector(v)
                    dv = [0.0, 0.0, 0.0]
                    dv[ax] = -sg
                    d = (M.to_3x3() @ Vector(dv)).normalized()
                    p0, hit, loc = o, False, None
                    for _ in range(6):
                        hit, loc, _n, _i, hob, _m = sc.ray_cast(dg, p0, d, distance=2.0)
                        if not hit or solid(hob):
                            break
                        p0 = loc + d * 1e-3
                    tot += 1
                    if not hit or (loc - o).length > 0.5 + recess:
                        bad += 1
    finally:
        ob.hide_set(hidden)
        for c in ob.children:
            c.hide_set(False)
        bpy.context.view_layer.update()
    return bad / max(1, tot)


def _chroma(c):
    s_ = sum(c) or 1e-6
    return (c[0] / s_, c[2] / s_)


def same_look(a, b, tol=LOOKALIKE):
    """Two linear albedos read as one stone: luminance within tol[0] (relative) and chromaticity within tol[1]."""
    la, lb = decal._lum(a), decal._lum(b)
    if abs(la - lb) > tol[0] * max(la, lb, 1e-6):
        return False
    (ra, ba), (rb, bb) = _chroma(a), _chroma(b)
    return abs(ra - rb) <= tol[1] and abs(ba - bb) <= tol[1]


def lookalikes(ob, radius=3.0, scene=None, tol=LOOKALIKE):
    """Names of the materials of other meshes within `radius` m of a hero (world bounding boxes) whose albedo reads
    like the hero's own: a set-in hero lost among stones of its tint."""
    from . import lookdev
    sc = scene or bpy.context.scene
    mine = _albedo(ob)
    if not mine:
        return []
    c = ob.matrix_world.translation
    skip = {ob.name} | {k.name for k in ob.children}
    out = set()
    for o in sc.objects:
        if o.type != "MESH" or o.name in skip or o.get("wk_hero") or o.get("wk_hero_mark"):
            continue
        bb = [o.matrix_world @ Vector(v) for v in o.bound_box]
        lo = Vector([min(v[i] for v in bb) for i in range(3)])
        hi = Vector([max(v[i] for v in bb) for i in range(3)])
        near = Vector([min(max(c[i], lo[i]), hi[i]) for i in range(3)])
        if (near - c).length > radius:
            continue
        used = set()                                     # material slots used by faces within the radius (a wall
        me, M = o.data, o.matrix_world                    # is often one mesh: its bounding box says little)
        if len(me.polygons) <= 200_000:
            for pg in me.polygons:
                if (M @ pg.center - c).length <= radius:
                    used.add(pg.material_index)
        else:
            used = set(range(len(o.material_slots)))
        for si, sl in enumerate(o.material_slots):
            m = sl.material
            if si not in used or m is None or m.name in out:
                continue
            try:
                a = lookdev.mean_albedo(m)
            except Exception:                            # noqa: BLE001
                a = None
            if a and same_look(mine, a, tol):
                out.add(m.name)
    return sorted(out)


def signature(scene=None):
    """{hero name: {size, materials, albedo, mark_contrast, object}} of the heroes in a scene (wk_hero tags)."""
    sc = scene or bpy.context.scene
    out = {}
    for o in sc.objects:
        n = o.get("wk_hero")
        if not n or o.type != "MESH":
            continue
        marks = [c for c in o.children if c.get("wk_hero_mark")]
        out[n] = dict(size=[round(v, 3) for v in o.get("wk_hero_size", o.get("dims", (0, 0, 0)))],
                      materials=sorted({s.material.name.split(".")[0] for s in o.material_slots if s.material}),
                      albedo=_albedo(o), mark_contrast=round(mark_contrast(marks[0], o), 3) if marks else None,
                      object=o.name)
    return out


def qa(scene=None, min_contrast=MIN_CONTRAST):
    """Issues (kind, object, frame, value, hint) for worldkit.sceneqa: a hero whose mark is too faint to read, a
    hero that is not its identity's size in this shot."""
    sc = scene or bpy.context.scene
    issues = []
    fps = sc.render.fps / (sc.render.fps_base or 1.0)
    for n, s in signature(sc).items():
        if s["mark_contrast"] is not None and s["mark_contrast"] < min_contrast:
            issues.append(dict(kind="hero_mark_faint", object=s["object"], frame=None, value=s["mark_contrast"],
                               hint=f"mark contrast {s['mark_contrast']:.2f} < {min_contrast}: unreadable (opacity, wear, colour)"))
        o = sc.objects.get(s["object"])
        for mk in ([c for c in o.children if c.get("wk_hero_mark")] if o is not None else []):
            sm = mk.get("wk_stroke_m")
            if sm is not None and sm < MIN_STROKE_M:
                issues.append(dict(kind="hero_mark_thin", object=mk.name, frame=None, value=sm,
                                   hint=f"brush {sm * 100:.1f} cm < {MIN_STROKE_M * 100:.1f} cm: the mark greys out at a distance"))
            mm = mk.material_slots[0].material if mk.material_slots else None
            rv = mm.get("wk_reveal") if mm is not None else None
            if rv:
                t0, t1 = float(rv[0]), float(rv[1])
                share = decal.reveal_share(sc.frame_start / fps, (t0, t1))
                if share > REVEAL_OPEN:
                    issues.append(dict(kind="hero_reveal_early", object=mk.name, frame=sc.frame_start, value=round(share, 2),
                                       hint=f"{share:.0%} of the mark is painted when the shot opens: the painting beat is lost"))
                if t1 - t0 < MIN_REVEAL_S:
                    issues.append(dict(kind="hero_reveal_fast", object=mk.name, frame=None, value=round(t1 - t0, 2),
                                       hint=f"painted in {t1 - t0:.2f} s < {MIN_REVEAL_S} s: the mark pops on"))
        if o is not None and o.get("wk_set_in") and not o.get("dressed_slope"):
            look = lookalikes(o, scene=sc)                   # (a dressed casing face is one stone by design)
            if look:
                issues.append(dict(kind="hero_lookalike", object=o.name, frame=None, value=look,
                                   hint="stones around the set-in hero share its tint: it is not singled out (" + ", ".join(look) + ")"))
        if o is not None and o.get("wk_set_in") and not o.get("dressed_slope"):
            g = socket_gap(o, scene=sc)
            if g > 0.15:
                issues.append(dict(kind="hero_socket", object=o.name, frame=None, value=round(g, 2),
                                   hint=f"{g:.0%} of the wall around the set-in hero is recessed: an oversized socket"))
        if o is not None and o.get("dims") and o.get("wk_hero_size"):
            if max(abs(a - b) for a, b in zip(o["dims"], o["wk_hero_size"])) > 0.02:
                issues.append(dict(kind="hero_size", object=o.name, frame=None, value=list(o["dims"]),
                                   hint="the hero is not its identity's size in this shot"))
    return issues


def drift(sigs, albedo_tol=0.06, size_tol=0.02):
    """Cross-shot guard: sigs = {shot: signature(scene)} -> issues where one hero changes size, materials or
    albedo (max channel difference > albedo_tol) between shots, or loses its mark in a shot. Pure python."""
    issues = []
    by = {}
    for shot, sig in sigs.items():
        for n, s in (sig or {}).items():
            by.setdefault(n, []).append((shot, s))

    def base(ms):
        return {m.replace("_chisel", "") for m in ms}
    for n, rows in by.items():
        ref_shot, ref = rows[0]
        marked = any(s.get("mark_contrast") is not None for _, s in rows)
        for shot, s in rows[1:] if len(rows) > 1 else []:
            if max(abs(a - b) for a, b in zip(s["size"], ref["size"])) > size_tol:
                issues.append(dict(kind="hero_drift_size", object=n, frame=shot, value=s["size"], hint=f"size differs from shot {ref_shot}"))
            if base(s["materials"]) != base(ref["materials"]):
                issues.append(dict(kind="hero_drift_material", object=n, frame=shot, value=s["materials"],
                                   hint=f"material differs from shot {ref_shot} {ref['materials']}"))
            if s.get("albedo") and ref.get("albedo") and max(abs(a - b) for a, b in zip(s["albedo"], ref["albedo"])) > albedo_tol:
                issues.append(dict(kind="hero_drift_albedo", object=n, frame=shot, value=s["albedo"],
                                   hint=f"albedo differs from shot {ref_shot} {ref['albedo']}"))
        for shot, s in rows:
            if marked and s.get("mark_contrast") is None:
                issues.append(dict(kind="hero_drift_mark", object=n, frame=shot, value=None, hint="the mark is missing in this shot"))
    return issues


def _main(argv):
    """python3 -m worldkit.hero drift OUT1/sceneqa.json OUT2/sceneqa.json ... (each holding a "hero" signature)."""
    import json
    import os
    if not argv or argv[0] != "drift":
        print(_main.__doc__)
        return 2
    sigs = {}
    for p in argv[1:]:
        with open(p) as f:
            sigs[os.path.basename(os.path.dirname(os.path.abspath(p)))] = json.load(f).get("hero", {})
    rows = drift(sigs)
    for r in rows:
        print(f"{r['kind']:20} {r['object']} @ {r['frame']}: {r['hint']}")
    print(f"hero drift: {len(rows)} issue(s) over {len(sigs)} shots")
    return 1 if rows else 0


if __name__ == "__main__":
    import sys
    sys.exit(_main(sys.argv[1:]))
